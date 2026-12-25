#!/usr/bin/env python3
"""Offline reports from `xctrace export` XML of Leo rank captures (docs/profiling.md, "Reports from exports").

Per rank: a summary (rank<N>.md, rank<N>.json) of the exported tables (CPU samples and hot frames, GPU counters,
GPU intervals and encoders, os_signpost intervals), folded stacks (<stem>.<schema>.folded, flamegraph input) and
one Perfetto / Chrome JSON trace of all ranks (instruments.json). Trace times (ns since the trace start) are
put on the rank's Leo clock (mach ns) through the `leo_clock_sync` signpost markers; without valid markers a
capture's tracks stay on trace time and are labelled unaligned. Nothing is estimated: a value whose unit the
export does not give or that fails a check is reported as not available, with the reason.
Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import fnmatch
import heapq
import importlib.util
import json
import math
import os
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

# Schemas `tools/instruments.py export-schemas` writes by default, and the columns (mnemonics) each reader needs.
REQUIRED = {
    "time-profile": ("time", "thread", "process", "weight", "stack"),
    "cpu-profile": ("time", "thread", "process", "weight", "stack"),
    "time-sample": ("time", "thread"),
    "gpu-counter-info": ("counter-id", "name"),
    "gpu-counter-value": ("timestamp", "counter-id", "value"),
    "metal-gpu-counter-intervals": ("start", "duration", "name", "value"),
    "metal-gpu-intervals": ("start", "duration", "channel-name"),
    "metal-application-encoders-list": ("start", "duration", "thread"),
    "os-signpost": ("time", "process", "event-type", "identifier", "name", "subsystem", "category", "message"),
    "time-info": ("mabs-epoch", "timebase-info"),
}
# The time columns each reader uses, with the engineering type it requires (another type refuses the table).
TIME_COLUMNS = {
    "time-profile": {"time": "sample-time", "weight": "weight"},
    "cpu-profile": {"time": "sample-time", "weight": "cycle-weight"},
    "time-sample": {"time": "sample-time"},
    "gpu-counter-value": {"timestamp": "event-time"},
    "metal-gpu-counter-intervals": {"start": "start-time", "duration": "duration"},
    "metal-gpu-intervals": {"start": "start-time", "duration": "duration"},
    "metal-application-encoders-list": {"start": "start-time", "duration": "duration"},
    "os-signpost": {"time": "event-time"},
}
# The column that names a row's process (a thread value carries its process). GPU counters have none: device-wide.
PROCESS_COLUMN = {"time-profile": "process", "cpu-profile": "process", "time-sample": "thread",
                  "os-signpost": "process", "metal-gpu-intervals": "process",
                  "metal-application-encoders-list": "process"}
EXPECTED = (
    "time-profile",
    "time-sample",
    "cpu-profile",
    "gpu-counter-info",
    "gpu-counter-value",
    "metal-gpu-counter-intervals",
    "metal-gpu-counter-profile",
    "metal-gpu-intervals",
    "metal-application-encoders-list",
    "os-signpost",
    "time-info",
)
# Read order: descriptors before values, the clock tables before nothing in particular (times are converted last).
ORDER = {s: i for i, s in enumerate(("time-info", "os-signpost", "gpu-counter-info", "gpu-counter-value"))}
TRACKS = ("cpu", "counters", "gpu", "signposts", "timeline")
KIND_PID = {k: i for i, k in enumerate(TRACKS)}
# Time columns by engineering type: trace-relative points, durations (both ns, checked against `fmt`), cycles.
POINT_TYPES = {"event-time", "sample-time", "start-time"}
DURATION_TYPES = {"duration", "weight"}
CYCLE_TYPES = {"cycle-weight"}
UNIT_SCALE = {"ns": 1, "µs": 1e3, "us": 1e3, "ms": 1e6, "s": 1e9, "min": 60e9}
CYCLE_SCALE = {"": 1, "k": 1e3, "M": 1e6, "G": 1e9}
DEFAULT_TOLERANCE_US = 100.0


class ExportError(ValueError):
    """The XML is not an xctrace export this tool can read (malformed, a dangling ref)."""


class V:
    """One element of a row, with refs resolved: tag, `fmt`, other attributes, text and child values."""

    __slots__ = ("tag", "fmt", "attrs", "text", "kids")

    def __init__(self, tag, fmt, attrs, text, kids):
        self.tag, self.fmt, self.attrs, self.text, self.kids = tag, fmt, attrs, text, kids

    def get(self, key, default=None):
        return self.attrs.get(key, default) if self.attrs else default

    def child(self, tag):
        return next((k for k in self.kids if k is not None and k.tag == tag), None)


class Table:
    """One `<node>` of an export: the schema (when the export gives one) and its columns."""

    def __init__(self, xpath):
        self.xpath = xpath
        self.schema = None
        self.columns = []  # [{"mnemonic", "name", "type"}]


# --- streaming export reader ----------------------------------------------------------------------------------


def iter_export(path):
    """Yields ("table", Table) for each `<node>` and ("row", Table, {mnemonic: V | None}) for each row, streaming.
    xctrace writes a value once with `id` and later as `<tag ref="id"/>`, also nested (a thread's process, a
    backtrace's frames and their binaries), across the nodes of one file: refs resolve to the first value, and an
    unknown ref is an error. The schema is written once, in the first node that has it; later nodes of the same
    export (one table each) hold rows of that schema without repeating it."""
    ids = {}
    stack = []
    table = node = last = None
    announced = False
    try:
        for event, el in ET.iterparse(path, events=("start", "end")):
            tag = el.tag
            if event == "start":
                if tag == "node":
                    node, table, announced = el, Table(el.get("xpath")), False
                elif stack or tag == "row":
                    if tag == "row" and not announced:
                        announced = True
                        if table.schema is None and last is not None:
                            table.schema, table.columns = last.schema, last.columns
                        yield ("table", table)
                    stack.append([])
                continue
            if tag == "schema" and table is not None and not stack:
                table.schema = el.get("name")
                for col in el.findall("col"):
                    table.columns.append({"mnemonic": (col.findtext("mnemonic") or "").strip(),
                                          "name": (col.findtext("name") or "").strip(),
                                          "type": (col.findtext("engineering-type") or "").strip()})
                last = table
                continue
            if tag == "node":
                if not announced:
                    yield ("table", table)
                table = node = None
                el.clear()
                continue
            if not stack:
                continue
            kids = stack.pop()
            if tag == "row":
                if table is None:
                    raise ExportError("%s: row outside a <node>" % path)
                if len(kids) != len(table.columns):
                    raise ExportError("%s: row with %d values for %d columns" % (path, len(kids), len(table.columns)))
                yield ("row", table, {c["mnemonic"]: v for c, v in zip(table.columns, kids)})
                if node is not None:
                    node.remove(el)
                continue
            ref = el.get("ref")
            if ref is not None:
                if ref not in ids:
                    raise ExportError("%s: <%s ref=%r> names no earlier id" % (path, tag, ref))
                value = ids[ref]
            elif tag == "sentinel":
                value = None
            else:
                attrs = {k: v for k, v in el.attrib.items() if k not in ("id", "fmt")}
                value = V(tag, el.get("fmt"), attrs or None, (el.text or "").strip(), kids)
                if el.get("id") is not None:
                    ids[el.get("id")] = value
            stack[-1].append(value)
    except ET.ParseError as e:
        raise ExportError("%s: %s" % (path, e)) from e


# --- units ----------------------------------------------------------------------------------------------------


def as_int(v):
    if v is None or not re.fullmatch(r"-?\d+", v.text or ""):
        return None
    return int(v.text)


def as_float(v):
    """(value, False) for a finite number, (None, False) for none, (None, True) for NaN or infinity."""
    try:
        x = float(v.text) if v is not None and v.text else None
    except ValueError:
        return None, False
    if x is not None and not math.isfinite(x):
        return None, True
    return x, False


def xpath_run(xpath):
    """The run's position in the trace from a node's xpath (`//trace-toc[1]/run[2]/data[1]/table[5]`)."""
    m = re.search(r"/run\[(\d+)\]/", xpath or "")
    return int(m.group(1)) if m else None


def check_fmt(etype, raw, fmt):
    """Whether xctrace's display text `fmt` agrees with the raw integer read in the unit of `etype`:
    True, False, or None when there is nothing to compare."""
    if raw is None or not fmt:
        return None
    fmt = fmt.strip()
    if etype in POINT_TYPES:
        m = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+)\.(\d{3})\.(\d{3})", fmt)
        if not m:
            return None
        h, mi, s, ms, us = (int(x or 0) for x in m.groups())
        return abs(((h * 60 + mi) * 60 + s) * 1000000 + ms * 1000 + us - raw // 1000) <= 1
    if etype in DURATION_TYPES or etype in CYCLE_TYPES:
        units = UNIT_SCALE if etype in DURATION_TYPES else CYCLE_SCALE
        m = re.fullmatch(r"([\d,]*\.?\d+)\s*(\S*)", fmt)
        if not m or m.group(2) not in units:
            return None
        number = m.group(1).replace(",", "")
        decimals = len(number.split(".")[1]) if "." in number else 0
        return abs(raw / units[m.group(2)] - float(number)) <= 10 ** -decimals + 1e-9
    return None


class UnitCheck:
    """Per table and time column: values whose `fmt` agreed, disagreed or could not be compared (a negative raw
    value is never comparable). Each distinct (raw text, display text) pair is checked once: the cache keys on the
    value's content, never on the object, whose address Python reuses for values written inline."""

    def __init__(self, etype):
        self.etype, self.ok, self.bad, self.unchecked = etype, 0, 0, 0
        self.seen = {}

    def add(self, v):
        """True, False, or None (not comparable) for a value; None for no value."""
        if v is None:
            return None
        key = (v.text, v.fmt)
        if key in self.seen:
            return self.seen[key]
        raw = as_int(v)
        r = None if raw is None or raw < 0 else check_fmt(self.etype, raw, v.fmt)
        self.seen[key] = r
        if r is None:
            self.unchecked += 1
        elif r:
            self.ok += 1
        else:
            self.bad += 1
        return r

    @property
    def usable(self):
        return self.ok > 0 and self.bad == 0

    def unit(self):
        return "cycles" if self.etype in CYCLE_TYPES else "ns"

    def describe(self):
        if self.bad:
            return "%s: %d values disagree with their display text: not used" % (self.etype, self.bad)
        if not self.ok:
            return "%s: no value could be checked against its display text: not used" % self.etype
        return "%s read as %s (checked on %d values%s)" % (
            self.etype, self.unit(), self.ok,
            "; %d not comparable, their rows left out" % self.unchecked if self.unchecked else "")


# --- small helpers --------------------------------------------------------------------------------------------


def stats(values):
    if not values:
        return None
    return {"count": len(values), "min": min(values), "mean": statistics.fmean(values), "max": max(values),
            "sum": sum(values)}


def thread_info(v):
    """(tid, label, pid) of a thread value; label is xctrace's text without the process suffix."""
    if v is None:
        return None, "?", None
    tid = as_int(v.child("tid"))
    proc = v.child("process")
    pid = as_int(proc.child("pid")) if proc is not None else None
    label = re.sub(r"\s*\([^()]*pid: \d+\)\s*$", "", v.fmt or "") or ("thread %s" % tid)
    return tid, label, pid


def process_info(v):
    if v is None:
        return None, "?"
    return as_int(v.child("pid")), v.fmt or "?"


def frame_name(v):
    name = v.get("name") or v.get("addr") or "?"
    return re.sub(r"[;\n\r]", ":", name)


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ms(ns):
    return "—" if ns is None else "%.3f" % (ns / 1e6)


def md(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


# --- one capture ----------------------------------------------------------------------------------------------


class Capture:
    """The exported tables of one capture of one rank, aggregated while they stream."""

    def __init__(self, rank, stem, files, toc, metadata, opts):
        self.rank, self.stem, self.files, self.toc_path, self.metadata_path = rank, stem, files, toc, metadata
        self.opts = opts
        self.missing = []  # [(item, reason)]
        self.tables = {}  # schema -> {"instances", "empty_instances", "rows", "columns", "units", "status"}
        self.toc = None
        self.metadata = None
        self.run_position = None
        self.rank_pid, self.pid_source = None, None
        self.other_process = Counter()  # schema -> rows of other processes, left out
        self.no_process = Counter()  # schema -> rows without a process, left out
        self.seen_pids = defaultdict(set)  # schema -> pids, when no rank pid is known
        self.missing_values = Counter()  # schema -> rows without a time, duration or value, left out
        self.nonfinite = Counter()  # schema -> NaN or infinite values, left out
        self.unchecked = Counter()  # schema -> rows with a time that could not be checked (or is negative), left out
        self.unidentified = Counter()  # schema -> counter rows without a readable counter or accelerator id
        self.events = []  # Perfetto rows in trace ns: dict(kind, ts, dur, name, tid, args, ph, schema)
        self.cpu = {}
        self.counter_info = {}  # (accelerator, counter id) -> descriptor
        self.counters = {}  # (accelerator, counter id) -> values
        self.counter_samples = []  # (ts, key, value), traced once descriptors are known
        self.counter_intervals = {}  # (name, unit) -> values
        self.gpu_intervals = {}
        self.encoders = {}
        self.signposts = {}
        self.signpost_other = Counter()
        self.markers = []
        self.time_info = None
        self.time_info_error = None
        self.time_sample = None
        self.folded = {}
        self.alignment = {"status": "unaligned", "reason": "not computed"}

    def note(self, item, reason):
        self.missing.append((item, reason))

    # -- inputs
    def read(self):
        if self.metadata_path:
            try:
                with open(self.metadata_path) as f:
                    self.metadata = json.load(f)
            except (OSError, ValueError) as e:
                self.note("capture metadata", "cannot read %s: %s" % (os.path.basename(self.metadata_path), e))
            if self.metadata and self.metadata.get("status") not in (None, "ok"):
                self.note("capture", "recorder status %r: %s" % (self.metadata.get("status"),
                                                                 self.metadata.get("note") or "no note"))
        toc_schemas = None
        if self.toc_path:
            try:
                instruments = load_module("instruments", "instruments.py")
                with open(self.toc_path, errors="replace") as f:
                    text = f.read()
                runs = instruments.parse_toc(text)["runs"]
                numbers = [r["number"] for r in runs]
                if self.opts.run in numbers:
                    self.run_position = numbers.index(self.opts.run) + 1
                    self.toc = runs[self.run_position - 1]
                    self.toc["counter_sets"] = counter_sets(text, self.run_position)
                    toc_schemas = set(self.toc["schemas"])
                else:
                    self.note("run %d" % self.opts.run, "not in the TOC (runs %s): no table is read" % numbers)
                    self.alignment["reason"] = "run %d is not in the TOC" % self.opts.run
                    return
            except (OSError, ET.ParseError) as e:
                self.note("TOC", "cannot read %s: %s" % (os.path.basename(self.toc_path), e))
        else:
            self.note("TOC", "no <stem>.toc.xml: recorded but not exported schemas cannot be told apart")
        if self.run_position is None:
            # xctrace numbers runs from 1 in order; without a TOC the number is taken as the position
            self.run_position = self.opts.run
            self.note("run %d" % self.opts.run, "no readable TOC: run %d assumed to be the trace's run %d"
                      % (self.opts.run, self.opts.run))
        for schema in EXPECTED:
            if schema in self.files:
                continue
            if toc_schemas is None:
                self.note(schema, "not exported (no TOC to tell whether it was recorded)")
            elif schema in toc_schemas:
                self.note(schema, "in the TOC but not exported: `tools/instruments.py export-schemas <trace> "
                                  "--run %d --schema %s`" % (self.opts.run, schema))
            else:
                self.note(schema, "not in the TOC: the capture's template does not record it")
        if "os-signpost" in self.files:
            # a first pass over the signposts collects the clock markers, so the rank's process is known before any
            # row is attributed; only a usable table's validated markers may name it
            notes = len(self.missing)
            self.read_table_file("os-signpost", self.files["os-signpost"], handler=self.collect_marker,
                                 attribute=False)
            if self.tables.pop("os-signpost")["status"] != "read":
                self.markers = []
            del self.missing[notes:]
            self.unchecked.pop("os-signpost", None)
            self.missing_values.pop("os-signpost", None)
        self.choose_pid()
        for schema in sorted(self.files, key=lambda s: (ORDER.get(s, len(ORDER)), s)):
            if toc_schemas is not None and schema not in toc_schemas:
                self.note(schema, "exported file present but the schema is not in the TOC")
            self.read_table_file(schema, self.files[schema])
        self.finish()
        self.align()

    def choose_pid(self):
        """The rank's process: --pid, else the capture metadata's pid, else the one process whose clock markers name
        this rank as their own. Rows of other processes are left out; without a pid nothing can be attributed."""
        meta = (self.metadata or {}).get("pid")
        if self.rank in self.opts.pids:
            self.rank_pid, self.pid_source = self.opts.pids[self.rank], "--pid"
        elif isinstance(meta, int) and not isinstance(meta, bool):
            self.rank_pid, self.pid_source = meta, "capture metadata"
        else:
            own = {m["pid"] for m in self.markers
                   if marker_problem(m) is None and m["fields"]["rank"] == self.rank}
            if len(own) == 1:
                self.rank_pid, self.pid_source = own.pop(), "clock markers"
            else:
                self.note("rank process", "no pid for rank %d (--pid, capture metadata or one process's clock "
                                          "markers%s): rows of every process are included, unattributed"
                          % (self.rank, "; markers name %s" % sorted(own) if own else ""))

    def collect_marker(self, row):
        v = lambda k: row[k].text if row.get(k) is not None else None  # noqa: E731
        if v("subsystem") == "leo" and v("name") == "leo_clock_sync":
            self.markers.append({"ts": as_int(row.get("time")), "pid": process_info(row.get("process"))[0],
                                 "kind": v("event-type"), "category": v("category"),
                                 "fields": message_fields(row.get("message"))})

    def owned(self, schema, row):
        """Whether a row belongs to the rank's process (rows of schemas without a process column are device-wide)."""
        col = PROCESS_COLUMN.get(schema)
        if col is None:
            return True
        v = row.get(col)
        pid = thread_info(v)[2] if col == "thread" else process_info(v)[0]
        if self.rank_pid is None:
            self.seen_pids[schema].add(pid)
            return True
        if pid is None:
            self.no_process[schema] += 1
            return False
        if pid != self.rank_pid:
            self.other_process[schema] += 1
            return False
        return True

    def read_table_file(self, schema, path, handler=None, attribute=True):
        info = self.tables.setdefault(schema, {"file": os.path.basename(path), "instances": 0, "empty_instances": 0,
                                               "rows": 0, "columns": None, "units": {}, "status": "read"})
        handler = handler or getattr(self, "row_" + schema.replace("-", "_"), None)
        checks = {}
        problems = []
        with_rows = set()
        try:
            for item in iter_export(path):
                if item[0] == "table":
                    table = item[1]
                    info["instances"] += 1
                    position = xpath_run(table.xpath)
                    if position != self.run_position:
                        info["status"] = "other-run"
                        problems.append("node %s is not of run %d (trace run position %s)" % (
                            table.xpath, self.opts.run, self.run_position))
                        continue
                    if table.schema is None:
                        continue
                    cols = {c["mnemonic"]: c["type"] for c in table.columns}
                    if info["columns"] is None:
                        info["columns"] = list(cols)
                    if table.schema != schema:
                        info["status"] = "unsupported"
                        problems.append("the file holds schema %r" % table.schema)
                        continue
                    need = REQUIRED.get(schema)
                    if need is None or any(c not in cols for c in need):
                        info["status"] = "unsupported"
                        problems.append("column set not supported (needs %s; found %s)" % (
                            list(need), list(cols)) if need else "no reader for this schema (columns %s)" % list(cols))
                    for mnemonic, etype in TIME_COLUMNS.get(schema, {}).items():
                        if mnemonic in cols and cols[mnemonic] != etype:
                            info["status"] = "unsupported"
                            problems.append("column %s is %r, this reader needs %r" % (mnemonic, cols[mnemonic], etype))
                        checks.setdefault(mnemonic, UnitCheck(etype))
                    continue
                _, table, row = item
                if table.schema != schema or xpath_run(table.xpath) != self.run_position:
                    continue
                info["rows"] += 1
                with_rows.add(table)
                checked = [(row.get(m), check.add(row.get(m))) for m, check in checks.items()]
                if any(v is not None and r is None for v, r in checked):
                    self.unchecked[schema] += 1  # an unverifiable (or negative) time: never used
                    continue
                if info["status"] == "read" and handler is not None and (not attribute or self.owned(schema, row)):
                    handler(row)
        except (ExportError, OSError) as e:
            info["status"] = "error"
            self.note(schema, "cannot read the export: %s" % e)
            self.drop(schema)
            return
        info["empty_instances"] = info["instances"] - len(with_rows)
        if info["rows"]:
            info["units"] = {m: c.describe() for m, c in checks.items()}
        if info["status"] in ("unsupported", "other-run"):
            if schema == "metal-gpu-counter-profile" and info["status"] == "unsupported":
                problems = ["columns %s: the counter profile's values are not in the export (only shown in "
                            "Instruments)" % info["columns"]]
            self.note(schema, "; ".join(dict.fromkeys(problems)))
            self.drop(schema)
            return
        if info["rows"] == 0:
            info["status"] = "empty"
            self.note(schema, "exported, but the table is empty (%d instance%s, no rows)" % (
                info["instances"], "" if info["instances"] == 1 else "s"))
            return
        bad = [m for m, c in checks.items() if not c.usable]
        if bad:
            info["status"] = "units-refused"
            for m in bad:
                self.note("%s.%s" % (schema, m), checks[m].describe())
            self.drop(schema)

    def drop(self, schema):
        """Forget what a refused table contributed."""
        self.events = [e for e in self.events if e["schema"] != schema]
        if schema in ("time-profile", "cpu-profile"):
            self.cpu.pop(schema, None)
            self.folded.pop(schema, None)
        elif schema == "gpu-counter-value":
            self.counters, self.counter_samples = {}, []
        elif schema == "gpu-counter-info":
            self.counter_info = {}
        elif schema == "metal-gpu-counter-intervals":
            self.counter_intervals = {}
        elif schema == "metal-gpu-intervals":
            self.gpu_intervals = {}
        elif schema == "metal-application-encoders-list":
            self.encoders = {}
        elif schema == "os-signpost":
            self.signposts, self.signpost_other = {}, Counter()
        elif schema == "time-info":
            self.time_info = None
        elif schema == "time-sample":
            self.time_sample = None
        for c in (self.other_process, self.no_process, self.missing_values, self.nonfinite, self.unchecked,
                  self.unidentified):
            c.pop(schema, None)

    def event(self, schema, kind, ts, name, tid, args, dur=None, ph=None):
        if ts is None or (self.opts.window and not (self.opts.window[0] <= ts <= self.opts.window[1])):
            return
        if kind not in self.opts.tracks:
            return
        self.events.append({"schema": schema, "kind": kind, "ts": ts, "dur": dur, "name": name, "tid": tid,
                            "args": args, "ph": ph or ("X" if dur is not None else "i")})

    # -- CPU samples
    def profile_row(self, schema, row):
        c = self.cpu.setdefault(schema, {"samples": 0, "weight": 0, "no_weight": 0, "threads": {},
                                         "states": Counter(), "self": Counter(), "self_w": Counter(),
                                         "incl": Counter(), "incl_w": Counter(), "processes": Counter(),
                                         "stacks": {}, "no_stack": 0})
        tid, label, _ = thread_info(row["thread"])
        pid, pname = process_info(row["process"])
        weight = as_int(row["weight"])
        c["samples"] += 1
        c["processes"]["%s" % pname] += 1
        t = c["threads"].setdefault(tid, {"label": label, "samples": 0, "weight": 0})
        t["samples"] += 1
        if weight is None:
            c["no_weight"] += 1  # counted as a sample, left out of every weight
        else:
            c["weight"] += weight
            t["weight"] += weight
        if row.get("thread-state") is not None:
            c["states"][row["thread-state"].text] += 1
        bt = row["stack"]
        if bt is None or not bt.kids:
            c["no_stack"] += 1
            frames = ()
        else:
            # the cache holds the backtrace itself, so its address is never reused for another one
            cached = c["stacks"].get(id(bt))
            if cached is not None and cached[0] is bt:
                frames = cached[1]
            else:
                frames = tuple(frame_name(f) for f in bt.kids if f is not None and f.tag == "frame")
                c["stacks"][id(bt)] = (bt, frames)
        if frames:
            c["self"][frames[0]] += 1
            for f in set(frames):
                c["incl"][f] += 1
            if weight is not None:
                c["self_w"][frames[0]] += weight
                for f in set(frames):
                    c["incl_w"][f] += weight
        if self.opts.thread and self.opts.thread not in label:
            return
        if self.opts.folded_weight == "samples" or weight is not None:
            folded = self.folded.setdefault(schema, Counter())
            folded[(label,) + tuple(reversed(frames))] += 1 if self.opts.folded_weight == "samples" else weight
        ts = as_int(row["time"])
        args = {"thread": label, "frames": list(frames[:8])}
        args["weight_cycles" if schema == "cpu-profile" else "weight_ns"] = weight
        self.event(schema, "cpu", ts, frames[0] if frames else "(no stack)", ("thread", tid, label), args)

    def row_time_profile(self, row):
        self.profile_row("time-profile", row)

    def row_cpu_profile(self, row):
        self.profile_row("cpu-profile", row)

    def row_time_sample(self, row):
        ts = self.time_sample = self.time_sample or {"samples": 0, "threads": Counter(), "kinds": Counter()}
        ts["samples"] += 1
        ts["threads"][thread_info(row["thread"])[1]] += 1
        kind = row.get("sample-type")
        ts["kinds"][kind.fmt if kind is not None else "?"] += 1

    # -- GPU counters (device-wide: no process column)
    def counter_key(self, schema, row):
        """(accelerator id, counter id); None when either is unreadable (an absent accelerator column is None)."""
        cid = as_int(row["counter-id"])
        acc = as_int(row.get("accelerator-id"))
        if cid is None or ("accelerator-id" in row and acc is None):
            self.unidentified[schema] += 1
            return None
        return acc, cid

    def row_gpu_counter_info(self, row):
        key = self.counter_key("gpu-counter-info", row)
        if key is None:
            return
        unit = row.get("type")
        desc = {"name": row["name"].text if row["name"] is not None else None,
                "unit": unit.text if unit is not None and unit.text else None,
                "max_value": as_int(row.get("max-value")),
                "description": row["description"].text if row.get("description") is not None else None}
        prev = self.counter_info.get(key)
        if prev is not None and (prev["name"], prev["unit"]) != (desc["name"], desc["unit"]):
            prev["ambiguous"] = True
        elif prev is None:
            self.counter_info[key] = desc

    def row_gpu_counter_value(self, row):
        key = self.counter_key("gpu-counter-value", row)
        if key is None:
            return
        value, bad = as_float(row["value"])
        ts = as_int(row["timestamp"])
        if bad:
            self.nonfinite["gpu-counter-value"] += 1
            return
        if value is None or ts is None:
            self.missing_values["gpu-counter-value"] += 1
            return
        self.counters.setdefault(key, []).append(value)
        self.counter_samples.append((ts, key, value))

    def counter_unit(self, key):
        d = self.counter_info.get(key)
        return d["unit"] if d and d["name"] and not d.get("ambiguous") else None

    def counter_label(self, key):
        """The series name: the counter's name, with its id when another counter of that accelerator has the same
        name, and its accelerator when values come from several."""
        accelerators = {k[0] for k in self.counters}
        d = self.counter_info.get(key) or {}
        name = d.get("name") or "counter %s" % key[1]
        twins = [k for k, o in self.counter_info.items() if k != key and k[0] == key[0] and o.get("name") == name]
        return name + (" [id %s]" % key[1] if twins else "") + (
            " [accelerator %s]" % key[0] if len(accelerators) > 1 else "")

    def row_metal_gpu_counter_intervals(self, row):
        name = row["name"].text if row["name"] is not None else "?"
        value, bad = as_float(row["value"])
        ts = as_int(row["start"])
        if bad:
            self.nonfinite["metal-gpu-counter-intervals"] += 1
            return
        if value is None or ts is None:
            self.missing_values["metal-gpu-counter-intervals"] += 1
            return
        pct = row.get("is-percentage")
        unit = "%" if pct is not None and pct.text == "1" else None
        self.counter_intervals.setdefault((name, unit), []).append(value)
        if unit:  # values without a unit are counted only, never plotted
            self.event("metal-gpu-counter-intervals", "counters", ts, "%s (%s)" % (name, unit), None,
                       {"value": value}, ph="C")

    # -- GPU intervals and encoders
    def row_metal_gpu_intervals(self, row):
        channel = row["channel-name"].text if row["channel-name"] is not None else "?"
        start, dur = as_int(row["start"]), as_int(row["duration"])
        if start is None or dur is None:
            self.missing_values["metal-gpu-intervals"] += 1
            return
        self.gpu_intervals.setdefault(channel, []).append(dur)
        args = {k: (row[k].fmt or row[k].text) for k in ("event-label", "state", "cmdbuffer-id", "encoder-id",
                                                         "gpu-submission-id", "frame-number")
                if row.get(k) is not None}
        label = row.get("event-label")
        self.event("metal-gpu-intervals", "gpu", start,
                   (label.fmt or label.text) if label is not None else channel, ("lane", "gpu " + channel), args,
                   dur=dur)

    def row_metal_application_encoders_list(self, row):
        kind = row.get("event-type")
        kind = (kind.fmt or kind.text) if kind is not None else "?"
        start, dur = as_int(row["start"]), as_int(row["duration"])
        if start is None or dur is None:
            self.missing_values["metal-application-encoders-list"] += 1
            return
        self.encoders.setdefault(kind, []).append(dur)
        tid, label, _ = thread_info(row["thread"])
        args = {k: (row[k].fmt or row[k].text) for k in ("cmdbuffer-label", "encoder-label", "cmdbuffer-id",
                                                         "encoder-id") if row.get(k) is not None}
        self.event("metal-application-encoders-list", "gpu", start, kind, ("lane", "encoders " + label), args, dur=dur)

    # -- signposts
    def row_os_signpost(self, row):
        subsystem = row["subsystem"].text if row["subsystem"] is not None else ""
        category = row["category"].text if row["category"] is not None else ""
        name = row["name"].text if row["name"] is not None else "?"
        kind = row["event-type"].text if row["event-type"] is not None else "?"
        ts = as_int(row["time"])
        if ts is None:
            self.missing_values["os-signpost"] += 1
            return
        pid, _ = process_info(row["process"])
        fields = message_fields(row["message"])
        if subsystem != "leo":
            self.signpost_other["%s / %s" % (subsystem or "-", category or "-")] += 1
            if self.opts.signposts != "all":
                return
        key = (subsystem, category, name)
        s = self.signposts.setdefault(key, {"durations": [], "events": 0, "begins": {}, "unmatched_end": 0,
                                            "truncated": 0})
        ident = (pid, row["identifier"].text if row["identifier"] is not None else None)
        if kind == "Begin":
            s["begins"][ident] = (ts, fields)
        elif kind == "End":
            begin = s["begins"].pop(ident, None)
            if begin is None:
                s["unmatched_end"] += 1
                return
            if fields.get("truncated") == 1 or begin[1].get("truncated") == 1:
                s["truncated"] += 1  # closed at stop, not by its phase: no duration (docs/ops.md)
                return
            dur = ts - begin[0]
            if dur < 0:
                self.missing_values["os-signpost"] += 1  # an end before its begin: no interval
                return
            s["durations"].append(dur)
            args = dict(begin[1])
            args.update({"end_" + k: v for k, v in fields.items() if begin[1].get(k) != v})
            self.event("os-signpost", "signposts", begin[0], name, ("lane", "%s/%s %s" % (subsystem, category, name)),
                       args, dur=dur)
        else:
            s["events"] += 1
            self.event("os-signpost", "signposts", ts, name, ("lane", "%s/%s events" % (subsystem, category)), fields)

    def row_time_info(self, row):
        epoch = as_int(row["mabs-epoch"])
        tb = row["timebase-info"]
        parts = [as_int(k) for k in tb.kids] if tb is not None else []
        if epoch is None or len(parts) != 2 or None in parts or not parts[0] or not parts[1]:
            self.time_info_error = "mabs-epoch or timebase not readable"
        elif self.time_info is not None:
            self.time_info_error = "more than one time-info row"
        else:
            self.time_info = {"mabs_epoch_ticks": epoch, "timebase": parts, "epoch_ns": epoch * parts[0] // parts[1]}

    def finish(self):
        """Counter tracks once descriptors are known, and the notes on rows left out."""
        for ts, key, value in self.counter_samples:
            unit = self.counter_unit(key)
            if unit:  # count only otherwise: never plotted
                self.event("gpu-counter-value", "counters", ts, "%s (%s)" % (self.counter_label(key), unit), None,
                           {"value": value}, ph="C")
        self.counter_samples = []
        values_read = self.tables.get("gpu-counter-value", {}).get("status") in ("read", "empty")
        for key, d in self.counter_info.items():
            if key not in self.counters and values_read:
                self.note("GPU counter %r" % d["name"], "described in gpu-counter-info, but gpu-counter-value has no "
                                                       "value for it (not sampled, or only shown in Instruments)")
        for key in self.counters:
            d = self.counter_info.get(key)
            what = "GPU counter %s of accelerator %s" % (key[1], key[0])
            if d is None:
                self.note(what, "values without a gpu-counter-info descriptor of that accelerator and id: no name "
                                "or unit, count only")
            elif d.get("ambiguous"):
                self.note(what, "gpu-counter-info gives it two names or units: count only")
            elif not d["unit"] or not d["name"]:
                self.note("GPU counter %r" % d["name"], "gpu-counter-info gives no name or unit (type): count only")
        for (name, unit) in self.counter_intervals:
            if not unit:
                self.note("GPU counter interval %r" % name, "not marked as a percentage and the export gives no "
                                                          "other unit: count only, not plotted")
        for schema, n in sorted(self.unchecked.items()):
            self.note("%s unchecked rows" % schema, "%d row%s whose time, duration or weight could not be checked "
                                                     "against its display text (or is negative) left out" % (
                                                         n, "" if n == 1 else "s"))
        for schema, n in sorted(self.unidentified.items()):
            self.note("%s unidentified" % schema, "%d row%s without a readable counter or accelerator id: not "
                                                   "joined, count only" % (n, "" if n == 1 else "s"))
        for schema, n in sorted(self.nonfinite.items()):
            self.note("%s values" % schema, "%d NaN or infinite value%s left out" % (n, "" if n == 1 else "s"))
        for schema, n in sorted(self.missing_values.items()):
            self.note("%s rows" % schema, "%d row%s without a time, duration or value left out" % (
                n, "" if n == 1 else "s"))
        for schema, n in sorted(self.other_process.items()):
            self.note("%s other processes" % schema, "%d row%s of processes other than pid %d (%s) left out" % (
                n, "" if n == 1 else "s", self.rank_pid, self.pid_source))
        for schema, n in sorted(self.no_process.items()):
            self.note("%s without process" % schema, "%d row%s naming no process left out" % (
                n, "" if n == 1 else "s"))
        for schema, pids in sorted(self.seen_pids.items()):
            if len(pids) > 1:
                self.note("%s processes" % schema, "rows of %d processes mixed (pids %s): no rank pid to choose "
                                                   "from" % (len(pids), sorted(p for p in pids if p is not None)))
        for schema, p in self.cpu.items():
            if p["no_weight"]:
                self.note("%s weight" % schema, "%d samples without a weight: counted, left out of the weights"
                          % p["no_weight"])
        if any(s["truncated"] for s in self.signposts.values()):
            self.note("truncated signposts", "intervals closed at stop (truncated=1) have no duration and no slice")

    # -- alignment
    def align(self):
        a = self.alignment = {"status": "unaligned", "method": "leo_clock_sync markers: offset = mach_ns - trace ns",
                              "tolerance_ns": int(self.opts.tolerance_us * 1000)}
        tol = a["tolerance_ns"]
        info = self.tables.get("os-signpost")
        if info is None or info["status"] not in ("read", "empty"):
            a["reason"] = "no usable os-signpost export (status %s)" % (info["status"] if info else "missing")
            return self.unaligned(a)
        pid = self.rank_pid if self.pid_source in ("--pid", "capture metadata") else None
        marks, bad = [], []
        for m in self.markers:
            f = m["fields"]
            why = marker_problem(m)
            if why and why.startswith("fields"):
                bad.append(why)
                continue
            if f["rank"] != self.rank:
                continue
            if why:
                bad.append(why)
                continue
            if pid is not None and f["pid"] != pid:
                continue
            marks.append(dict(f, ts=m["ts"]))
        a["markers"] = marks
        if bad:
            a["reason"] = "malformed leo_clock_sync marker(s): %s" % "; ".join(bad)
            return self.unaligned(a)
        pids = sorted({m["pid"] for m in marks})
        if len(pids) > 1:
            a["reason"] = "markers of rank %d from several processes %s: pass --pid %d=PID" % (self.rank, pids,
                                                                                               self.rank)
            return self.unaligned(a)
        starts = [m for m in marks if m["stop"] == 0]
        stops = [m for m in marks if m["stop"] == 1]
        if len(starts) > 1 or len(stops) > 1:
            a["reason"] = "%d start and %d shutdown markers for one process" % (len(starts), len(stops))
            return self.unaligned(a)
        if starts and stops and not (stops[0]["ts"] > starts[0]["ts"] and stops[0]["mach_ns"] > starts[0]["mach_ns"]
                                     and stops[0]["wall_ns"] >= starts[0]["wall_ns"]):
            a["reason"] = "the shutdown marker is not after the start marker (trace time, mach_ns and wall_ns)"
            return self.unaligned(a)
        clock = self.opts.clock_files.get(self.rank)
        if clock:
            try:
                lines = read_clock_file(clock)
            except (OSError, ValueError) as e:
                a["reason"] = "cannot read %s: %s" % (os.path.basename(clock), e)
                return self.unaligned(a)
            a["clock_file"] = os.path.basename(clock)
            keys = {(l["rank"], l["pid"], l["mach_ns"], l["wall_ns"], l["stop"]) for l in lines}
            for m in marks:
                if (m["rank"], m["pid"], m["mach_ns"], m["wall_ns"], m["stop"]) not in keys:
                    a["reason"] = ("marker (stop=%d, mach_ns %d) is not in %s: the capture and the run dir disagree"
                                   % (m["stop"], m["mach_ns"], os.path.basename(clock)))
                    return self.unaligned(a)
            if not marks and any(l["rank"] == self.rank and pid in (None, l["pid"]) for l in lines):
                a["reason"] = ("%s has markers but the capture has none: it started after the rank's startup "
                               "marker and ended before its shutdown marker" % os.path.basename(clock))
                return self.unaligned(a)
        else:
            self.note("signpost-clock.jsonl", "not found for rank %d: markers not cross-checked" % self.rank)
        if not marks:
            a["reason"] = ("no leo_clock_sync marker of rank %d in the capture (LEO_SIGNPOST=1 unset, the os_signpost "
                           "instrument missing, or recording started after startup and stopped before shutdown)"
                           % self.rank)
            return self.unaligned(a)
        if self.rank_pid is not None and marks[0]["pid"] != self.rank_pid:
            a["reason"] = "the markers' pid %d is not the rank's pid %d" % (marks[0]["pid"], self.rank_pid)
            return self.unaligned(a)
        offsets = [(m["stop"], m["mach_ns"] - m["ts"]) for m in sorted(marks, key=lambda m: m["stop"])]
        a["offset_ns"] = offsets[0][1]
        a["anchor"] = "start" if offsets[0][0] == 0 else "shutdown"
        a["pid"] = marks[0]["pid"]
        if len(offsets) == 2:
            a["drift_ns"] = offsets[1][1] - offsets[0][1]
            if abs(a["drift_ns"]) > tol:
                a["reason"] = "start and shutdown offsets differ by %d ns, beyond the tolerance %d ns" % (
                    a["drift_ns"], tol)
                return self.unaligned(a)
        else:
            a["drift_ns"] = None
            self.note("alignment drift", "only the %s marker: the offset is not checked against a second marker"
                      % a["anchor"])
        if "time-info" in self.files:
            ti = self.tables.get("time-info", {})
            if ti.get("status") != "read" or self.time_info is None or self.time_info_error:
                a["reason"] = "time-info was exported but is not usable (status %s%s)" % (
                    ti.get("status"), ", " + self.time_info_error if self.time_info_error else "")
                return self.unaligned(a)
            a["time_info_epoch_ns"] = self.time_info["epoch_ns"]
            a["time_info_diff_ns"] = a["offset_ns"] - self.time_info["epoch_ns"]
            if abs(a["time_info_diff_ns"]) > tol:
                a["reason"] = ("marker offset and time-info's run epoch differ by %d ns, beyond the tolerance %d ns: "
                               "not the mach clock" % (a["time_info_diff_ns"], tol))
                return self.unaligned(a)
        a["status"] = "aligned"
        a.pop("reason", None)

    def unaligned(self, a):
        a["status"] = "unaligned"
        self.note("clock alignment", a["reason"] + "; tracks stay on trace time (ns since the trace start)")


def marker_problem(m):
    """Why a collected leo_clock_sync row is no valid marker, or None: its fields, its kind and category, and the
    process that emitted it."""
    f = m["fields"]
    if not all(isinstance(f.get(k), int) for k in ("rank", "pid", "mach_ns", "wall_ns", "stop")) \
            or f["stop"] not in (0, 1) or m["ts"] is None:
        return "fields %s" % sorted(f)
    if m["kind"] != "Event" or m["category"] != "clock":
        return "marker is a %r in category %r, not an Event of category 'clock'" % (m["kind"], m["category"])
    if m["pid"] != f["pid"]:
        return "marker pid %d emitted by process %s" % (f["pid"], m["pid"])
    return None


def counter_sets(toc_text, run_position):
    """`Counter Set: X` per instrument from the recording settings of the run at that position (xctrace spells
    the tag `intruments-recording-settings`)."""
    out = {}
    runs = re.findall(r"<run\b.*?</run>", toc_text, re.S)
    text = runs[run_position - 1] if 0 < run_position <= len(runs) else ""
    for m in re.finditer(r'<instrument name="([^"]+)">(.*?)</instrument>', text, re.S):
        cs = re.search(r"<value>Counter Set: ([^<]*)</value>", m.group(2))
        if cs:
            out[m.group(1)] = cs.group(1).strip()
    return out


def message_fields(v):
    """Numeric `key=value` fields of an os_signpost message from its typed parts (never its display text, which
    has thousands separators)."""
    if v is None:
        return {}
    fields, key = {}, None
    for k in v.kids:
        if k is None:
            continue
        if k.tag == "narrative-text":
            key = k.text.strip().rstrip("=").strip() or None
        elif key is not None:
            n = as_int(k)
            fields[key] = n if n is not None else k.text
            key = None
    return fields


def read_clock_file(path):
    out = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("name") != "leo_clock_sync" or not all(
                    isinstance(d.get(k), int) and not isinstance(d.get(k), bool)
                    for k in ("rank", "pid", "mach_ns", "wall_ns", "stop")):
                raise ValueError("line %d is not a leo_clock_sync marker" % n)
            out.append(d)
    return out


# --- inputs ---------------------------------------------------------------------------------------------------


def discover(inst_dir):
    """Captures in a run's instruments/ dir: {rank: [(stem, {schema: path}, toc, metadata)]}."""
    names = sorted(os.listdir(inst_dir)) if os.path.isdir(inst_dir) else []
    stems = set()
    for n in names:
        for ext in (".toc.xml", ".metadata.json"):
            if n.endswith(ext) and re.match(r"rank\d+-", n):
                stems.add(n[: -len(ext)])
    for n in names:
        if n.endswith(".xml") and not n.endswith(".toc.xml") and re.match(r"rank\d+-", n):
            if not any(n.startswith(s + ".") for s in stems):
                stems.add(n[:-4].rsplit(".", 1)[0])
    out = defaultdict(list)
    for stem in sorted(stems):
        files = {}
        for n in names:
            if n.startswith(stem + ".") and n.endswith(".xml") and not n.endswith(".toc.xml"):
                schema = n[len(stem) + 1: -4]
                # a longer stem (rank1-x-2) owns its own files
                if "." in schema or any(o != stem and o.startswith(stem) and n.startswith(o + ".") for o in stems):
                    continue
                files[schema] = os.path.join(inst_dir, n)
        toc = os.path.join(inst_dir, stem + ".toc.xml")
        meta = os.path.join(inst_dir, stem + ".metadata.json")
        rank = int(re.match(r"rank(\d+)-", stem).group(1))
        out[rank].append((stem, files, toc if os.path.exists(toc) else None, meta if os.path.exists(meta) else None))
    return out


def explicit(prefix):
    """One capture from a stem path: PREFIX.<schema>.xml, PREFIX.toc.xml, PREFIX.metadata.json."""
    d, stem = os.path.split(prefix.rstrip("/"))
    d = d or "."
    files = {}
    for n in sorted(os.listdir(d)):
        if n.startswith(stem + ".") and n.endswith(".xml") and not n.endswith(".toc.xml"):
            schema = n[len(stem) + 1: -4]
            if "." not in schema:
                files[schema] = os.path.join(d, n)
    toc = prefix + ".toc.xml"
    meta = prefix + ".metadata.json"
    return stem, files, toc if os.path.exists(toc) else None, meta if os.path.exists(meta) else None


def rank_map(values, what, conv=str):
    out = {}
    for v in values or []:
        r, sep, rest = v.partition("=")
        if not sep or not r.isdigit():
            raise ValueError("%s %r: expected RANK=VALUE" % (what, v))
        out.setdefault(int(r), []).append(conv(rest))
    return out


# --- timeline origin ------------------------------------------------------------------------------------------


def timeline_origins(rank_dirs, ranks, timeline_rows):
    """Per rank: the origin (mach ns) tools/timeline-report.py gives that rank in timeline.json when run on the
    rank 0 and rank 1 dirs without --view, --rank, --from-ns or --to-ns, by its own code: its earliest exported event,
    ranks independently zero-based, or, when its transport handshakes give a cross-rank offset interval, the common
    base with rank 1 shifted by the interval's midpoint. Also the timeline rows to export and what was applied."""
    tr = load_module("timeline_report", "timeline-report.py")
    notes, rows, events, sel = {}, {}, {}, {}
    info = {"mode": "independent", "bounds_ns": None, "midpoint_ns": None, "origins": {}, "selected": {}}
    for r in ranks:
        d = rank_dirs.get(r)
        if not d or not any(os.path.exists(os.path.join(d, f)) for f in tr.FILES):
            notes[r] = "no timeline JSONL in %s" % (d or "the rank dir")
            events[r] = []
            continue
        try:
            events[r] = tr.load(d, r, 10 ** 7)
        except (ValueError, OSError) as e:
            notes[r] = "timeline not usable (timeline-report refuses it too): %s" % e
            continue
    for r, evs in events.items():
        sel[r] = [e for e in evs if not e["name"].startswith("timeline_") and not tr.zero_gpu_span(e)]
        if evs and not sel[r]:
            notes[r] = "timeline has no exported events"
    origins = {r: min(e["start_ns"] for e in s) for r, s in sel.items() if s}
    if 0 in events and 1 in events:
        try:
            bounds, _ = tr.alignment(events[0], events[1])
        except tr.ClockInconsistent as e:
            bounds = None
            info["mode"] = "independent: timeline-report finds no constant offset (%s)" % e
        except ValueError as e:
            bounds = None
            info["mode"] = "none: timeline-report refuses these timelines (%s)" % e
            for r in list(origins):
                notes[r] = "timeline-report refuses the rank timelines: %s" % e
            origins = {}
        if bounds is not None and 0 in origins and 1 in origins:
            mid = (bounds[0] + bounds[1]) / 2
            base = min(origins[0], origins[1] + mid)
            origins = {0: base, 1: base - mid}
            info.update(mode="cross-rank: rank 1 shifted by timeline-report's causal-interval midpoint",
                        bounds_ns=list(bounds), midpoint_ns=mid)
    if timeline_rows:
        rows = {r: [e for e in s if any(p in e["name"] for p in timeline_rows)] for r, s in sel.items() if r in origins}
    info["origins"] = dict(origins)
    info["selected"] = sel
    return origins, notes, rows, info


def verify_merge(m, origins, info):
    """Why a timeline.json is not the one timeline-report exports from these JSONL files on the origins used here, or
    None: per rank pid, every event's name, id, ts and duration must be one of the rank's selected JSONL rows,
    (start - origin) / 1000 and (end - start) / 1000, one for one."""
    events = m.get("traceEvents") if isinstance(m, dict) else None
    if not isinstance(events, list):
        return "no traceEvents list"

    def key(name, ident, ts, dur):
        return (str(name), str(ident), ts, dur)

    def same(a, b):
        return a[:2] == b[:2] and abs(a[2] - b[2]) <= 1e-3 and (
            a[3] is None and b[3] is None or a[3] is not None and b[3] is not None and abs(a[3] - b[3]) <= 1e-3)

    for r in (0, 1):
        mine = [e for e in events if isinstance(e, dict) and e.get("pid") == r and e.get("ph") != "M"]
        sel = info.get("selected", {}).get(r) or []
        if not mine and not sel:
            continue
        if r not in origins or not sel:
            return "rank %d: timeline.json has events but no origin could be established here" % r
        if len(mine) != len(sel):
            return ("rank %d: timeline.json has %d events, the rank's JSONL gives %d (another --view, --rank or "
                    "window, or other files)" % (r, len(mine), len(sel)))
        try:
            got = sorted([key(e.get("name"), (e.get("args") or {}).get("id"), float(e["ts"]),
                              float(e["dur"]) if "dur" in e else None) for e in mine], key=lambda t: t[:3])
        except (KeyError, TypeError, ValueError):
            return "rank %d: timeline.json events without a numeric ts" % r
        want = sorted([key(e["name"], e["id"], (e["start_ns"] - origins[r]) / 1000,
                           (e["end_ns"] - e["start_ns"]) / 1000 if e["end_ns"] != e["start_ns"] else None)
                       for e in sel], key=lambda t: t[:3])
        for a, b in zip(got, want):
            if not same(a, b):
                return ("rank %d: timeline.json's events are not this rank's JSONL rows on the origin used here "
                        "(%s where the JSONL gives %s)" % (r, a, b))
    return None


# --- outputs --------------------------------------------------------------------------------------------------


def top(counter, weights, n):
    return [{"frame": f, "samples": c, "weight": weights[f]} for f, c in counter.most_common(n)]


def capture_summary(c, opts):
    s = {"stem": c.stem, "files": {k: os.path.basename(v) for k, v in sorted(c.files.items())},
         "toc": None, "metadata": None, "alignment": c.alignment, "tables": c.tables, "cpu": {}, "gpu_counters": [],
         "gpu_counter_intervals": [], "gpu_intervals": [], "encoders": [], "signposts": [], "folded": {},
         "not_available": [{"item": i, "reason": r} for i, r in c.missing],
         "run": c.opts.run, "rank_pid": c.rank_pid, "pid_source": c.pid_source,
         "left_out": {"other_processes": dict(c.other_process), "no_process": dict(c.no_process),
                      "missing_values": dict(c.missing_values), "non_finite": dict(c.nonfinite),
                      "unchecked_times": dict(c.unchecked), "unidentified_counters": dict(c.unidentified)}}
    if c.toc:
        s["toc"] = {k: c.toc.get(k) for k in ("template", "start", "end", "duration_s", "end_reason",
                                               "instruments_version", "process", "counter_sets")}
    if c.metadata:
        s["metadata"] = {k: c.metadata.get(k) for k in ("rank", "host", "pid", "template", "instruments",
                                                         "xctrace_version", "status", "start_utc", "end_utc")}
    for schema, p in c.cpu.items():
        unit = "cycles" if schema == "cpu-profile" else "ns"
        s["cpu"][schema] = {
            "samples": p["samples"], "weight": p["weight"], "weight_unit": unit, "no_weight": p["no_weight"],
            "no_stack": p["no_stack"],
            "processes": dict(p["processes"]), "states": dict(p["states"]),
            "threads": [{"tid": t, **v} for t, v in sorted(p["threads"].items(), key=lambda kv: -kv[1]["samples"])],
            "top_self": top(p["self"], p["self_w"], opts.top), "top_inclusive": top(p["incl"], p["incl_w"], opts.top)}
    if c.time_sample:
        s["time_sample"] = {"samples": c.time_sample["samples"], "threads": dict(c.time_sample["threads"]),
                            "kinds": dict(c.time_sample["kinds"])}
    for key, values in sorted(c.counters.items(), key=lambda kv: tuple((x is None, x or 0) for x in kv[0])):
        d = c.counter_info.get(key) or {}
        unit = c.counter_unit(key)
        row = {"accelerator_id": key[0], "counter_id": key[1], "name": d.get("name"), "unit": unit,
               "max_value": d.get("max_value"), "description": d.get("description"), "count": len(values),
               "scope": "device-wide (not per process)"}
        if unit:
            st = stats(values)
            if unit.lower() in ("percentage", "%"):
                st.pop("sum")  # a sum of percentages means nothing
            row.update(st)
        s["gpu_counters"].append(row)
    for (name, unit), values in sorted(c.counter_intervals.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        row = {"name": name, "unit": unit, "count": len(values), "scope": "device-wide (not per process)"}
        if unit:
            st = stats(values)
            st.pop("sum")
            row.update(st)
        s["gpu_counter_intervals"].append(row)
    for key, out in (("gpu_intervals", c.gpu_intervals), ("encoders", c.encoders)):
        for name, durs in sorted(out.items()):
            s[key].append(dict(stats(durs), name=name, unit="ns"))
    for (sub, cat, name), d in sorted(c.signposts.items()):
        row = {"subsystem": sub, "category": cat, "name": name, "intervals": len(d["durations"]), "events": d["events"],
               "unmatched_begin": len(d["begins"]), "unmatched_end": d["unmatched_end"], "truncated": d["truncated"]}
        if d["durations"]:
            row["duration_ns"] = stats(d["durations"])
        s["signposts"].append(row)
    s["signposts_other_subsystems"] = dict(c.signpost_other)
    return s


def write_folded(c, out_dir, opts):
    out = {}
    for schema, folded in c.folded.items():
        lines = folded.most_common()
        kept = lines[: opts.folded_max_lines]
        name = "%s.%s.folded" % (c.stem, schema)
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            for stack, n in kept:
                f.write("%s %d\n" % (";".join(stack), n))
        out[schema] = {"file": name, "stacks": len(lines), "written": len(kept), "weight": opts.folded_weight,
                       "dropped_weight": sum(n for _, n in lines[len(kept):]), "thread_filter": opts.thread}
        if len(kept) < len(lines):
            c.note("%s folded stacks" % schema, "%d of %d distinct stacks written (--folded-max-lines); the rest "
                                                "carry %d %s" % (len(kept), len(lines), out[schema]["dropped_weight"],
                                                                  opts.folded_weight))
    return out


def rank_markdown(rank, caps, rank_missing, origin_note):
    L = ["# Rank %d: Instruments report" % rank, "",
         "Generated by tools/instruments-report.py from `xctrace export` XML. Samples are statistical; "
         "profiling perturbs the rank: never compare these numbers with timed runs.", ""]
    if origin_note:
        L += ["Trace origin: %s." % origin_note, ""]
    for s in caps:
        L += ["## Capture `%s`" % s["stem"], ""]
        if s["toc"]:
            t = s["toc"]
            L.append("Template %s, %s s from %s (%s), Instruments %s." % (
                t["template"], t["duration_s"], t["start"], t["end_reason"], t["instruments_version"]))
            if t.get("counter_sets"):
                L.append("GPU counter sets: %s." % ", ".join("%s: %s" % kv for kv in sorted(t["counter_sets"].items())))
        if s["metadata"]:
            m = s["metadata"]
            L.append("Recorder: host %s, pid %s, status %s, xctrace %s." % (m["host"], m["pid"], m["status"],
                                                                          m["xctrace_version"]))
        L.append("Run %d. Rank process: %s." % (
            s["run"], "pid %d (%s); rows of other processes are left out" % (s["rank_pid"], s["pid_source"])
            if s["rank_pid"] is not None else "unknown, rows of every process included"))
        a = s["alignment"]
        L += ["", "### Clock alignment", ""]
        if a["status"] == "aligned":
            L.append("Aligned to the rank's mach clock (Leo's timeline clock): offset %d ns from the %s marker "
                     "(pid %d); start-to-shutdown drift %s (tolerance %d ns)%s." % (
                         a["offset_ns"], a["anchor"], a["pid"],
                         "%d ns" % a["drift_ns"] if a.get("drift_ns") is not None else "not checked (one marker)",
                         a["tolerance_ns"],
                         "; time-info run epoch differs by %d ns" % a["time_info_diff_ns"]
                         if "time_info_diff_ns" in a else ""))
        else:
            L.append("**Unaligned**: %s. Tracks use trace time (ns since the trace start)." % a["reason"])
        for schema, p in s["cpu"].items():
            unit = p["weight_unit"]
            total = ms(p["weight"]) + " ms" if unit == "ns" else "%d cycles" % p["weight"]
            L += ["", "### CPU samples (`%s`)" % schema, "",
                  "%d samples, weight %s (%s; %d samples without a weight left out of it), %d without a stack. "
                  "States: %s." % (
                      p["samples"], total, "time-weighted" if unit == "ns" else "cycle-weighted", p["no_weight"],
                      p["no_stack"], ", ".join("%s %d" % kv for kv in sorted(p["states"].items())) or "—"),
                  "", "| Thread | tid | Samples | Weight (%s) |" % ("ms" if unit == "ns" else "cycles"), "|---|---|---|---|"]
            for t in p["threads"]:
                L.append("| %s | %s | %d | %s |" % (md(t["label"]), t["tid"], t["samples"],
                                                     ms(t["weight"]) if unit == "ns" else t["weight"]))
            for title, key in (("Top frames, self", "top_self"), ("Top frames, inclusive", "top_inclusive")):
                L += ["", "%s:" % title, "", "| Frame | Samples | % |", "|---|---|---|"]
                for f in p[key]:
                    L.append("| %s | %d | %.1f |" % (md(f["frame"][:120]), f["samples"],
                                                      100.0 * f["samples"] / max(p["samples"], 1)))
            if schema in s["folded"]:
                fo = s["folded"][schema]
                L += ["", "Folded stacks: `%s` (%d of %d stacks, counts are %s%s)." % (
                    fo["file"], fo["written"], fo["stacks"], fo["weight"],
                    ", threads matching %r" % fo["thread_filter"] if fo["thread_filter"] else "")]
        if s.get("time_sample"):
            t = s["time_sample"]
            L += ["", "### Raw samples (`time-sample`)", "",
                  "%d samples (kinds: %s). Their stacks are unsymbolicated addresses: hot frames come from "
                  "`time-profile`." % (t["samples"], ", ".join("%s %d" % kv for kv in sorted(t["kinds"].items())))]
        if s["gpu_counters"]:
            L += ["", "### GPU counters (`gpu-counter-value`, device-wide, not per process)", "",
                  "| Counter | Accelerator | Unit (type) | Samples | Min | Mean | Max |",
                  "|---|---|---|---|---|---|---|"]
            for g in s["gpu_counters"]:
                L.append("| %s | %s | %s | %d | %s | %s | %s |" % (md(g["name"] or "id %s" % g["counter_id"]),
                                                                  g["accelerator_id"], g["unit"] or "unknown", g["count"],
                                                             *(("%.4g" % g[k]) if k in g else "—"
                                                               for k in ("min", "mean", "max"))))
        if s["gpu_counter_intervals"]:
            L += ["", "### GPU counter intervals (device-wide)", "", "| Counter | Unit | Intervals | Min | Mean | Max |",
                  "|---|---|---|---|---|---|"]
            for g in s["gpu_counter_intervals"]:
                L.append("| %s | %s | %d | %s | %s | %s |" % (md(g["name"]), g["unit"] or "unknown", g["count"],
                                                             *(("%.4g" % g[k]) if k in g else "—"
                                                               for k in ("min", "mean", "max"))))
        for key, title in (("gpu_intervals", "GPU intervals (`metal-gpu-intervals`, by channel)"),
                           ("encoders", "Encoders (`metal-application-encoders-list`, by event type)")):
            if s[key]:
                L += ["", "### " + title, "", "| Name | Count | Min | Mean | Max | Sum (ms) |", "|---|---|---|---|---|---|"]
                for g in s[key]:
                    L.append("| %s | %d | %s | %s | %s | %s |" % (md(g["name"]), g["count"], ms(g["min"]),
                                                                 ms(g["mean"]), ms(g["max"]), ms(g["sum"])))
        if s["signposts"]:
            L += ["", "### Signposts", "", "| Subsystem / category | Name | Intervals | Events | min / mean / max (ms) "
                  "| Unmatched begin / end | Truncated |", "|---|---|---|---|---|---|---|"]
            for g in s["signposts"]:
                d = g.get("duration_ns")
                L.append("| %s / %s | %s | %d | %d | %s | %d / %d | %d |" % (
                    md(g["subsystem"]), md(g["category"]), md(g["name"]), g["intervals"], g["events"],
                    "%s / %s / %s" % (ms(d["min"]), ms(d["mean"]), ms(d["max"])) if d else "—",
                    g["unmatched_begin"], g["unmatched_end"], g["truncated"]))
        if s["signposts_other_subsystems"]:
            L += ["", "Other subsystems' signpost rows (counted only): %s." % ", ".join(
                "%s %d" % kv for kv in sorted(s["signposts_other_subsystems"].items()))]
        L += ["", "### Tables read", "", "| Schema | File | Instances (empty) | Rows | Status | Time columns |",
              "|---|---|---|---|---|---|"]
        for schema, t in sorted(s["tables"].items()):
            L.append("| %s | %s | %d (%d) | %d | %s | %s |" % (schema, t["file"], t["instances"], t["empty_instances"],
                                                              t["rows"], t["status"],
                                                              md("; ".join("%s: %s" % kv for kv in sorted(t["units"].items())))
                                                              or "—"))
    L += ["", "## Not available / not reported", ""]
    items = list(rank_missing) + [(s["stem"], n["item"], n["reason"]) for s in caps for n in s["not_available"]]
    if not items:
        L.append("Nothing: every expected table was exported, read and used.")
    for it in items:
        if len(it) == 2:
            L.append("- **%s**: %s" % it)
        else:
            L.append("- `%s` **%s**: %s" % it)
    return "\n".join(L) + "\n"


def lanes_for(events):
    """Assign overlapping slices of one lane key to separate tids, as timeline-report.py does."""
    heaps = defaultdict(list)
    counter = [0]
    out = []
    for e in sorted(events, key=lambda e: e["ts"]):
        heap = heaps[e["tid"]]
        if heap and heap[0][0] <= e["ts"]:
            _, tid = heapq.heappop(heap)
        else:
            counter[0] += 1
            tid = counter[0]
        heapq.heappush(heap, (e["ts"] + (e["dur"] or 0), tid))
        out.append((e, tid))
    return out


def build_trace(captures, origins, timeline_rows, opts):
    """Chrome / Perfetto JSON rows of every capture: pid (rank+1)*1000 + 10*capture + track kind, named by
    metadata events, never 0 or 1 (timeline.json's pids)."""
    rows, meta, notes = [], [], []
    by_rank = defaultdict(list)
    for c in captures:
        by_rank[c.rank].append(c)
    for rank, caps in sorted(by_rank.items()):
        for ci, c in enumerate(caps):
            a = c.alignment
            aligned = a["status"] == "aligned"
            origin = origins.get(rank) if aligned else None
            if aligned and origin is None:
                origin = a["offset_ns"]
            clock = ("aligned, mach ns origin %d" % origin) if aligned else "UNALIGNED, trace time: %s" % a["reason"]
            notes.append({"rank": rank, "stem": c.stem, "aligned": aligned, "origin_mach_ns": origin,
                          "offset_ns": a.get("offset_ns"), "drift_ns": a.get("drift_ns"),
                          "reason": a.get("reason")})

            def ts(t):
                return (t + a["offset_ns"] - origin) / 1000 if aligned else t / 1000

            kinds = defaultdict(list)
            for e in c.events:
                if e["ts"] is not None:
                    kinds[e["kind"]].append(e)
            for kind, evs in sorted(kinds.items()):
                pid = (rank + 1) * 1000 + 10 * ci + KIND_PID[kind]
                meta.append({"ph": "M", "name": "process_name", "pid": pid,
                             "args": {"name": "rank %d %s %s (%s; %s)" % (
                                 rank, kind, c.stem, "device-wide GPU counters, not per process" if kind == "counters"
                                 else "pid %s" % c.rank_pid if c.rank_pid is not None else "all processes", clock)}})
                meta.append({"ph": "M", "name": "process_sort_index", "pid": pid, "args": {"sort_index": pid}})
                if kind == "cpu":
                    seen = {}
                    for e in evs:
                        _, tid, label = e["tid"]
                        tid = tid or 0
                        if tid not in seen:
                            seen[tid] = label
                            meta.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": tid,
                                         "args": {"name": label}})
                        rows.append({"ph": "i", "s": "t", "name": e["name"], "cat": e["schema"], "pid": pid, "tid": tid,
                                     "ts": ts(e["ts"]), "args": e["args"]})
                elif kind == "counters":
                    for e in evs:
                        rows.append({"ph": "C", "name": e["name"], "cat": e["schema"], "pid": pid, "ts": ts(e["ts"]),
                                     "args": e["args"]})
                else:
                    names = {}
                    for e, tid in lanes_for(evs):
                        if tid not in names:
                            names[tid] = e["tid"][1]
                            meta.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": tid,
                                         "args": {"name": e["tid"][1]}})
                        row = {"ph": e["ph"], "name": e["name"], "cat": e["schema"], "pid": pid, "tid": tid,
                               "ts": ts(e["ts"]), "args": e["args"]}
                        if e["ph"] == "X":
                            row["dur"] = e["dur"] / 1000
                        else:
                            row["s"] = "t"
                        rows.append(row)
    for rank, evs in sorted(timeline_rows.items()):
        pid = (rank + 1) * 1000 + 900 + KIND_PID["timeline"]
        meta.append({"ph": "M", "name": "process_name", "pid": pid,
                     "args": {"name": "rank %d timeline rows (mach ns origin %d; GPU spans are Metal's GPU clock, "
                                      "the host clock only where the capture verified it)" % (rank, origins[rank])}})
        conv = [{"ts": e["start_ns"], "dur": e["end_ns"] - e["start_ns"], "tid": ("lane", e["name"]), "e": e}
                for e in evs]
        for x, tid in lanes_for(conv):
            e = x["e"]
            row = {"name": e["name"], "cat": e["source"], "pid": pid, "tid": tid, "ts": (e["start_ns"] - origins[rank]) / 1000,
                   "args": {k: v for k, v in e.items() if k not in ("name", "start_ns", "end_ns", "rank", "source")}}
            if x["dur"]:
                row.update(ph="X", dur=x["dur"] / 1000)
            else:
                row.update(ph="i", s="t")
            rows.append(row)
    return rows, meta, notes


# --- main -----------------------------------------------------------------------------------------------------


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", help="a run dir: captures from <run>/instruments/, rank dirs <run>/rank<N>")
    p.add_argument("--capture", action="append", metavar="RANK=PREFIX",
                   help="a capture's export prefix (PREFIX.<schema>.xml, PREFIX.toc.xml); repeatable")
    p.add_argument("--rank-dir", action="append", metavar="RANK=DIR",
                   help="the rank's run dir (timeline JSONL, signpost-clock.jsonl); default <run>/rank<N>")
    p.add_argument("--clock", action="append", metavar="RANK=FILE", help="signpost-clock.jsonl of the rank")
    p.add_argument("--pid", action="append", metavar="RANK=PID", help="the rank's pid, when the capture holds several")
    p.add_argument("--ranks", default="0,1", help="ranks expected (default 0,1); a missing one is reported")
    p.add_argument("--out", required=True)
    p.add_argument("--tolerance-us", type=float, default=DEFAULT_TOLERANCE_US, dest="tolerance_us",
                   help="largest accepted start/shutdown offset difference (default %(default)s µs)")
    p.add_argument("--origin", choices=("timeline", "trace"), default="timeline",
                   help="aligned ts origin: the rank's timeline.json origin (from its JSONL), else trace start")
    p.add_argument("--origin-ns", action="append", metavar="RANK=NS", help="explicit mach ns origin of a rank")
    p.add_argument("--run", type=int, default=1, help="the trace run the exports are of (export-schemas --run)")
    p.add_argument("--timeline-rows", action="append", metavar="SUBSTR",
                   help="also export the rank timeline rows whose name contains SUBSTR, on the same origin")
    p.add_argument("--merge", help="a timeline.json of tools/timeline-report.py to copy into the output trace")
    p.add_argument("--tracks", default="cpu,counters,gpu,signposts", help="trace tracks: %s" % ",".join(TRACKS[:4]))
    p.add_argument("--signposts", choices=("leo", "all"), default="leo", help="signpost subsystems to report")
    p.add_argument("--thread", help="only threads whose name contains this (folded stacks, CPU tracks)")
    p.add_argument("--window-ms", nargs=2, type=float, metavar=("FROM", "TO"),
                   help="trace tracks only within this trace-time window (ms since each trace start)")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--folded-max-lines", type=int, default=5000)
    p.add_argument("--folded-weight", choices=("samples", "weight"), default="samples")
    p.add_argument("--limit", type=int, default=20000, help="maximum trace events (default %(default)s)")
    a = p.parse_args(argv)
    if not a.run_dir and not a.capture:
        p.error("--run-dir or --capture is required")
    if min(a.limit, a.top, a.folded_max_lines) < 1 or a.tolerance_us < 0:
        p.error("limits must be positive")
    a.tracks = {t.strip() for t in a.tracks.split(",") if t.strip()}
    if a.timeline_rows:
        a.tracks.add("timeline")
    if a.tracks - set(TRACKS):
        p.error("unknown track(s) %s" % sorted(a.tracks - set(TRACKS)))
    a.window = tuple(int(x * 1e6) for x in a.window_ms) if a.window_ms else None
    return a


def main(argv=None):
    opts = parse_args(argv)
    ranks = [int(r) for r in opts.ranks.split(",") if r.strip()]
    found = defaultdict(list)
    if opts.run_dir:
        for r, caps in discover(os.path.join(opts.run_dir, "instruments")).items():
            found[r].extend(caps)
    for r, prefixes in rank_map(opts.capture, "--capture").items():
        for prefix in prefixes:
            found[r].append(explicit(prefix))
    rank_dirs = {r: v[-1] for r, v in rank_map(opts.rank_dir, "--rank-dir").items()}
    if opts.run_dir:
        for r in set(ranks) | set(found) | {0, 1}:
            rank_dirs.setdefault(r, os.path.join(opts.run_dir, "rank%d" % r))
    opts.clock_files = {r: v[-1] for r, v in rank_map(opts.clock, "--clock").items()}
    for r, d in rank_dirs.items():
        f = os.path.join(d, "signpost-clock.jsonl")
        if r not in opts.clock_files and os.path.exists(f):
            opts.clock_files[r] = f
    opts.pids = {r: v[-1] for r, v in rank_map(opts.pid, "--pid", int).items()}
    all_ranks = sorted(set(ranks) | set(found))
    origins, origin_notes, tl_rows, tl_info = {}, {}, {}, None
    if opts.origin == "timeline" or opts.timeline_rows:
        tl_ranks = sorted(set(all_ranks) | {r for r in (0, 1) if r in rank_dirs})
        origins, origin_notes, tl_rows, tl_info = timeline_origins(rank_dirs, tl_ranks, opts.timeline_rows)
    origins_used = dict(origins) if opts.origin == "timeline" else {}
    for r, v in rank_map(opts.origin_ns, "--origin-ns", int).items():
        origins_used[r] = v[-1]
    os.makedirs(opts.out, exist_ok=True)
    captures, written = [], []
    for r in all_ranks:
        rank_missing = []
        if not found.get(r):
            rank_missing.append(("rank %d capture" % r, "no export of rank %d (no capture: e.g. no xctrace on its "
                                 "host, `tools/instruments.py discover`; or its tables not exported)" % r))
        summaries = []
        for stem, files, toc, meta in found.get(r, []):
            c = Capture(r, stem, files, toc, meta, opts)
            c.read()
            captures.append(c)
        rank_caps = [c for c in captures if c.rank == r]
        for c in rank_caps:
            folded = write_folded(c, opts.out, opts)
            s = capture_summary(c, opts)
            s["folded"] = folded
            s["not_available"] = [{"item": i, "reason": why} for i, why in c.missing]
            summaries.append(s)
        if r in origins_used:
            origin_note = "mach ns %d (%s)" % (origins_used[r], "--origin-ns" if r not in origins or
                                              origins[r] != origins_used[r] else "the rank's timeline.json origin")
        else:
            origin_note = "each aligned capture's trace start in mach ns (%s)" % (
                origin_notes.get(r, "--origin trace"))
            if opts.origin == "timeline":
                rank_missing.append(("timeline origin", origin_notes.get(r, "no rank dir")))
        if r in tl_rows and r not in origins_used:
            tl_rows.pop(r)
            rank_missing.append(("timeline rows", "no mach ns origin for rank %d (--origin timeline or --origin-ns)"
                                 % r))
        if not any(c.alignment["status"] == "aligned" for c in rank_caps) and rank_caps:
            origin_note += "; no capture of this rank is aligned, so its tracks use trace time"
        cross = "captures not aligned across ranks: each rank is on its own mach clock"
        if tl_info and tl_info["midpoint_ns"] is not None and r in origins_used and origins_used.get(r) == origins.get(r):
            cross += ("; the origins follow timeline-report's cross-rank offset (rank 1 shifted by its midpoint %s ns, "
                      "interval %s ns), as in its timeline.json" % (tl_info["midpoint_ns"], tl_info["bounds_ns"]))
        doc = {"rank": r, "origin": origin_note, "origin_mach_ns": origins_used.get(r), "captures": summaries,
               "not_available": [{"item": i, "reason": why} for i, why in rank_missing], "cross_rank": cross}
        with open(os.path.join(opts.out, "rank%d.json" % r), "w") as f:
            json.dump(doc, f, indent=1, default=str, allow_nan=False)
            f.write("\n")
        with open(os.path.join(opts.out, "rank%d.md" % r), "w", encoding="utf-8") as f:
            f.write(rank_markdown(r, summaries, rank_missing, origin_note))
        written += ["rank%d.md" % r, "rank%d.json" % r] + [x["file"] for s in summaries for x in s["folded"].values()]
    rows, meta, notes = build_trace(captures, origins_used, tl_rows, opts)
    merged = None
    status = 0
    if opts.merge:
        with open(opts.merge) as f:
            m = json.load(f)
        why = verify_merge(m, origins_used, tl_info or {})
        merged = {"file": os.path.basename(opts.merge), "otherData": m.get("otherData") if isinstance(m, dict) else None}
        if why:
            print("instruments-report: not merging %s: %s" % (opts.merge, why), file=sys.stderr)
            merged["refused"] = why
            status = 1
        else:
            merged["events"] = len(m["traceEvents"])
            rows = m["traceEvents"] + rows

    if len(rows) > opts.limit:
        print("instruments-report: the trace has %d events, over --limit %d: not written; narrow it with "
              "--tracks, --thread or --window-ms" % (len(rows), opts.limit), file=sys.stderr)
        status = 1
    else:
        trace = {"traceEvents": meta + rows, "displayTimeUnit": "ns",
                 "otherData": {"captures": notes, "merged": merged, "timeline_alignment": tl_info and {
                                   k: tl_info[k] for k in ("mode", "bounds_ns", "midpoint_ns", "origins")},
                               "origins_used": origins_used,
                               "clock_note": "Per rank: aligned captures are in µs from the stated mach ns origin; "
                                             "unaligned ones in µs since their trace start. Captures are not aligned "
                                             "across ranks; the origins follow timeline_alignment. Timeline GPU spans "
                                             "use Metal's GPU clock (docs/ops.md)."}}
        with open(os.path.join(opts.out, "instruments.json"), "w") as f:
            json.dump(trace, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
        written.append("instruments.json")
    for w in written:
        print(os.path.join(opts.out, w))
    if not captures:
        print("instruments-report: no capture found", file=sys.stderr)
        status = 1
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print("instruments-report: %s" % error, file=sys.stderr)
        sys.exit(1)
