#!/usr/bin/env python3
"""Tests of tools/instruments-report.py on trimmed real exports (fixtures/instruments/report/mst: a Metal System
Trace with Metal GPU Counters and os_signpost of a small CPU-bound program, recorded 2026-12-16 with xctrace 27.2;
report/cpu: a CPU Profiler capture) and synthetic GPU rows under the real schemas (report/synthetic). No Xcode or
GPU. Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("instruments_report", os.path.join(HERE, "instruments-report.py"))
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)

FX = os.path.join(HERE, "fixtures", "instruments", "report")
STEM = "rank1-host-b-metal-system-trace"
# The fixture capture's clock: the start marker's mach_ns minus its trace time (1619725833 ns).
OFFSET = 492113909084541 - 1619725833


def fx(*parts):
    with open(os.path.join(FX, *parts)) as f:
        return f.read()


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="instruments-report-")
        self.run_dir = os.path.join(self.tmp, "run")
        self.inst = os.path.join(self.run_dir, "instruments")
        self.out = os.path.join(self.tmp, "out")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def capture(self, stem=STEM, synthetic=True, skip=(), replace=None, clock=True, rank=1):
        """The fixture capture as `tools/instruments.py export-schemas` lays it out in a run dir."""
        for name in sorted(os.listdir(os.path.join(FX, "mst"))):
            schema = name[:-4] if name.endswith(".xml") else None
            if schema is None or schema in skip:
                continue
            src = os.path.join("synthetic", name) if synthetic and os.path.exists(os.path.join(FX, "synthetic", name)) \
                else os.path.join("mst", name)
            text = fx(src)
            for edit in (replace or {}).get(schema, []):
                if callable(edit):
                    new_text = edit(text)
                    self.assertNotEqual(new_text, text)
                    text = new_text
                    continue
                old, new = edit
                self.assertIn(old, text)
                text = text.replace(old, new)
            dst = "%s.toc.xml" % stem if schema == "toc" else "%s.%s.xml" % (stem, schema)
            write(os.path.join(self.inst, dst), text)
        if clock:
            write(os.path.join(self.run_dir, "rank%d" % rank, "signpost-clock.jsonl"), fx("mst", "signpost-clock.jsonl"))

    def report(self, *args):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = rep.main(["--out", self.out, *args])
        self.stderr = err.getvalue()
        return status

    def rank(self, r):
        with open(os.path.join(self.out, "rank%d.json" % r)) as f:
            doc = json.load(f)
        with open(os.path.join(self.out, "rank%d.md" % r)) as f:
            return doc, f.read()

    def trace(self):
        with open(os.path.join(self.out, "instruments.json")) as f:
            return json.load(f, parse_constant=self.fail)  # NaN or Infinity is not JSON

    def reasons(self, doc):
        return {n["item"]: n["reason"] for c in doc["captures"] for n in c["not_available"]}

    def counter(self, t, cat="gpu-counter-value"):
        return next(e for e in t["traceEvents"] if e["ph"] == "C" and e["cat"] == cat)


class Parsing(unittest.TestCase):
    XML = """<?xml version="1.0"?>
<trace-query-result>
<node xpath="a"><schema name="s"><col><mnemonic>time</mnemonic><engineering-type>sample-time</engineering-type></col>
<col><mnemonic>thread</mnemonic><engineering-type>thread</engineering-type></col>
<col><mnemonic>process</mnemonic><engineering-type>process</engineering-type></col>
<col><mnemonic>core</mnemonic><engineering-type>core</engineering-type></col></schema></node>
<node xpath="b"/>
<node xpath="c"><row><sample-time id="1" fmt="00:00.001.000">1000000</sample-time><thread id="2" fmt="T (0x1) (p, pid: 7)">
<tid id="3" fmt="0x1">1</tid><process id="4" fmt="p (7)"><pid id="5" fmt="7">7</pid></process></thread><process ref="4"/>
<sentinel/></row>
</node>
<node xpath="d"><row><sample-time ref="1"/><thread ref="2"/><process ref="4"/><core id="6" fmt="CPU 1">1</core></row></node>
</trace-query-result>
"""

    def parse(self, text):
        path = os.path.join(tempfile.mkdtemp(prefix="instruments-report-"), "x.xml")
        write(path, text)
        try:
            return list(rep.iter_export(path))
        finally:
            shutil.rmtree(os.path.dirname(path))

    def test_interning_across_nodes_and_nested(self):
        items = self.parse(self.XML)
        tables = [i[1] for i in items if i[0] == "table"]
        rows = [i[2] for i in items if i[0] == "row"]
        self.assertEqual([t.xpath for t in tables], ["a", "b", "c", "d"])
        # nodes c and d repeat no schema: they take the file's schema
        self.assertEqual([t.schema for t in tables], ["s", None, "s", "s"])
        self.assertEqual(len(rows), 2)
        first, second = rows
        self.assertIs(first["process"], first["thread"].child("process"))  # a ref to an id nested in another value
        self.assertIs(second["thread"], first["thread"])
        self.assertIs(second["time"], first["time"])
        self.assertIsNone(first["core"])  # sentinel
        self.assertEqual(rep.thread_info(second["thread"]), (1, "T (0x1)", 7))
        self.assertEqual(second["core"].text, "1")

    def test_dangling_ref_and_bad_row(self):
        with self.assertRaisesRegex(rep.ExportError, "names no earlier id"):
            self.parse(self.XML.replace('<process ref="4"/>\n<sentinel/>', '<process ref="99"/>\n<sentinel/>'))
        with self.assertRaisesRegex(rep.ExportError, "3 values for 4 columns"):
            self.parse(self.XML.replace("\n<sentinel/></row>", "</row>"))
        with self.assertRaises(rep.ExportError):
            self.parse(self.XML[:-40])

    def test_units(self):
        self.assertTrue(rep.check_fmt("sample-time", 1600282875, "00:01.600.282"))
        self.assertTrue(rep.check_fmt("event-time", 3723000001000, "1:02:03.000.001"))
        self.assertFalse(rep.check_fmt("sample-time", 1600282875, "00:01.700.282"))
        self.assertTrue(rep.check_fmt("weight", 1000000, "1.00 ms"))
        self.assertTrue(rep.check_fmt("duration", 12500, "12.50 µs"))
        self.assertFalse(rep.check_fmt("duration", 12500, "12.50 ms"))
        self.assertTrue(rep.check_fmt("cycle-weight", 943978, "943.98 k"))
        self.assertFalse(rep.check_fmt("cycle-weight", 943978, "943.98 M"))
        self.assertIsNone(rep.check_fmt("weight", 5, "5 bananas"))
        self.assertIsNone(rep.check_fmt("weight", None, "1.00 ms"))

    def test_message_fields(self):
        rows = [i[2] for i in rep.iter_export(os.path.join(FX, "mst", "os-signpost.xml")) if i[0] == "row"]
        marker = next(r for r in rows if r["name"].text == "leo_clock_sync")
        self.assertEqual(rep.message_fields(marker["message"]),
                         {"rank": 1, "pid": 26675, "mach_ns": 492113909084541, "wall_ns": 1797397110516214000,
                          "stop": 0})
        agx = rows[0]
        self.assertEqual(rep.message_fields(agx["message"])["Name"], "fa17fipba3")


class Report(Base):
    def test_summary_cpu_counters_gpu_signposts(self):
        self.capture()
        self.assertEqual(self.report("--run-dir", self.run_dir, "--ranks", "1"), 0)
        doc, text = self.rank(1)
        cap = doc["captures"][0]
        cpu = cap["cpu"]["time-profile"]
        self.assertEqual((cpu["samples"], cpu["weight"], cpu["weight_unit"]), (8, 8000000, "ns"))
        self.assertEqual(cpu["top_self"][0], {"frame": "leaf", "samples": 5, "weight": 5000000})
        self.assertEqual(cpu["top_inclusive"][0]["frame"], "start")
        self.assertEqual(cpu["top_inclusive"][0]["samples"], 8)
        self.assertEqual(cap["time_sample"]["samples"], 4)
        rt = cap["gpu_counters"][0]
        self.assertEqual((rt["name"], rt["unit"], rt["count"], rt["max"]), ("RT Unit Active", "Percentage", 4, 0.0))
        self.assertNotIn("sum", rt)  # no sum of percentages
        ci = {c["name"]: c for c in cap["gpu_counter_intervals"]}
        self.assertEqual((ci["ALU Utilization"]["unit"], ci["ALU Utilization"]["mean"]), ("%", 50.0))
        self.assertEqual(ci["Buffer Read Bytes"], {"name": "Buffer Read Bytes", "unit": None, "count": 1,
                                                    "scope": "device-wide (not per process)"})
        self.assertEqual((cap["rank_pid"], cap["pid_source"]), (26675, "clock markers"))
        # the AGX signpost of another process is left out, not counted as the rank's
        self.assertEqual(cap["left_out"]["other_processes"], {"os-signpost": 1})
        gi = {g["name"]: g for g in cap["gpu_intervals"]}
        self.assertEqual((gi["Compute"]["count"], gi["Compute"]["sum"]), (2, 550000))
        self.assertEqual(cap["encoders"][0]["count"], 2)
        sp = {s["name"]: s for s in cap["signposts"]}
        self.assertEqual(sp["serve_schedule"]["intervals"], 4)
        self.assertEqual(sp["leo_clock_sync"]["events"], 2)
        self.assertEqual(cap["signposts_other_subsystems"], {})
        self.assertEqual(cap["toc"]["counter_sets"]["Metal GPU Counters"], "Performance Limiters")
        reasons = self.reasons(doc)
        self.assertIn("only shown in Instruments", reasons["metal-gpu-counter-profile"])
        self.assertIn("count only", reasons["GPU counter interval 'Buffer Read Bytes'"])
        self.assertIn("not in the TOC", reasons["cpu-profile"])
        self.assertIn("## Not available / not reported", text)
        self.assertIn("| leaf | 5 | 62.5 |", text)

    def test_folded_stacks(self):
        self.capture()
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        with open(os.path.join(self.out, STEM + ".time-profile.folded")) as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0], "Main Thread (0x27d442f);start;main;work;leaf 5")  # root first, count last
        self.assertEqual(len(lines), 4)
        self.assertEqual(sum(int(l.rsplit(" ", 1)[1]) for l in lines), 8)
        self.assertTrue(all(";" in l.rsplit(" ", 1)[0] for l in lines))
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--folded-max-lines", "1", "--folded-weight", "weight")
        with open(os.path.join(self.out, STEM + ".time-profile.folded")) as f:
            self.assertEqual(f.read(), "Main Thread (0x27d442f);start;main;work;leaf 5000000\n")
        doc, _ = self.rank(1)
        self.assertIn("1 of 4 distinct stacks", self.reasons(doc)["time-profile folded stacks"])
        os.remove(os.path.join(self.out, STEM + ".time-profile.folded"))
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--thread", "no such thread")
        self.assertFalse(os.path.exists(os.path.join(self.out, STEM + ".time-profile.folded")))

    def test_cpu_profile_cycles(self):
        stem = os.path.join(self.tmp, "cp", "rank0-host-a-cpu-profiler")
        write(stem + ".cpu-profile.xml", fx("cpu", "cpu-profile.xml"))
        self.assertEqual(self.report("--capture", "0=" + stem, "--ranks", "0"), 0)
        doc, text = self.rank(0)
        cpu = doc["captures"][0]["cpu"]["cpu-profile"]
        self.assertEqual((cpu["samples"], cpu["weight_unit"]), (5, "cycles"))
        self.assertIn("cycle-weighted", text)
        self.assertIn("no <stem>.toc.xml", self.reasons(doc)["TOC"])
        self.assertIn("no usable os-signpost export", self.reasons(doc)["clock alignment"])
        with open(os.path.join(self.out, "rank0-host-a-cpu-profiler.cpu-profile.folded")) as f:
            self.assertTrue(f.read().strip())

    def test_missing_empty_and_unknown_tables(self):
        cols_no_stack = '<col><mnemonic>stack</mnemonic><name>Backtrace</name><engineering-type>tagged-backtrace</engineering-type></col>'
        self.capture(synthetic=False, skip=("time-sample",),
                     replace={"time-profile": [(cols_no_stack, ""), ]})
        # rows of the edited time-profile still have 7 values: an unsupported column set must not be read
        write(os.path.join(self.inst, STEM + ".hangs.xml"),
              '<?xml version="1.0"?><trace-query-result><node xpath="//trace-toc[1]/run[1]/data[1]/table[3]">'
              '<schema name="hangs"><col><mnemonic>start'
              '</mnemonic><engineering-type>start-time</engineering-type></col></schema></node></trace-query-result>')
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, text = self.rank(1)
        r = self.reasons(doc)
        self.assertIn("in the TOC but not exported", r["time-sample"])
        self.assertIn("export-schemas <trace> --run 1 --schema time-sample", r["time-sample"])
        self.assertIn("cannot read the export", r["time-profile"])  # 7 values for 6 columns
        self.assertIn("exported, but the table is empty", r["metal-gpu-intervals"])
        self.assertIn("exported, but the table is empty", r["metal-application-encoders-list"])
        self.assertIn("no reader for this schema (columns ['start']", r["hangs"])
        self.assertIn("schema is not in the TOC", text)
        self.assertEqual(doc["captures"][0]["cpu"], {})

    def test_unsupported_columns_listed(self):
        self.capture(replace={"time-profile": [("<mnemonic>stack</mnemonic>", "<mnemonic>backtrace</mnemonic>")]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        reason = self.reasons(doc)["time-profile"]
        self.assertIn("column set not supported", reason)
        self.assertIn("'backtrace'", reason)
        self.assertEqual(doc["captures"][0]["tables"]["time-profile"]["status"], "unsupported")
        self.assertNotIn("time-profile", doc["captures"][0]["cpu"])
        self.assertFalse(any(e.get("cat") == "time-profile" for e in self.trace()["traceEvents"]))

    def test_units_refused(self):
        self.capture(replace={"time-profile": [('fmt="1.00 ms">1000000', 'fmt="1.00 s">1000000')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        self.assertEqual(doc["captures"][0]["tables"]["time-profile"]["status"], "units-refused")
        self.assertIn("disagree with their display text", self.reasons(doc)["time-profile.weight"])
        self.assertNotIn("time-profile", doc["captures"][0]["cpu"])
        self.assertFalse(os.path.exists(os.path.join(self.out, STEM + ".time-profile.folded")))

    def test_counter_without_descriptor(self):
        self.capture(replace={"gpu-counter-info": [('fmt="RT Unit Active">RT Unit Active', 'fmt="X">X'),
                                                   ('<string id="8" fmt="Percentage">Percentage</string>',
                                                    '<string id="8" fmt="">' + '</string>')],
                              "gpu-counter-value": [('<uint32 id="2" fmt="0">0</uint32>',
                                                     '<uint32 id="2" fmt="0">9</uint32>')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        r = self.reasons(doc)
        self.assertIn("without a gpu-counter-info descriptor", r["GPU counter 9 of accelerator 4294968966"])
        self.assertIn("gpu-counter-value has no value", r["GPU counter 'X'"])
        self.assertEqual(doc["captures"][0]["gpu_counters"][0], {
            "accelerator_id": 4294968966, "counter_id": 9, "name": None, "unit": None, "max_value": None,
            "description": None, "count": 4, "scope": "device-wide (not per process)"})
        # count only: never plotted
        self.assertFalse([e for e in self.trace()["traceEvents"] if e.get("cat") == "gpu-counter-value"])

    def test_counter_of_another_accelerator(self):
        self.capture(replace={"gpu-counter-value": [('<uint64 id="4" fmt="4,294,968,966">4294968966</uint64>',
                                                     '<uint64 id="4" fmt="7">7</uint64>')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        g = doc["captures"][0]["gpu_counters"][0]
        self.assertEqual((g["accelerator_id"], g["counter_id"], g["name"], g["unit"], g["count"]), (7, 0, None, None, 4))
        self.assertIn("no name or unit", self.reasons(doc)["GPU counter 0 of accelerator 7"])
        self.assertIn("gpu-counter-value has no value", self.reasons(doc)["GPU counter 'RT Unit Active'"])
        self.assertFalse([e for e in self.trace()["traceEvents"] if e.get("cat") == "gpu-counter-value"])

    def test_non_finite_values(self):
        self.capture(replace={"gpu-counter-value": [('fmt="0.0000">0.000000000<', 'fmt="nan">nan<')],
                              "metal-gpu-counter-intervals": [('fmt="60.0000">60.000000000<', 'fmt="inf">inf<')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, text = self.rank(1)
        cap = doc["captures"][0]
        self.assertEqual(cap["left_out"]["non_finite"], {"gpu-counter-value": 4, "metal-gpu-counter-intervals": 1})
        self.assertIn("4 NaN or infinite values left out", self.reasons(doc)["gpu-counter-value values"])
        ci = {c["name"]: c for c in cap["gpu_counter_intervals"]}
        self.assertEqual((ci["ALU Utilization"]["count"], ci["ALU Utilization"]["max"]), (1, 40.0))
        with open(os.path.join(self.out, "rank1.json")) as f:
            json.load(f, parse_constant=self.fail)
        self.trace()

    def test_counter_intervals_by_unit(self):
        # the third row named like the percentage counter, but not a percentage: its own series, count only
        self.capture(replace={"metal-gpu-counter-intervals": [('fmt="Buffer Read Bytes">Buffer Read Bytes',
                                                               'fmt="ALU Utilization">ALU Utilization')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        rows = [(c["name"], c["unit"], c["count"], c.get("mean")) for c in doc["captures"][0]["gpu_counter_intervals"]]
        self.assertEqual(rows, [("ALU Utilization", None, 1, None), ("ALU Utilization", "%", 2, 50.0)])
        plotted = [e for e in self.trace()["traceEvents"] if e.get("cat") == "metal-gpu-counter-intervals"]
        self.assertEqual([(e["name"], e["args"]["value"]) for e in plotted],
                         [("ALU Utilization (%)", 40.0), ("ALU Utilization (%)", 60.0)])

    def test_unreadable_counter_ids(self):
        self.capture(replace={"gpu-counter-info": [('<uint32 id="2" fmt="0">0</uint32>', '<uint32 id="2" fmt="x">bad-id</uint32>')],
                              "gpu-counter-value": [('<uint32 id="2" fmt="0">0</uint32>',
                                                     '<uint32 id="2" fmt="x">bad-id</uint32>')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        cap = doc["captures"][0]
        self.assertEqual(cap["gpu_counters"], [])
        self.assertEqual(cap["left_out"]["unidentified_counters"], {"gpu-counter-info": 1, "gpu-counter-value": 4})
        self.assertIn("not joined, count only", self.reasons(doc)["gpu-counter-value unidentified"])
        self.assertFalse([e for e in self.trace()["traceEvents"] if e.get("cat") == "gpu-counter-value"])

    def test_same_named_counters_stay_apart(self):
        info = fx("mst", "gpu-counter-info.xml")
        i = info.index("<row>")
        j = info.index("</row>") + len("</row>")
        second = ('<row><event-time ref="1"/><uint32 id="90" fmt="1">1</uint32><gpu-counter-name ref="3"/>'
                  '<uint64 ref="4"/><uint64 ref="5"/><string ref="6"/><uint32 ref="7"/><string ref="8"/>'
                  '<uint32 ref="7"/><boolean ref="9"/><uint32 ref="2"/></row>')
        values = fx("mst", "gpu-counter-value.xml")
        k = values.rindex("</row>") + len("</row>")
        extra = ('<row><event-time id="91" fmt="00:00.125.400">125400000</event-time><uint32 id="92" fmt="1">1</uint32>'
                 '<fixed-decimal id="93" fmt="5.0000">5.000000000</fixed-decimal><uint64 ref="4"/><uint32 ref="2"/>'
                 '<uint32 ref="2"/></row>')
        self.capture(replace={"gpu-counter-info": [lambda t: t[:j] + second + t[j:]],
                              "gpu-counter-value": [lambda t: t[:k] + extra + t[k:]]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        rows = [(g["counter_id"], g["name"], g["count"], g["max"]) for g in doc["captures"][0]["gpu_counters"]]
        self.assertEqual(rows, [(0, "RT Unit Active", 4, 0.0), (1, "RT Unit Active", 1, 5.0)])
        names = {e["name"] for e in self.trace()["traceEvents"] if e.get("cat") == "gpu-counter-value"}
        self.assertEqual(names, {"RT Unit Active [id 0] (Percentage)", "RT Unit Active [id 1] (Percentage)"})
        self.assertTrue(i < j)

    def test_wrong_engineering_type(self):
        # a cycle weight in a time-profile table (with a display text that matches cycles) is not read as ns
        self.capture(replace={"time-profile": [("<engineering-type>weight</engineering-type>",
                                                "<engineering-type>cycle-weight</engineering-type>"),
                                               ('fmt="1.00 ms">1000000', 'fmt="1.00 M">1000000')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        cap = doc["captures"][0]
        self.assertEqual(cap["tables"]["time-profile"]["status"], "unsupported")
        self.assertIn("column weight is 'cycle-weight', this reader needs 'weight'", self.reasons(doc)["time-profile"])
        self.assertNotIn("time-profile", cap["cpu"])
        # and an unknown type on a used time column
        self.capture(replace={"metal-gpu-intervals": [("<mnemonic>duration</mnemonic><name>Duration</name>"
                                                       "<engineering-type>duration</engineering-type>",
                                                       "<mnemonic>duration</mnemonic><name>Duration</name>"
                                                       "<engineering-type>mystery-time</engineering-type>")]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        self.assertIn("'mystery-time'", self.reasons(doc)["metal-gpu-intervals"])
        self.assertEqual(doc["captures"][0]["gpu_intervals"], [])

    def test_missing_durations_and_weights(self):
        def last_row_weight(text):
            i = text.rfind("<row>")
            return text[:i] + text[i:].replace('<weight ref="9" />', "<sentinel />", 1)
        self.capture(replace={"metal-gpu-intervals": [('<duration id="21" fmt="1.00 ms">1000000</duration>',
                                                       "<sentinel/>")],
                              "time-profile": [last_row_weight]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        cap = doc["captures"][0]
        self.assertEqual([g["name"] for g in cap["gpu_intervals"]], ["Compute"])  # no 0 ns Blit interval
        self.assertEqual(cap["left_out"]["missing_values"], {"metal-gpu-intervals": 1})
        self.assertIn("1 row without a time, duration or value", self.reasons(doc)["metal-gpu-intervals rows"])
        gpu = [e for e in self.trace()["traceEvents"] if e.get("cat") == "metal-gpu-intervals"]
        self.assertEqual(sorted(e["dur"] for e in gpu), [250.0, 300.0])
        cpu = cap["cpu"]["time-profile"]
        self.assertEqual((cpu["samples"], cpu["no_weight"], cpu["weight"]), (8, 1, 7000000))
        self.assertIn("1 samples without a weight", self.reasons(doc)["time-profile weight"])

    def test_inline_values_are_checked_each(self):
        # values written inline (no id) are freed after their row, and Python reuses their address: each must still
        # be checked on its own content, many times over to make an address reuse certain to have occurred
        schema = fx("synthetic", "metal-gpu-intervals.xml")
        head = schema[: schema.index("<row>")]
        row = ('<row><start-time fmt="00:01.70{d}.000">170{d}000000</start-time>{dur}<gpu-channel-name ref="3"/>'
               '<sentinel/><sentinel/><sentinel/><sentinel/><sentinel/><sentinel/><sentinel/><process ref="8"/>'
               '<sentinel/><sentinel/><sentinel/><sentinel/><sentinel/><sentinel/><sentinel/></row>')
        good = '<duration fmt="300.00 µs">300000</duration>'
        bad = '<duration fmt="-1.00 ms">-1000000</duration>'
        first = schema[schema.index("<row>"): schema.index("</row>") + 6]
        rows = [row.format(d=i % 10, dur=good if i % 2 else bad) for i in range(200)]
        text = head + first + "".join(rows) + "</node></trace-query-result>\n"
        self.capture(replace={"metal-gpu-intervals": [lambda t: text]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        cap = doc["captures"][0]
        self.assertEqual(cap["left_out"]["unchecked_times"], {"metal-gpu-intervals": 100})
        self.assertEqual(cap["gpu_intervals"][0]["count"], 101)
        self.assertGreaterEqual(cap["gpu_intervals"][0]["min"], 0)
        durs = [e["dur"] for e in self.trace()["traceEvents"] if e.get("cat") == "metal-gpu-intervals"]
        self.assertEqual(len(durs), 101)
        self.assertTrue(all(d >= 0 for d in durs))

    def test_inline_backtraces_stay_apart(self):
        profile = fx("mst", "time-profile.xml")
        head = profile[: profile.index("<row>")]
        first = profile[profile.index("<row>"): profile.index("</row>") + 6]
        row = ('<row><sample-time fmt="00:01.{ms:03d}.000">1{ms:03d}000000</sample-time><thread ref="2" />'
               '<process ref="4" /><sentinel /><sentinel /><weight ref="9" />'
               '<tagged-backtrace><frame name="f{n}" addr="0x1" /></tagged-backtrace></row>')
        rows = [row.format(ms=i, n=i % 2) for i in range(200)]
        text = head + first + "".join(rows) + "</node></trace-query-result>\n"
        self.capture(replace={"time-profile": [lambda t: text]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        top = {f["frame"]: f["samples"] for f in doc["captures"][0]["cpu"]["time-profile"]["top_self"]}
        self.assertEqual((top["f0"], top["f1"]), (100, 100))

    def test_unverifiable_and_negative_values(self):
        for bad in ('<duration id="15" fmt="-300.00 µs">-300000</duration>',
                    '<duration id="15" fmt="300.00 parsecs">300000</duration>'):
            self.capture(replace={"metal-gpu-intervals": [('<duration id="15" fmt="300.00 µs">300000</duration>', bad)]})
            self.report("--run-dir", self.run_dir, "--ranks", "1")
            doc, _ = self.rank(1)
            cap = doc["captures"][0]
            gi = {g["name"]: g for g in cap["gpu_intervals"]}
            self.assertEqual((gi["Compute"]["count"], gi["Compute"]["min"]), (1, 250000))
            self.assertEqual(cap["left_out"]["unchecked_times"], {"metal-gpu-intervals": 1})
            self.assertIn("could not be checked", self.reasons(doc)["metal-gpu-intervals unchecked rows"])
            gpu = [e for e in self.trace()["traceEvents"] if e.get("cat") == "metal-gpu-intervals"]
            self.assertEqual(sorted(e["dur"] for e in gpu), [250.0, 1000.0])

    def test_other_process_rows(self):
        self.capture(replace={"metal-application-encoders-list": [("26675", "4242")]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, text = self.rank(1)
        cap = doc["captures"][0]
        self.assertEqual(cap["encoders"], [])
        self.assertEqual(cap["left_out"]["other_processes"], {"metal-application-encoders-list": 2, "os-signpost": 1})
        self.assertEqual(len(cap["gpu_intervals"]), 2)
        self.assertIn("2 rows of processes other than pid 26675 (clock markers)",
                      self.reasons(doc)["metal-application-encoders-list other processes"])
        self.assertIn("Rank process: pid 26675 (clock markers)", text)
        # --pid overrides; then the GPU and CPU rows of 26675 are another process's
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--pid", "1=4242")
        doc, _ = self.rank(1)
        cap = doc["captures"][0]
        self.assertEqual(len(cap["encoders"]), 1)
        self.assertEqual((cap["cpu"], cap["gpu_intervals"]), ({}, []))
        self.assertEqual(cap["alignment"]["status"], "unaligned")

    def test_no_rank_pid(self):
        stem = os.path.join(self.tmp, "cp", "rank0-host-a-cpu-profiler")
        write(stem + ".cpu-profile.xml", fx("cpu", "cpu-profile.xml"))
        self.report("--capture", "0=" + stem, "--ranks", "0")
        doc, text = self.rank(0)
        self.assertIn("rows of every process are included", self.reasons(doc)["rank process"])
        self.assertIn("unknown, rows of every process included", text)

    def test_truncated_signposts(self):
        self.capture(replace={"os-signpost": [('<narrative-text id="3013" fmt=" truncated="> truncated=</narrative-text>'
                                               '<uint64 ref="479" />',
                                               '<narrative-text id="3013" fmt=" truncated="> truncated=</narrative-text>'
                                               '<uint64 ref="1117" />')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        sp = {s["name"]: s for s in doc["captures"][0]["signposts"]}["serve_schedule"]
        self.assertEqual((sp["intervals"], sp["truncated"], sp["duration_ns"]["count"]), (3, 1, 3))
        slices = [e for e in self.trace()["traceEvents"] if e.get("cat") == "os-signpost" and e["ph"] == "X"]
        self.assertEqual(len(slices), 3)
        self.assertNotIn(0, [e["args"].get("id") for e in slices])

    def test_other_run(self):
        self.capture(replace={"metal-gpu-intervals": [("/run[1]/", "/run[2]/")]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        cap = doc["captures"][0]
        self.assertEqual(cap["tables"]["metal-gpu-intervals"]["status"], "other-run")
        self.assertIn("is not of run 1", self.reasons(doc)["metal-gpu-intervals"])
        self.assertEqual(cap["gpu_intervals"], [])
        self.assertFalse([e for e in self.trace()["traceEvents"] if e.get("cat") == "metal-gpu-intervals"])
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--run", "2")
        doc, _ = self.rank(1)
        self.assertIn("not in the TOC (runs [1])", self.reasons(doc)["run 2"])
        self.assertEqual(doc["captures"][0]["tables"], {})
        self.assertEqual(doc["captures"][0]["alignment"]["status"], "unaligned")


class Alignment(Base):
    def test_consistent(self):
        self.capture()
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, text = self.rank(1)
        a = doc["captures"][0]["alignment"]
        self.assertEqual(a["status"], "aligned")
        self.assertEqual((a["offset_ns"], a["drift_ns"], a["anchor"], a["pid"]), (OFFSET, 6084, "start", 26675))
        self.assertEqual(a["time_info_diff_ns"], -6292)  # the marker is logged just after its clock read
        self.assertEqual(a["clock_file"], "signpost-clock.jsonl")
        self.assertIn("drift 6084 ns", text)
        # without a timeline the origin is the trace start in mach ns: ts stays trace time
        t = self.trace()
        counter = self.counter(t)
        self.assertEqual(counter["ts"], 125230.625)
        self.assertEqual(t["otherData"]["captures"][0]["origin_mach_ns"], OFFSET)

    def test_drift_beyond_tolerance(self):
        self.capture()
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--tolerance-us", "5")
        doc, text = self.rank(1)
        a = doc["captures"][0]["alignment"]
        self.assertEqual(a["status"], "unaligned")
        self.assertIn("differ by 6084 ns, beyond the tolerance 5000 ns", a["reason"])
        self.assertIn("**Unaligned**", text)
        self.assertIn("clock alignment", self.reasons(doc))
        self.unaligned_trace()

    def test_time_info_disagrees(self):
        self.capture(replace={"time-info": [(">11810694944760<", ">11810694000000<")]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        self.assertIn("time-info's run epoch differ", doc["captures"][0]["alignment"]["reason"])

    def test_time_info_malformed(self):
        self.capture(replace={"time-info": [(">11810694944760<", ">x<")]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        self.assertIn("time-info was exported but is not usable", doc["captures"][0]["alignment"]["reason"])
        self.unaligned_trace()

    def test_marker_order_and_kind(self):
        # the shutdown marker's mach_ns before the start's
        self.capture(replace={"os-signpost": [('fmt="492,116,410,967,708">492116410967708',
                                               'fmt="492,113,000,000,000">492113000000000')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--clock", "1=" + os.path.join(self.tmp, "none"))
        doc, _ = self.rank(1)
        self.assertIn("not after the start marker", doc["captures"][0]["alignment"]["reason"])
        def stop_as_begin(text):
            i = text.rfind("<row>")
            return text[:i] + text[i:].replace('<event-type ref="7" />',
                                               '<event-type id="9100" fmt="Begin">Begin</event-type>', 1)
        self.capture(replace={"os-signpost": [stop_as_begin]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        self.assertIn("is a 'Begin' in category 'clock'", doc["captures"][0]["alignment"]["reason"])

    def test_missing_markers(self):
        self.capture(clock=False)
        # the markers are rank 1's: read as rank 0, the capture has none of its own
        os.rename(os.path.join(self.inst, STEM + ".toc.xml"), os.path.join(self.inst, "rank0-x.toc.xml"))
        stem = os.path.join(self.inst, STEM)
        self.report("--capture", "0=" + stem, "--ranks", "0")
        doc, _ = self.rank(0)
        self.assertIn("no leo_clock_sync marker of rank 0", doc["captures"][0]["alignment"]["reason"])
        self.assertIn("not found for rank 0", self.reasons(doc)["signpost-clock.jsonl"])
        self.unaligned_trace()

    def test_single_marker(self):
        # the shutdown marker made rank 2's: only the start marker is rank 1's
        self.capture(replace={"os-signpost": [('<narrative-text ref="2984" /><uint64 ref="1117" />',
                                               '<narrative-text ref="2984" /><uint64 id="9001">2</uint64>')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, text = self.rank(1)
        a = doc["captures"][0]["alignment"]
        self.assertEqual((a["status"], a["offset_ns"], a["drift_ns"]), ("aligned", OFFSET, None))
        self.assertIn("not checked against a second marker", self.reasons(doc)["alignment drift"])
        self.assertIn("not checked (one marker)", text)

    def test_clock_file_disagrees(self):
        self.capture(clock=False)
        clock = os.path.join(self.tmp, "clock.jsonl")
        write(clock, fx("mst", "signpost-clock.jsonl").splitlines()[0] + "\n")
        # the capture's shutdown marker is not in this clock file
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--clock", "1=" + clock)
        doc, _ = self.rank(1)
        self.assertIn("is not in clock.jsonl", doc["captures"][0]["alignment"]["reason"])
        write(clock, "{not json\n")
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--clock", "1=" + clock)
        doc, _ = self.rank(1)
        self.assertIn("cannot read clock.jsonl", doc["captures"][0]["alignment"]["reason"])

    def test_malformed_marker(self):
        self.capture(replace={"os-signpost": [('<uint64 id="479" fmt="0">0</uint64></os-log-metadata>',
                                               '<string id="479" fmt="x">x</string></os-log-metadata>')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        self.assertIn("malformed leo_clock_sync marker", doc["captures"][0]["alignment"]["reason"])
        self.unaligned_trace()

    def test_invalid_markers_attribute_nothing(self):
        # both clock markers made Begin events: not markers, so they name no rank process
        def markers_as_begin(text):
            first = text.index('<event-type ref="7" />')
            text = text[:first] + '<event-type id="9100" fmt="Begin">Begin</event-type>' + text[first + 22:]
            return text.replace('<event-type ref="7" />', '<event-type ref="9100" />')
        self.capture(clock=False, replace={"os-signpost": [markers_as_begin]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, text = self.rank(1)
        cap = doc["captures"][0]
        self.assertEqual(cap["alignment"]["status"], "unaligned")
        self.assertEqual((cap["rank_pid"], cap["pid_source"]), (None, None))
        self.assertIn("unknown, rows of every process included", text)
        self.assertEqual(cap["left_out"]["other_processes"], {})
        # a signpost table this tool refuses (its time column of another type) names no process either
        self.capture(clock=False, replace={"os-signpost": [("<mnemonic>time</mnemonic><name>Timestamp</name>"
                                                            "<engineering-type>event-time</engineering-type>",
                                                            "<mnemonic>time</mnemonic><name>Timestamp</name>"
                                                            "<engineering-type>sample-time</engineering-type>")]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        cap = doc["captures"][0]
        self.assertEqual(cap["tables"]["os-signpost"]["status"], "unsupported")
        self.assertIsNone(cap["rank_pid"])

    def test_marker_of_other_process(self):
        self.capture(replace={"os-signpost": [('<pid id="2978" fmt="26675">26675</pid>',
                                               '<pid id="2978" fmt="11111">11111</pid>')]})
        self.report("--run-dir", self.run_dir, "--ranks", "1")
        doc, _ = self.rank(1)
        self.assertIn("marker pid 26675 emitted by process 11111", doc["captures"][0]["alignment"]["reason"])

    def test_pid_filter(self):
        self.capture()
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--pid", "1=12345")
        doc, _ = self.rank(1)
        self.assertIn("no leo_clock_sync marker of rank 1", doc["captures"][0]["alignment"]["reason"])

    def unaligned_trace(self):
        t = self.trace()
        names = [e["args"]["name"] for e in t["traceEvents"] if e["ph"] == "M" and e["name"] == "process_name"]
        self.assertTrue(names and all("UNALIGNED, trace time" in n for n in names))
        self.assertFalse(t["otherData"]["captures"][0]["aligned"])
        self.assertTrue(t["otherData"]["captures"][0]["reason"])
        counter = self.counter(t)
        self.assertEqual(counter["ts"], 125230.625)  # trace time, µs


class Timeline(Base):
    def timeline(self, rank, rows):
        path = os.path.join(self.run_dir, "rank%d" % rank, "native-timeline.jsonl")
        write(path, "".join(json.dumps(dict({"id": 1, "bytes": 0, "aux": 0}, **r)) + "\n" for r in rows))

    def test_origin_and_rows_from_timeline(self):
        self.capture()
        origin = OFFSET + 1000000000  # 1 s into the trace
        self.timeline(1, [{"name": "timeline_start", "start_ns": origin - 5, "end_ns": origin - 5},
                          {"name": "gpu_command_buffer", "start_ns": origin, "end_ns": origin + 2000},
                          {"name": "gpu_command_buffer", "start_ns": 0, "end_ns": 0, "id": 2},
                          {"name": "serve_schedule", "start_ns": origin + 10, "end_ns": origin + 20},
                          {"name": "timeline_end", "start_ns": origin + 30, "end_ns": origin + 30}])
        self.assertEqual(self.report("--run-dir", self.run_dir, "--ranks", "1", "--timeline-rows",
                                     "gpu_command_buffer"), 0)
        doc, text = self.rank(1)
        self.assertEqual(doc["origin_mach_ns"], origin)  # timeline_* and zero GPU spans are not exported
        self.assertIn("the rank's timeline.json origin", text)
        t = self.trace()
        counter = self.counter(t)
        self.assertAlmostEqual(counter["ts"], (125230625 + OFFSET - origin) / 1000)
        rows = [e for e in t["traceEvents"] if e.get("cat") == "native-timeline.jsonl"]
        self.assertEqual([(r["name"], r["ts"], r["dur"]) for r in rows], [("gpu_command_buffer", 0.0, 2.0)])
        # explicit origin
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--origin-ns", "1=%d" % OFFSET)
        counter = self.counter(self.trace())
        self.assertEqual(counter["ts"], 125230.625)
        doc, _ = self.rank(1)
        self.assertIn("--origin-ns", doc["origin"])

    def handshake(self, rank, shift):
        """Transport rows timeline-report aligns: rank 1's clock is rank 0's minus `shift`."""
        rows = []
        for seq, t in ((1, OFFSET + 1000000), (2, OFFSET + 2000000)):
            base = t if rank == 0 else t - shift
            rows += [{"name": "tpc_post", "id": seq, "start_ns": base + (0 if rank == 0 else 300),
                      "end_ns": base + (10 if rank == 0 else 310)},
                     {"name": "tpc_recv_cqe", "id": seq, "start_ns": base + (400 if rank == 0 else 700),
                      "end_ns": base + (400 if rank == 0 else 700)}]
        rows.append({"name": "gpu_command_buffer", "id": 9, "start_ns": OFFSET + 1500000 - (0 if rank == 0 else shift),
                     "end_ns": OFFSET + 1502000 - (0 if rank == 0 else shift)})
        self.timeline(rank, rows)

    def timeline_report(self, *extra):
        tl = os.path.join(self.tmp, "tl")
        subprocess.run([sys.executable, os.path.join(HERE, "timeline-report.py"), "--rank0",
                        os.path.join(self.run_dir, "rank0"), "--rank1", os.path.join(self.run_dir, "rank1"),
                        "--out", tl, *extra], check=True, capture_output=True)
        return os.path.join(tl, "timeline.json")

    def test_cross_rank_origin_round_trip(self):
        self.capture()
        self.handshake(0, 0)
        self.handshake(1, 5000000)  # rank 1's clock 5 ms behind
        tl = self.timeline_report()
        self.assertEqual(self.report("--run-dir", self.run_dir, "--merge", tl, "--timeline-rows", "gpu_command_buffer"), 0)
        d1, _ = self.rank(1)
        self.assertIn("rank 1 shifted by its midpoint", d1["cross_rank"])
        t = self.trace()
        self.assertIn("cross-rank", t["otherData"]["timeline_alignment"]["mode"])
        self.assertEqual(t["otherData"]["merged"]["events"], 10)
        # the same command buffer, from timeline.json (pid 0/1) and from this tool's rows, at the same ts
        theirs = {e["pid"]: e["ts"] for e in t["traceEvents"] if e.get("name") == "gpu_command_buffer" and e["pid"] in (0, 1)}
        mine = {e["pid"] // 1000 - 1: e["ts"] for e in t["traceEvents"]
                if e.get("name") == "gpu_command_buffer" and e["pid"] >= 1000}
        self.assertEqual(set(theirs), {0, 1})
        self.assertEqual(mine, theirs)
        self.assertAlmostEqual(theirs[0], theirs[1], delta=0.5)  # aligned: the 5 ms shift is undone (to the midpoint)
        self.assertIn("Metal's GPU clock", json.dumps(t["traceEvents"][:40]))

    def test_merge_refused_when_origin_differs(self):
        self.capture()
        self.handshake(0, 0)
        self.handshake(1, 5000000)
        tl = self.timeline_report("--view", "tpc_post")
        self.assertEqual(self.report("--run-dir", self.run_dir, "--merge", tl), 1)
        self.assertIn("not merging", self.stderr)
        merged = self.trace()["otherData"]["merged"]
        self.assertIn("another --view", merged["refused"])
        self.assertFalse([e for e in self.trace()["traceEvents"] if e.get("pid") in (0, 1)])
        # no timeline JSONL at all: a timeline.json cannot be put on any origin here
        tl2 = os.path.join(self.tmp, "t2.json")
        write(tl2, json.dumps({"traceEvents": [{"name": "a", "ph": "X", "pid": 1, "tid": 1, "ts": 0, "dur": 1}]}))
        shutil.rmtree(os.path.join(self.run_dir, "rank0"))
        os.remove(os.path.join(self.run_dir, "rank1", "native-timeline.jsonl"))
        self.assertEqual(self.report("--run-dir", self.run_dir, "--merge", tl2), 1)
        self.assertIn("no origin could be established", self.trace()["otherData"]["merged"]["refused"])

    def test_merge_refused_for_another_run(self):
        # same event count and first ts as this run's timeline, but another command buffer (later, longer, other id)
        self.capture()
        self.handshake(0, 0)
        self.handshake(1, 5000000)
        path = os.path.join(self.run_dir, "rank1", "native-timeline.jsonl")
        with open(path) as f:
            original = f.read()
        rows = [json.loads(l) for l in original.splitlines()]
        for r in rows:
            if r["name"] == "gpu_command_buffer":
                r.update(id=77, start_ns=r["start_ns"] + 10 ** 10, end_ns=r["end_ns"] + 10 ** 10 + 5000)
        write(path, "".join(json.dumps(r) + "\n" for r in rows))
        tl = self.timeline_report()
        write(path, original)
        self.assertEqual(self.report("--run-dir", self.run_dir, "--merge", tl), 1)
        refused = self.trace()["otherData"]["merged"]["refused"]
        self.assertIn("rank 1: timeline.json's events are not this rank's JSONL rows", refused)
        self.assertFalse([e for e in self.trace()["traceEvents"] if e.get("pid") in (0, 1)])


class Trace(Base):
    def test_valid_and_bounded(self):
        self.capture()
        self.assertEqual(self.report("--run-dir", self.run_dir, "--ranks", "1"), 0)
        t = self.trace()
        ev = t["traceEvents"]
        self.assertTrue(ev)
        for e in ev:
            self.assertIn(e["ph"], ("M", "i", "X", "C"))
            self.assertIsInstance(e["pid"], int)
            self.assertNotIn(e["pid"], (0, 1))  # timeline.json's pids
            if e["ph"] != "M":
                self.assertIsInstance(e["ts"], (int, float))
            if e["ph"] == "X":
                self.assertGreaterEqual(e["dur"], 0)
        kinds = {e["args"]["name"].split()[2] for e in ev if e["ph"] == "M" and e["name"] == "process_name"}
        self.assertEqual(kinds, {"cpu", "counters", "gpu", "signposts"})
        # overlapping slices of one lane get separate tids
        gpu = [e for e in ev if e.get("cat") == "metal-gpu-intervals"]
        self.assertEqual(len(gpu), 3)
        n = len([e for e in ev if e["ph"] != "M"])
        os.remove(os.path.join(self.out, "instruments.json"))
        self.assertEqual(self.report("--run-dir", self.run_dir, "--ranks", "1", "--limit", str(n - 1)), 1)
        self.assertIn("over --limit", self.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.out, "instruments.json")))
        self.assertTrue(os.path.exists(os.path.join(self.out, "rank1.md")))  # summaries still written
        self.assertEqual(self.report("--run-dir", self.run_dir, "--ranks", "1", "--tracks", "counters"), 0)
        self.assertEqual({e["ph"] for e in self.trace()["traceEvents"]}, {"M", "C"})
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--tracks", "cpu", "--window-ms", "0", "1")
        self.assertEqual(len([e for e in self.trace()["traceEvents"] if e["ph"] == "i"]), 0)
        self.report("--run-dir", self.run_dir, "--ranks", "1", "--tracks", "cpu", "--window-ms", "0", "5000")
        self.assertEqual(len([e for e in self.trace()["traceEvents"] if e["ph"] == "i"]), 8)

    def test_one_rank_missing(self):
        self.capture()
        self.assertEqual(self.report("--run-dir", self.run_dir), 0)
        doc, text = self.rank(0)
        self.assertEqual(doc["captures"], [])
        self.assertIn("no export of rank 0", {n["item"]: n["reason"] for n in doc["not_available"]}["rank 0 capture"])
        self.assertIn("## Not available / not reported", text)
        self.assertEqual({e["pid"] // 1000 for e in self.trace()["traceEvents"]}, {2})

    def test_no_capture(self):
        os.makedirs(self.inst)
        self.assertEqual(self.report("--run-dir", self.run_dir), 1)
        self.assertIn("no capture found", self.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.out, "rank1.md")))


if __name__ == "__main__":
    unittest.main()
