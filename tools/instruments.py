#!/usr/bin/env python3
"""Instruments (xctrace) discovery and bounded per-rank captures of Leo ranks. Opt-in, measurement only; docs/profiling.md.

  tools/instruments.py discover [--hosts ALIAS,...|config] [--json] [--output F]
      What this Mac (and each named ssh alias; `config`: every [[hosts]] entry of leo.toml that is not this Mac) offers:
      xcode-select -p, xctrace version, templates (standard and custom), instruments, DevToolsSecurity and SIP status
      (reported, never changed), the user template dir.
  tools/instruments.py record --time-limit S [--template NAME | --template-file F] [--instrument NAME]...
                              [--ranks 0,1] [--launch-json F] [--launcher-pid P] [--wait S] [--delay S]
                              [--pid P --rank R --run-dir D] [--dry-run]
      One `xctrace record --attach <pid>` per selected rank, every host at once with the same time limit: the ranks
      of the latest launch (<state>/launch.json; with --launcher-pid, only that launch, waited for up to --wait
      seconds) or one local --pid. Each pid must run leo-rank (`ps`: argv[0] is .../leo-rank and the executable is
      `leo`) and belong to this run (its cwd is the run's rank dir, started no earlier than the launch), checked
      before any capture starts; its identity (start time, executable, argv, cwd) is checked again right before
      attaching. Output in <run dir>/instruments/: rank<N>-<host>-<template>.trace (the remote one copied back and
      verified before its remote copy is removed), .toc.xml, .xctrace.log, .metadata.json.
  tools/instruments.py export-schemas TRACE [--schema PATTERN]... [--run N] [--out-dir D] [--list]
      `xctrace export --toc` and one `--xpath` export per schema in the TOC that matches a pattern (fnmatch; default:
      the CPU sample, GPU counter, Metal GPU interval and signpost schemas), as <stem>.<schema>.xml beside the trace.

Run a capture inside the launch's own lease (docs/profiling.md has the full recipe):
  leoctl acquire --timeout 900 --duration 300 -- bash -c \
    'leoctl run --label prof -- bench ... & l=$!; tools/instruments.py record --launcher-pid $l --time-limit 20 \
       --template "Time Profiler"; wait $l'

Nothing here changes a security or privilege setting, and the only processes it signals are the xctrace recorders it
started (SIGINT, SIGTERM, then SIGKILL to the recorder's own process group, each after a bound, through a watchdog
beside each recorder) and its own runners.
"""
from __future__ import annotations

import argparse
import datetime
import fnmatch
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
TEMPLATES = ["Time Profiler", "CPU Profiler", "Metal System Trace", "GPU Counters"]
MAX_TIME_LIMIT = 600
LIVE_PHASES = ("running", "ready", "draining")
ENDED_PHASES = ("exited", "stopped", "stop_unverified")
DEFAULT_SCHEMAS = [
    "time-profile",
    "time-sample",
    "cpu-profile",
    "gpu-counter-info",
    "gpu-counter-value",
    "metal-gpu-counter-*",
    "metal-gpu-intervals",
    "metal-application-encoders-list",
    "os-signpost",
    "time-info",
]
USER_TEMPLATE_DIR = "Library/Application Support/Instruments/Templates"

# --- paths and config --------------------------------------------------------------------------------------------


def xdg(var: str, default: str) -> str:
    v = os.environ.get(var, "")
    return v if v.startswith("/") else os.path.join(os.path.expanduser("~"), default)


def state_dir() -> str:
    return os.path.join(xdg("XDG_STATE_HOME", ".local/state"), "leo")


def config_path() -> str:
    return os.environ.get("LEO_CONFIG") or os.path.join(xdg("XDG_CONFIG_HOME", ".config"), "leo", "leo.toml")


def parse_hosts(text: str) -> list[dict]:
    """The [[hosts]] tables of leo.toml (string and integer values; enough for name, rank, addr, ssh)."""
    hosts: list[dict] = []
    cur = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            cur = {} if line == "[[hosts]]" else None
            if cur is not None:
                hosts.append(cur)
            continue
        m = re.match(r'([A-Za-z0-9_-]+)\s*=\s*("(?:[^"\\]|\\.)*"|-?\d+)\s*(?:#.*)?$', line)
        if cur is not None and m:
            v = m.group(2)
            cur[m.group(1)] = json.loads(v) if v.startswith('"') else int(v)
    return hosts


def local_addrs() -> set[str]:
    out = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=10).stdout
    return set(re.findall(r"^\s*inet6? ([0-9a-fA-F.:]+)", out, re.M))


# --- running things here or over ssh -----------------------------------------------------------------------------


def runner_argv(ssh: str | None, script: str, args: list[str]) -> list[str]:
    """argv that runs `bash -c script _ args...` on this Mac (ssh None) or on the ssh alias."""
    argv = ["/bin/bash", "-c", script, "_", *args]
    if ssh is None:
        return argv
    return ["ssh", *SSH_OPTS, ssh, " ".join(shlex.quote(a) for a in argv)]


def run(argv: list[str], timeout: float) -> tuple[int, str]:
    try:
        p = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout:.0f} s: {argv[0]}"
    except OSError as e:
        return 127, str(e)
    return p.returncode, p.stdout + p.stderr


def parse_sections(text: str) -> dict[str, str]:
    """Output of the helper scripts: `@@name [first line]` starts a section, the lines after it belong to it."""
    out: dict[str, str] = {}
    name = None
    for line in text.splitlines():
        m = re.match(r"@@([\w.]+)(?: (.*))?$", line)
        if m:
            name = m.group(1)
            out[name] = m.group(2) or ""
            continue
        if name is not None:
            out[name] = (out[name] + "\n" + line) if out[name] else line
    return out


# --- xctrace output ----------------------------------------------------------------------------------------------


def parse_list(text: str) -> dict[str, list[str]]:
    """`xctrace list templates|instruments`: `== Standard Templates ==` headers -> {"standard": [...], ...}."""
    groups: dict[str, list[str]] = {}
    cur = None
    for raw in text.splitlines():
        line = raw.strip()
        m = re.match(r"^==\s*(.+?)\s*==$", line)
        if m:
            words = m.group(1).lower().split()
            if words and words[-1] in ("templates", "instruments"):
                words = words[:-1]
            cur = groups.setdefault(" ".join(words) or "other", [])
            continue
        if line and cur is not None:
            cur.append(line)
    return groups


def all_names(groups: dict[str, list[str]]) -> list[str]:
    return [n for names in groups.values() for n in names]


def devtools_state(text: str) -> str:
    t = text.lower()
    return "enabled" if "currently enabled" in t else "disabled" if "currently disabled" in t else "unknown"


def sip_state(text: str) -> str:
    t = text.lower()
    return "enabled" if "status: enabled" in t else "disabled" if "status: disabled" in t else "unknown"


def parse_toc(text: str) -> dict:
    """`xctrace export --toc`: per run, the target process, the summary and the schemas of its tables. The TOC
    also lists the target's environment, whose values may hold control characters XML does not allow: dropped."""
    root = ET.fromstring(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text))
    runs = []
    for r in root.iter("run"):
        info = r.find("info")
        summary = info.find("summary") if info is not None else None
        proc = info.find("target/process") if info is not None else None

        def s(tag: str) -> str | None:
            e = summary.find(tag) if summary is not None else None
            return e.text if e is not None else None

        schemas: list[str] = []
        for t in r.iter("table"):
            sc = t.get("schema")
            if sc and sc not in schemas:
                schemas.append(sc)
        runs.append(
            {
                "number": int(r.get("number", "0")),
                "process": None if proc is None else {"name": proc.get("name"), "pid": proc.get("pid"), "type": proc.get("type")},
                "template": s("template-name"),
                "start": s("start-date"),
                "end": s("end-date"),
                "duration_s": float(s("duration")) if s("duration") else None,
                "end_reason": s("end-reason"),
                "instruments_version": s("instruments-version"),
                "schemas": schemas,
            }
        )
    return {"runs": runs}


HINTS = [
    (
        r"task_for_pid|not permitted|permission denied|insufficient privilege|requires root|not authorized|authoriz",
        "xctrace was refused access to the process. Nothing was changed: run the capture as the user that owns the "
        "rank, and see `tools/instruments.py discover` (DevToolsSecurity, SIP) and docs/profiling.md, 'Permissions'. "
        "Enabling developer tools access or changing SIP is the machine owner's decision, made by hand.",
    ),
    (
        r"developer mode|devtoolssecurity|developer tools",
        "xctrace needs developer tools access here. Nothing was changed: the owner can run `DevToolsSecurity -status` "
        "and decide on `sudo DevToolsSecurity -enable` by hand (docs/profiling.md, 'Permissions').",
    ),
    (
        r"system integrity protection|\bSIP\b",
        "the capture is limited by System Integrity Protection. Nothing was changed; pick a template that does not "
        "need it (docs/profiling.md, 'Availability').",
    ),
    (
        r"privacy|prompt",
        "xctrace wanted an interactive privacy approval (--no-prompt skips it). Approve Instruments once in a GUI "
        "session of that user if the capture needs it.",
    ),
    (
        r"cannot find template|unknown template",
        "the template is not installed on that host: `tools/instruments.py discover` lists what each host offers.",
    ),
    (
        r"cannot find process|no such process|failed to attach|unable to attach|process .* not found",
        "the rank was gone (or never attachable) when xctrace attached: start the capture while the launch is up "
        "(--launcher-pid, --wait).",
    ),
]


def permission_hint(text: str) -> str | None:
    for pat, hint in HINTS:
        if re.search(pat, text, re.I):
            return hint
    return None


# --- discover ----------------------------------------------------------------------------------------------------

DISCOVER_SCRIPT = r"""
sec() { n=$1; shift; printf '@@%s\n' "$n"; "$@" 2>&1; printf '@@%s.rc %s\n' "$n" $?; }
sec os sw_vers -productVersion
sec xcode_select xcode-select -p
sec xctrace_version xcrun xctrace version
sec templates xcrun xctrace list templates
sec instruments xcrun xctrace list instruments
sec devtools_security DevToolsSecurity -status
sec sip csrutil status
sec user_templates ls -1 "$HOME/""$1"
"""


def discover_report(label: str, text: str, rc: int) -> dict:
    s = parse_sections(text)

    def ok(n: str) -> bool:
        return s.get(n + ".rc") == "0"

    templates = parse_list(s.get("templates", "")) if ok("templates") else {}
    instruments = parse_list(s.get("instruments", "")) if ok("instruments") else {}
    tnames = all_names(templates)
    inames = all_names(instruments)
    return {
        "host": label,
        "reachable": rc != 255 and "xcode_select" in s,
        "error": None if "xcode_select" in s else text.strip()[-500:],
        "macos": s.get("os", "").strip() or None,
        "xcode_select": s.get("xcode_select", "").strip() if ok("xcode_select") else None,
        "xctrace_version": s.get("xctrace_version", "").strip() if ok("xctrace_version") else None,
        "xctrace_error": None if ok("xctrace_version") else s.get("xctrace_version", "").strip() or None,
        "templates": templates,
        "instruments": instruments,
        "capture_templates": {t: t in tnames for t in TEMPLATES},
        "metal_gpu_counters_instrument": "Metal GPU Counters" in inames,
        "devtools_security": devtools_state(s.get("devtools_security", "")),
        "devtools_security_text": s.get("devtools_security", "").strip(),
        "sip": sip_state(s.get("sip", "")),
        "user_template_dir": "~/" + USER_TEMPLATE_DIR,
        "user_templates": s.get("user_templates", "").split("\n") if ok("user_templates") and s.get("user_templates") else [],
    }


def discover_hosts(spec: str | None) -> list[tuple[str, str | None]]:
    """(label, ssh alias or None for this Mac): this Mac first, then the named aliases."""
    out: list[tuple[str, str | None]] = [("local", None)]
    if not spec:
        return out
    aliases: list[str] = []
    for item in spec.split(","):
        item = item.strip()
        if item == "config":
            with open(config_path()) as f:
                hosts = parse_hosts(f.read())
            mine = local_addrs()
            aliases += [h["ssh"] for h in hosts if "ssh" in h and h.get("addr") not in mine]
        elif item:
            aliases.append(item)
    for a in aliases:
        if a not in [x[1] for x in out]:
            out.append((a, a))
    return out


def summarize(rep: dict) -> str:
    lines = [f"== {rep['host']}"]
    if not rep["reachable"]:
        return "\n".join(lines + [f"  unreachable: {rep['error']}"])
    lines.append(f"  macOS {rep['macos']}; xcode-select: {rep['xcode_select']}")
    lines.append(f"  xctrace: {rep['xctrace_version'] or 'not available: ' + str(rep['xctrace_error'])}")
    for g, names in rep["templates"].items():
        lines.append(f"  {g} templates ({len(names)}): {', '.join(names)}")
    avail = [t + (" yes" if v else " no") for t, v in rep["capture_templates"].items()]
    lines.append(f"  capture templates: {'; '.join(avail)}")
    lines.append(f"  Metal GPU Counters instrument: {'yes' if rep['metal_gpu_counters_instrument'] else 'no'}")
    n = sum(len(v) for v in rep["instruments"].values())
    lines.append(f"  instruments: {n}")
    lines.append(f"  DevToolsSecurity: {rep['devtools_security']}; SIP: {rep['sip']} (reported only)")
    lines.append(f"  user templates ({rep['user_template_dir']}): {', '.join(rep['user_templates']) or 'none'}")
    return "\n".join(lines)


def cmd_discover(a: argparse.Namespace) -> int:
    reports = []
    for label, ssh in discover_hosts(a.hosts):
        rc, out = run(runner_argv(ssh, DISCOVER_SCRIPT, [USER_TEMPLATE_DIR]), timeout=120)
        reports.append(discover_report(label, out, rc))
    doc = {"schema": 1, "at": utc_now(), "hosts": reports}
    if a.output:
        with open(a.output, "w") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
    if a.json:
        print(json.dumps(doc, indent=2))
    else:
        print("\n".join(summarize(r) for r in reports))
    return 0 if all(r["reachable"] and r["xctrace_version"] for r in reports) else 1


# --- export ------------------------------------------------------------------------------------------------------


def xctrace_argv(*args: str) -> list[str]:
    return ["xcrun", "xctrace", *args]


def toc_argv(trace: str, out: str) -> list[str]:
    return xctrace_argv("export", "--input", trace, "--toc", "--output", out)


def xpath_for(run_no: int, schema: str) -> str:
    return f'/trace-toc/run[@number="{run_no}"]/data/table[@schema="{schema}"]'


def xpath_argv(trace: str, run_no: int, schema: str, out: str) -> list[str]:
    return xctrace_argv("export", "--input", trace, "--xpath", xpath_for(run_no, schema), "--output", out)


def trace_stem(trace: str) -> str:
    base = os.path.basename(trace.rstrip("/"))
    return base[: -len(".trace")] if base.endswith(".trace") else base


def select_schemas(available: list[str], patterns: list[str]) -> list[str]:
    return [s for s in available if any(fnmatch.fnmatchcase(s, p) for p in patterns)]


def export_toc(trace: str, out: str) -> tuple[int, str]:
    return run(toc_argv(trace, out), timeout=300)


def cmd_export(a: argparse.Namespace) -> int:
    trace = a.trace.rstrip("/")
    out_dir = a.out_dir or os.path.dirname(os.path.abspath(trace))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, trace_stem(trace))
    toc = stem + ".toc.xml"
    if not os.path.exists(toc):
        rc, out = export_toc(trace, toc)
        if rc != 0:
            print(f"export --toc failed (exit {rc}): {out.strip()}", file=sys.stderr)
            return 1
    with open(toc) as f:
        runs = parse_toc(f.read())["runs"]
    run_ = next((r for r in runs if r["number"] == a.run), None)
    if run_ is None:
        print(f"no run {a.run} in {toc} (runs: {[r['number'] for r in runs]})", file=sys.stderr)
        return 1
    if a.list:
        print("\n".join(run_["schemas"]))
        return 0
    chosen = select_schemas(run_["schemas"], a.schema or DEFAULT_SCHEMAS)
    if not chosen:
        print(f"no schema of run {a.run} matches {a.schema or DEFAULT_SCHEMAS}", file=sys.stderr)
        return 1
    failed = 0
    for sc in chosen:
        dst = f"{stem}.{sc}.xml"
        rc, out = run(xpath_argv(trace, a.run, sc, dst), timeout=600)
        print(f"{sc}: {'ok ' + dst if rc == 0 else f'exit {rc}: ' + out.strip()}")
        failed += rc != 0
    print(f"toc: {toc}")
    return 1 if failed else 0


# --- record: targets ---------------------------------------------------------------------------------------------


def check_rank_process(pid: int, comm: str, ucomm: str, command: str) -> str | None:
    """None when pid runs leo-rank (argv[0] .../leo-rank, the executable `leo`), else why not."""
    comm, ucomm, command = comm.strip(), ucomm.strip(), command.strip()
    if not command:
        return f"pid {pid} is not running"
    if os.path.basename(comm) != "leo-rank":
        return f"pid {pid} is not a leo-rank: {command[:200]}"
    if ucomm != "leo":
        return f"pid {pid} is named leo-rank but its executable is {ucomm!r}, not leo: {command[:200]}"
    if command != comm and not command.startswith(comm + " "):
        return f"pid {pid}: command line {command[:200]!r} does not start with {comm!r}"
    return None


def parse_utc(s: str | None) -> float | None:
    try:
        return datetime.datetime.strptime(s or "", "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp()
    except ValueError:
        return None


START_SLACK_S = 60


def check_binding(t: dict, cwd: str, start_epoch: str) -> str | None:
    """None when the process belongs to the target's run: its cwd is that run's rank dir (leoctl starts each rank
    in <run dir>/rank<r> on its host, the run dir named <stamp>-<label>), and it started (start_epoch, from the
    snapshot's lstart on its host) no earlier than the launch, less START_SLACK_S for clock skew, else why not."""
    if not cwd.endswith(t["rank_dir"]):
        return f"pid {t['pid']} works in {cwd or '?'}, not in this run's rank dir (...{t['rank_dir']}): another run's rank"
    nb = t.get("not_before")
    if nb is not None:
        if not start_epoch.strip().isdigit():
            return f"pid {t['pid']}: cannot read its start time"
        started = int(start_epoch)
        if started < nb - START_SLACK_S:
            return f"pid {t['pid']} started {nb - started:.0f} s before the launch: another run's rank"
    return None


IDENT_FIELDS = ("lstart", "comm", "ucomm", "command", "cwd", "lstart_end")
IDENT_SEP = "\x1f"


def check_snapshot(t: dict, s: dict[str, str]) -> str | None:
    """Validates the one identity snapshot of the preflight (@@ident: every field read from it, its start time read
    before and after the others and equal) and binds the target to it: sets t["ident"] (compared again right before
    the attach) and t["command"]. Returns why not, or None."""
    ident = s.get("ident", "")
    parts = ident.split(IDENT_SEP)
    if len(parts) != len(IDENT_FIELDS):
        return f"pid {t['pid']}: cannot read the process ({len(parts)} identity fields)"
    f = dict(zip(IDENT_FIELDS, parts))
    if not f["lstart"] or f["lstart"] != f["lstart_end"]:
        return f"pid {t['pid']} is not running, or changed while it was checked"
    why = check_rank_process(t["pid"], f["comm"], f["ucomm"], f["command"]) or check_binding(
        t, f["cwd"], s.get("start_epoch", "")
    )
    if why:
        return why
    t["ident"] = ident
    t["command"] = f["command"].strip()
    return None


def launch_targets(doc: dict, ranks: list[int] | None, launcher_pid: int | None) -> tuple[list[dict], str | None]:
    """The selected ranks of a launch record (launch.json), or why it is not (yet) usable."""
    if launcher_pid is not None and doc.get("launcher_pid") != launcher_pid:
        return [], f"launch.json is another launch (launcher pid {doc.get('launcher_pid')}, not {launcher_pid})"
    phase = doc.get("phase")
    if phase not in LIVE_PHASES:
        return [], f"launch {doc.get('label')!r} is {phase}, not live"
    by_rank = {r.get("rank"): r for r in doc.get("ranks", [])}
    want = sorted(by_rank) if ranks is None else ranks
    out = []
    for r in want:
        x = by_rank.get(r)
        if x is None:
            return [], f"launch {doc.get('label')!r} has no rank {r}"
        if not isinstance(x.get("pid"), int):
            return [], f"rank {r} has no pid yet"
        if x.get("exit_code") is not None:
            return [], f"rank {r} already exited ({x['exit_code']})"
        if x.get("local") is True:
            ssh = None
        elif isinstance(x.get("ssh"), str) and x["ssh"]:
            ssh = x["ssh"]
        else:
            return [], f"rank {r} is not local and has no ssh alias"
        out.append(
            {
                "rank": r,
                "host": x.get("host") or f"rank{r}",
                "ssh": ssh,
                "pid": x["pid"],
                "rank_dir": f"/{os.path.basename(str(doc.get('run_dir', '')).rstrip('/'))}/rank{r}",
                "not_before": parse_utc(doc.get("started_at")),
            }
        )
    if not out:
        return [], "no ranks selected"
    return out, None


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_launch(path: str, ranks: list[int] | None, launcher_pid: int | None, wait_s: float) -> tuple[dict, list[dict]]:
    """Polls launch.json until the selected ranks are live (at most wait_s seconds). Raises SystemExit on refusal."""
    deadline = time.monotonic() + wait_s
    why = "no launch.json"
    while True:
        doc: dict = {}
        try:
            with open(path) as f:
                doc = json.load(f)
        except (OSError, ValueError) as e:
            why = f"{path}: {e}"
        if doc:
            targets, why = launch_targets(doc, ranks, launcher_pid)
            lp = doc.get("launcher_pid")
            if why is None and isinstance(lp, int) and not pid_alive(lp):
                why = f"the launcher (pid {lp}) is gone"
            elif why is None:
                return doc, targets
            if launcher_pid is not None and doc.get("launcher_pid") == launcher_pid and doc.get("phase") in ENDED_PHASES:
                break
        if launcher_pid is not None and not pid_alive(launcher_pid):
            why = f"the launcher (pid {launcher_pid}) exited before its ranks were live ({why})"
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.5)
    raise SystemExit(refuse(why))


LAUNCH_KEYS = ("launcher_pid", "started_at", "run_dir", "label")


def same_launch(path: str, launch: dict, targets: list[dict]) -> str | None:
    """None when launch.json still records the same live launch with the same rank pids, else why not."""
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        return f"{path}: {e}"
    for k in LAUNCH_KEYS:
        if doc.get(k) != launch.get(k):
            return f"launch.json changed ({k}: {launch.get(k)!r} -> {doc.get(k)!r})"
    if doc.get("phase") not in LIVE_PHASES:
        return f"the launch is {doc.get('phase')} now"
    pids = {r.get("rank"): r for r in doc.get("ranks", [])}
    for t in targets:
        x = pids.get(t["rank"], {})
        if x.get("pid") != t["pid"] or x.get("exit_code") is not None:
            return f"rank {t['rank']} changed (pid {x.get('pid')}, exit {x.get('exit_code')})"
    return None


def refuse(msg: str) -> int:
    print(f"instruments: refused: {msg}", file=sys.stderr)
    return 2


# --- record: one rank --------------------------------------------------------------------------------------------

# One identity snapshot of pid $1, the fields IDENT_FIELDS joined by \037: start time (read first and last, so a pid
# reused meanwhile shows), argv[0], executable, command line, working directory. A capture is bound to it.
IDENT_FN = r"""
export LC_ALL=C
lstart() { ps -o lstart= -p "$1" 2>/dev/null | sed 's/ *$//'; }
ident() {
  printf '%s\037%s\037%s\037%s\037%s\037%s' "$(lstart "$1")" "$(ps -o comm= -p "$1" 2>/dev/null)" \
    "$(ps -o ucomm= -p "$1" 2>/dev/null | sed 's/ *$//')" "$(ps -o command= -p "$1" 2>/dev/null)" \
    "$(lsof -a -p "$1" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')" "$(lstart "$1")"
}
"""

# The identity snapshot and its start time in seconds since the epoch (from the snapshot's own lstart), then the
# xctrace setup of the host.
PREFLIGHT_SCRIPT = IDENT_FN + r"""
snap=$(ident "$1")
printf '@@ident %s\n' "$snap"
printf '@@start_epoch %s\n' "$(date -j -f '%a %b %d %T %Y' "${snap%%$'\037'*}" +%s 2>/dev/null)"
printf '@@xctrace %s\n' "$(xcrun -f xctrace 2>&1)"
printf '@@templates\n'; xcrun xctrace list templates 2>&1
printf '@@instruments\n'; xcrun xctrace list instruments 2>&1
printf '@@template_file\n'; [ -z "$2" ] || { [ -e "$2" ] && echo present; }
"""

# $1 pid, $2 its identity as checked (ident), $3 output (an absolute .trace path, or tmp:<name> for a fresh temp
# dir), $4 the watchdog's grace in seconds, then the xctrace record options. Closing stdin (or the ssh connection
# ending) makes the watchdog stop the recorder: SIGINT (xctrace saves what it has), SIGTERM after $4 s, then SIGKILL
# to the recorder's own process group (started with job control: its own group) after $4 s more.
# The transport (stdout, the ssh connection) may go at any moment: SIGPIPE is ignored from the start (the recorder gets
# the default back), so no write can end the script, and the watchdog starts before anything is written after the
# recorder's start. Every report goes through `say`, an external printf: a failed write of bash's own printf or echo
# stays in its output buffer and would leak into the next command substitution (the identity, the temp dir).
RECORD_SCRIPT = IDENT_FN + r"""
set -u
trap '' PIPE
say() { /usr/bin/printf '%s\n' "$*" 2>/dev/null; }
pid=$1 want=$2 out=$3 grace=$4
shift 4
exec 3<&0
x=$(xcrun -f xctrace 2>/dev/null) || { say "@@refuse xcrun cannot find xctrace (xcode-select -p)"; exit 3; }
say "@@xcode $(xcode-select -p 2>&1)"
say "@@version $("$x" version 2>&1)"
have=$(ident "$pid")
[ "$have" = "$want" ] || { say "@@refuse pid $pid is no longer the checked process: $have"; exit 3; }
case $out in
  tmp:*) d=$(mktemp -d "${TMPDIR:-/tmp}/leo-instruments.XXXXXX") || exit 1
         say "@@tmpdir $d"; out=$d/${out#tmp:} ;;
esac
log=${out%.trace}.xctrace.log
say "@@start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
# job control for this one start only: a background job of a non-interactive shell would ignore SIGINT
set -m
( trap - PIPE; exec "$x" record "$@" --attach "$pid" --no-prompt --output "$out" > "$log" 2>&1 < /dev/null ) &
xp=$!
set +m
# the watchdog first, then the recorder's metadata
(
  read -r _ <&3
  kill -INT "$xp" 2>/dev/null || exit 0
  say "@@signal INT"
  for sig in TERM KILL; do
    i=0
    while kill -0 "$xp" 2>/dev/null && [ "$i" -lt $((grace * 10)) ]; do i=$((i + 1)); sleep 0.1; done
    kill -0 "$xp" 2>/dev/null || exit 0
    if [ $sig = KILL ]; then kill -KILL -- "-$xp" 2>/dev/null; else kill -TERM "$xp" 2>/dev/null; fi
    say "@@signal $sig"
  done
) &
w=$!
say "@@xctrace_pid $xp"
say "@@xctrace_path $x"
wait "$xp"
rc=$?
kill "$w" 2>/dev/null
wait "$w" 2>/dev/null
say "@@end $(date -u +%Y-%m-%dT%H:%M:%SZ)"
say "@@rc $rc"
"""


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "x"


def record_options(template: str | None, template_file: str | None, instruments: list[str], time_limit: int) -> list[str]:
    opts = ["--template", template_file or template or "Time Profiler"]
    for i in instruments:
        opts += ["--instrument", i]
    return opts + ["--time-limit", f"{time_limit}s"]


def parse_time_limit(s: str) -> int:
    m = re.fullmatch(r"(\d+)(s|m)?", s.strip())
    if not m:
        raise argparse.ArgumentTypeError(f"time limit {s!r}: seconds, or N s / N m")
    v = int(m.group(1)) * (60 if m.group(2) == "m" else 1)
    if not 1 <= v <= MAX_TIME_LIMIT:
        raise argparse.ArgumentTypeError(f"time limit {v} s: 1 to {MAX_TIME_LIMIT} s")
    return v


def unique_stem(dir_: str, stem: str) -> str:
    n, cand = 1, stem
    while any(os.path.exists(os.path.join(dir_, cand + ext)) for ext in (".trace", ".partial.trace", ".metadata.json")):
        n += 1
        cand = f"{stem}-{n}"
    return cand


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_rev() -> str | None:
    here = os.path.dirname(os.path.abspath(__file__))
    rc, out = run(["git", "-C", here, "describe", "--always", "--dirty", "--abbrev=40"], timeout=10)
    return out.strip() if rc == 0 else None


def quiet_status() -> str | None:
    if shutil.which("leoctl") is None:
        return None
    rc, out = run(["leoctl", "quiet", "status"], timeout=30)
    return out.strip() if rc == 0 else f"exit {rc}: {out.strip()[-300:]}"


class Capture:
    """One rank's recorder: a bash runner (here or over ssh) around `xctrace record`, plus its output lines."""

    def __init__(self, target: dict, stem: str, inst_dir: str):
        self.t = target
        self.stem = stem
        self.dir = inst_dir
        self.proc: subprocess.Popen | None = None
        self.lines: list[str] = []
        self.reader: threading.Thread | None = None
        self.stopped_by: str | None = None

    @property
    def trace(self) -> str:
        return os.path.join(self.dir, self.stem + ".trace")

    def argv(self, options: list[str], grace: int) -> list[str]:
        out = self.trace if self.t["ssh"] is None else f"tmp:{self.stem}.trace"
        return runner_argv(self.t["ssh"], RECORD_SCRIPT, [str(self.t["pid"]), self.t["ident"], out, str(grace), *options])

    def start(self, options: list[str], grace: int) -> None:
        self.proc = subprocess.Popen(
            self.argv(options, grace),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            self.lines.append(line.rstrip("\n"))

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def request_stop(self, why: str) -> None:
        """Closes the runner's stdin: its watchdog sends the recorder SIGINT, then SIGTERM after the grace."""
        if self.stopped_by is None:
            self.stopped_by = why
        if self.proc and self.proc.stdin and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                pass

    def end_runner(self, wait_s: float) -> None:
        """Waits for the runner (the watchdog's INT, TERM and KILL of the recorder take up to 2 graces); then, our
        own child only: SIGTERM, SIGKILL to the runner, and SIGKILL to the recorder's process group when it is still
        the recorder this runner started here (a remote one is the watchdog's, which outlives the ssh)."""
        if not self.proc:
            return
        for sig, w in ((None, wait_s), (signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
            if sig is not None and self.proc.poll() is None:
                self.proc.send_signal(sig)
                self.stopped_by = (self.stopped_by or "") + f"; runner {sig.name}"
            try:
                self.proc.wait(w)
                break
            except subprocess.TimeoutExpired:
                continue
        if self.reader:
            self.reader.join(5)
        if self.t["ssh"] is None:
            self.kill_recorder()
        for pipe in (self.proc.stdin, self.proc.stdout):
            if pipe and not pipe.closed:
                try:
                    pipe.close()
                except OSError:
                    pass

    def kill_recorder(self) -> None:
        """SIGKILL to the local recorder's process group, if that group is still led by the xctrace it started."""
        ev = self.events()
        xp = ev.get("xctrace_pid", "").strip()
        path = ev.get("xctrace_path", "").strip()
        if not xp.isdigit() or not path:
            return
        xp_i = int(xp)
        try:
            if os.getpgid(xp_i) != xp_i:
                return
        except OSError:
            return
        _, comm = run(["ps", "-o", "comm=", "-p", xp], timeout=10)
        if comm.strip() == path:
            try:
                os.killpg(xp_i, signal.SIGKILL)
                self.stopped_by = (self.stopped_by or "") + "; recorder group SIGKILL"
            except OSError:
                pass

    def events(self) -> dict[str, str]:
        return parse_sections("\n".join(self.lines))


REMOTE_MANIFEST = r"""cd "$1" && find . -type f -exec stat -f '%z %N' {} +"""


def parse_manifest(text: str) -> dict[str, int]:
    out = {}
    for line in text.splitlines():
        size, _, name = line.partition(" ")
        if size.isdigit() and name:
            out[os.path.normpath(name)] = int(size)
    return out


def fetch_remote(ssh: str, tmpdir: str, dst: str, stem: str) -> tuple[bool, str]:
    """Copies a finished remote capture's temp dir into a staging dir beside dst's captures and checks every file
    arrived whole (same names and sizes as there). Only then are the files moved into dst and the remote dir removed.
    Otherwise the remote dir stays, a partial local copy is renamed <stem>.copy-failed (never a *.trace name), and
    the note says where both are."""
    keep = f"the capture stays on {ssh} in {tmpdir}"
    if "/leo-instruments." not in tmpdir:
        return False, f"unexpected remote dir {tmpdir}; {keep}"
    rc, out = run(runner_argv(ssh, REMOTE_MANIFEST, [tmpdir]), timeout=120)
    remote = parse_manifest(out) if rc == 0 else {}
    if not remote:
        return False, f"cannot list it there (exit {rc}): {out.strip()[-300:]}; {keep}"
    stage = os.path.join(dst, f".{stem}.incoming")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    rc, out = run(["rsync", "-a", "-e", "ssh " + " ".join(SSH_OPTS), f"{ssh}:{tmpdir}/", stage + "/"], timeout=1800)
    why = None
    if rc != 0:
        why = f"copy back failed (rsync exit {rc}): {out.strip()[-300:]}"
    else:
        bad = [
            n
            for n, size in remote.items()
            if not os.path.isfile(os.path.join(stage, n)) or os.path.getsize(os.path.join(stage, n)) != size
        ]
        if bad:
            why = f"copy back incomplete ({len(bad)} of {len(remote)} files missing or short, e.g. {bad[0]})"
    if why:
        failed, n = os.path.join(dst, stem + ".copy-failed"), 1
        while os.path.exists(failed):
            n += 1
            failed = os.path.join(dst, f"{stem}.copy-failed-{n}")
        os.rename(stage, failed)
        return False, f"{why}; the partial copy is {os.path.basename(failed)}; {keep}"
    for name in os.listdir(stage):
        os.rename(os.path.join(stage, name), os.path.join(dst, name))
    os.rmdir(stage)
    rc, out = run(["ssh", *SSH_OPTS, ssh, "rm -rf -- " + shlex.quote(tmpdir)], timeout=60)
    return True, "" if rc == 0 else f"copied, but removing {ssh}:{tmpdir} failed (exit {rc})"


def finish(c: Capture, meta_base: dict, export: bool) -> dict:
    ev = c.events()
    t = c.t
    note: list[str] = []
    rc_s = ev.get("rc", "").split("\n")[0].strip()
    rc = int(rc_s) if rc_s.lstrip("-").isdigit() else None
    fetched = True
    if t["ssh"] is not None and ev.get("tmpdir"):
        if rc is None or not ev.get("end"):
            # no report that the recorder ended (the transport was lost, or the runner was killed): it may still be
            # writing, so nothing is copied or removed
            fetched = False
            note.append(f"the recorder's end was never reported; the capture stays on {t['ssh']} in {ev['tmpdir']}")
        else:
            fetched, fnote = fetch_remote(t["ssh"], ev["tmpdir"], c.dir, c.stem)
            if fnote:
                note.append(fnote)
    log_path = os.path.join(c.dir, c.stem + ".xctrace.log")
    log = ""
    if os.path.exists(log_path):
        with open(log_path, errors="replace") as f:
            log = f.read()
    saved = fetched and "Output file saved as" in log and os.path.exists(c.trace)
    trace = c.trace
    if ev.get("refuse") is not None:
        status = "refused"
        note.append(ev["refuse"])
    elif not fetched:
        status = "remote-kept"
    elif saved and rc == 0:
        status = "ok"
    elif saved:
        status = "saved-nonzero-exit"
    elif os.path.exists(c.trace):
        status = "partial"
        trace = os.path.join(c.dir, c.stem + ".partial.trace")
        os.rename(c.trace, trace)
        note.append("the recorder did not finish saving; kept as .partial.trace (it may not open)")
    else:
        status = "failed"
    if c.stopped_by:
        note.append(f"stopped: {c.stopped_by}")
    runner_rc = c.proc.returncode if c.proc else None
    if t["ssh"] is not None and runner_rc == 255:
        note.append("ssh failed (exit 255)")
    toc = None
    if saved and export:
        toc_path = os.path.join(c.dir, c.stem + ".toc.xml")
        erc, eout = export_toc(trace, toc_path)
        if erc == 0 and os.path.exists(toc_path):
            try:
                with open(toc_path, errors="replace") as f:
                    toc = parse_toc(f.read())
            except ET.ParseError as e:
                note.append(f"cannot parse {c.stem}.toc.xml: {e}")
        else:
            note.append(f"export --toc failed (exit {erc}): {eout.strip()[-300:]}")
    meta = dict(meta_base)
    meta.update(
        {
            "rank": t["rank"],
            "host": t["host"],
            "ssh": t["ssh"],
            "local": t["ssh"] is None,
            "pid": t["pid"],
            "command": t["command"],
            "xcode_select": ev.get("xcode"),
            "xctrace_version": ev.get("version"),
            "start_utc": ev.get("start"),
            "end_utc": ev.get("end"),
            "xctrace_exit": rc,
            "runner_exit": runner_rc,
            "signals": [ln.split(" ", 1)[1] for ln in c.lines if ln.startswith("@@signal ")] or None,
            "status": status,
            "trace": os.path.basename(trace) if fetched and os.path.exists(trace) else None,
            "remote_dir": f"{t['ssh']}:{ev['tmpdir']}" if not fetched else None,
            "toc": c.stem + ".toc.xml" if toc else None,
            "xctrace_log": os.path.basename(log_path) if os.path.exists(log_path) else None,
            "toc_summary": toc,
            "note": "; ".join(note) or None,
            "hint": permission_hint(log + "\n" + "\n".join(note)) if status != "ok" else None,
        }
    )
    with open(os.path.join(c.dir, c.stem + ".metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    return meta


def preflight(t: dict, template: str | None, template_file: str | None, instruments: list[str]) -> str | None:
    """Checks one target on its host: the pid runs leo-rank and belongs to this run (check_binding), xctrace and the
    template (and instruments) are there. Sets t["command"] and t["ident"]. Returns why not, or None."""
    rc, out = run(runner_argv(t["ssh"], PREFLIGHT_SCRIPT, [str(t["pid"]), template_file or ""]), timeout=120)
    s = parse_sections(out)
    where = f"rank {t['rank']} on {t['host']}"
    if "ident" not in s:
        return f"{where}: cannot inspect the host (exit {rc}): {out.strip()[-300:]}"
    bad = check_snapshot(t, s)
    if bad:
        return f"{where}: {bad}"
    if not s.get("xctrace", "").startswith("/"):
        return f"{where}: no xctrace ({s.get('xctrace', '').strip()}); `tools/instruments.py discover` shows the setup"
    if template_file:
        if s.get("template_file", "").strip() != "present":
            return f"{where}: no template file {template_file} there (copy it to the same path on every host)"
    else:
        names = all_names(parse_list(s.get("templates", "")))
        if template not in names:
            return f"{where}: template {template!r} is not listed by `xctrace list templates` there ({', '.join(names)})"
    inames = all_names(parse_list(s.get("instruments", "")))
    for i in instruments:
        if i not in inames:
            return f"{where}: instrument {i!r} is not listed by `xctrace list instruments` there"
    return None


def record(a: argparse.Namespace, start_grace: float = 120.0, stop_grace: int = 60) -> int:
    """The record subcommand. start_grace: seconds past the time limit before the recorders are stopped;
    stop_grace: seconds between the watchdog's SIGINT and SIGTERM."""
    template = None if a.template_file else (a.template or "Time Profiler")
    template_file = os.path.abspath(a.template_file) if a.template_file else None
    launch: dict = {}
    if a.pid is not None:
        if a.rank is None or not a.run_dir:
            return refuse("--pid needs --rank and --run-dir")
        run_dir = a.run_dir
        targets = [
            {
                "rank": a.rank,
                "host": socket.gethostname().split(".")[0],
                "ssh": None,
                "pid": a.pid,
                "rank_dir": f"/{os.path.basename(os.path.abspath(run_dir))}/rank{a.rank}",
                "not_before": None,
            }
        ]
        path = None
    else:
        path = a.launch_json or os.path.join(state_dir(), "launch.json")
        try:
            launch, targets = wait_launch(path, a.ranks, a.launcher_pid, a.wait)
        except SystemExit as e:
            return int(e.code or 2)
        run_dir = a.run_dir or launch.get("run_dir")
        if not run_dir or not os.path.isdir(run_dir):
            return refuse(f"run dir {run_dir!r} is not a directory here")
    for t in targets:
        why = preflight(t, template, template_file, a.instrument)
        if why:
            return refuse(why)
    inst_dir = os.path.join(run_dir, "instruments")
    tslug = slug(trace_stem(template_file) if template_file else template or "")
    options = record_options(template, template_file, a.instrument, a.time_limit)
    caps = []
    if not a.dry_run:
        os.makedirs(inst_dir, exist_ok=True)
    for t in targets:
        stem = unique_stem(inst_dir, f"rank{t['rank']}-{slug(t['host'])}-{tslug}")
        caps.append(Capture(t, stem, inst_dir))
    if a.dry_run:
        for c in caps:
            print(f"# rank {c.t['rank']} pid {c.t['pid']} on {c.t['host']}: {c.t['command']}")
            print(shlex.join(c.argv(options, stop_grace)))
        return 0
    if a.delay:
        time.sleep(a.delay)
    if path is not None:
        why = same_launch(path, launch, targets)
        if why:
            return refuse(why)
    meta_base = {
        "schema": 1,
        "tool": "tools/instruments.py record",
        "git_rev": git_rev(),
        "run_dir": run_dir,
        "launch": {k: launch.get(k) for k in ("label", "kind", "launcher_pid", "started_at")} if launch else None,
        "template": template,
        "template_file": template_file,
        "instruments": a.instrument,
        "time_limit_s": a.time_limit,
        "xctrace_options": options,
        "quiet_before": quiet_status(),
    }

    def on_signal(signum, _frame):
        raise KeyboardInterrupt(signal.Signals(signum).name)

    old = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGHUP)}
    interrupted = failure = None
    try:
        for c in caps:
            c.start(options, stop_grace)
            print(f"recording rank {c.t['rank']} (pid {c.t['pid']}, {c.t['host']}) -> {c.trace}", flush=True)
        deadline = time.monotonic() + a.time_limit + start_grace
        while any(c.alive() for c in caps):
            if time.monotonic() > deadline:
                for c in caps:
                    c.request_stop(f"still recording {start_grace:.0f} s after the time limit")
                break
            time.sleep(0.2)
    except KeyboardInterrupt as e:
        interrupted = str(e) or "SIGINT"
        for c in caps:
            c.request_stop(f"interrupted ({interrupted})")
    except Exception as e:
        failure = f"{type(e).__name__}: {e}"
        print(f"instruments: {failure}; stopping the recorders", file=sys.stderr)
        for c in caps:
            c.request_stop(f"another recorder failed to start ({failure})" if c.proc else f"not started ({failure})")
    finally:
        try:
            for c in caps:
                c.end_runner(2 * stop_grace + 15)
        finally:
            for s, h in old.items():
                signal.signal(s, h)
    meta_base["quiet_after"] = quiet_status()
    results = [finish(c, meta_base, export=True) for c in caps]
    ok = True
    for m, c in zip(results, caps):
        print(f"rank {m['rank']} ({m['host']}): {m['status']}; {os.path.join(inst_dir, c.stem)}.metadata.json")
        if m["note"]:
            print(f"  note: {m['note']}")
        if m["hint"]:
            print(f"  hint: {m['hint']}")
        ok &= m["status"] in ("ok", "saved-nonzero-exit") and failure is None
    if interrupted:
        return 130
    return 0 if ok else 1


# --- main --------------------------------------------------------------------------------------------------------


def parse_ranks(s: str) -> list[int]:
    try:
        return sorted({int(x) for x in s.split(",") if x.strip()})
    except ValueError:
        raise argparse.ArgumentTypeError(f"ranks {s!r}: comma-separated integers")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tools/instruments.py", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("discover", help="what xctrace offers on this Mac (and ssh aliases)")
    d.add_argument("--hosts", help="comma-separated ssh aliases, or `config` for leo.toml's other hosts")
    d.add_argument("--json", action="store_true", help="print the JSON report instead of the summary")
    d.add_argument("--output", help="also write the JSON report to this file")
    r = sub.add_parser("record", help="bounded xctrace capture of rank processes")
    r.add_argument("--time-limit", type=parse_time_limit, required=True, help=f"seconds (or Nm), at most {MAX_TIME_LIMIT}")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--template", help=f"a listed template name (default Time Profiler; e.g. {', '.join(TEMPLATES)})")
    g.add_argument("--template-file", help="a .tracetemplate path, present at the same path on every host")
    r.add_argument("--instrument", action="append", default=[], help="add a listed instrument (repeatable)")
    r.add_argument("--ranks", type=parse_ranks, help="ranks of the launch to record (default: all)")
    r.add_argument("--launch-json", help="launch record (default <state>/launch.json)")
    r.add_argument("--launcher-pid", type=int, help="only the launch whose leoctl pid is this (e.g. $! of `leoctl run &`)")
    r.add_argument("--wait", type=float, default=120.0, help="seconds to wait for the ranks to be live (default 120)")
    r.add_argument("--delay", type=float, default=0.0, help="seconds to wait after they are, before attaching")
    r.add_argument("--pid", type=int, help="record this local leo-rank pid instead of a launch's ranks")
    r.add_argument("--rank", type=int, help="its rank (with --pid)")
    r.add_argument("--run-dir", help="where instruments/ goes (default: the launch's run dir)")
    r.add_argument("--dry-run", action="store_true", help="check the targets, print the commands, record nothing")
    e = sub.add_parser("export-schemas", help="TOC and per-schema XML exports of a trace")
    e.add_argument("trace")
    e.add_argument("--schema", action="append", help="schema name or fnmatch pattern (repeatable)")
    e.add_argument("--run", type=int, default=1, help="run number (default 1)")
    e.add_argument("--out-dir", help="default: the trace's directory")
    e.add_argument("--list", action="store_true", help="list the run's schemas and export nothing more")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "discover":
        return cmd_discover(a)
    if a.cmd == "export-schemas":
        return cmd_export(a)
    return record(a)


if __name__ == "__main__":
    sys.exit(main())
