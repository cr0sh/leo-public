#!/usr/bin/env python3
"""Reconcile nextest JUnit against the workspace list, plan one timeout-only retry, and report."""
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple
import xml.etree.ElementTree as ET


MEMORY = "memory short (another process), not a slow test"
TIMEOUT = "test timeout"
LIMIT = 10
CEILING = 5  # seconds of a test's own time
# A timed-out parent may have outlived a failed thread or child. Preserve that
# evidence, but allow ordinary timing/progress lines from a still-running test.
FAILURE_MARKERS = re.compile(
    r"panic|assertion|fatal runtime error|stack overflow|overflowed its stack|abort|"
    r"\bsig(?:abrt|bus|fpe|ill|kill|segv|trap|term|quit|sys|xfsz|xcpu|pipe)\b|"
    r"\bsignal\b|segmentation fault|bus error|\berror:|\bfailed\b|"
    r"memory short|GPU memory budget|\bslots\b|truncated|\ufffd", re.IGNORECASE,
)


def pure_timeout(case, failures):
    if len(failures) != 1 or failures[0].tag != "failure" or failures[0].get("type") != TIMEOUT:
        return False
    # nextest 0.9.152 emits both stream elements (including empty stderr)
    # when failure output is stored. A plain timeout has no message or body.
    if any(len(case.findall(tag)) != 1 for tag in ("system-out", "system-err")):
        return False
    output = [element.get("message", "") for element in case.iter()]
    output.extend(case.itertext())
    return bool(case.findtext("system-out", "").strip()) and not FAILURE_MARKERS.search("\n".join(output))


class Result(NamedTuple):
    seconds: float  # the test's own time, without its waits for the Metal cache gate
    waited: float
    status: str
    start: float
    timed_out: bool


def read_waits(path, expected):
    """The waits for the Metal cache gate that tests recorded (leo_lock::test_gpu::record_wait), by test."""
    waits = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            wait = json.loads(line)
            key, start, end = (wait["binary"], wait["test"]), float(wait["start"]), float(wait["end"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{path}: malformed line: {line!r}") from None
        if key not in expected or not 0 < start <= end < float("inf"):
            raise ValueError(f"{path}: unknown test or bad times: {line!r}")
        waits.setdefault(key, []).append((start, end))
    return waits


def covered(intervals, start, end):
    """Seconds of [start, end] inside the union of the intervals: a test's children can wait at the same time."""
    total = 0
    for a, b in sorted(intervals):
        total += max(0, min(b, end) - max(a, start))
        start = max(start, b)
    return total


def read_run(path, expected, code, gated):
    if not expected:
        if code != 0:
            raise ValueError(f"unexpected nextest exit {code}: {path}")
        return {}
    results = {}
    waits = read_waits(path.with_name("metal-gate-waits"), expected) if gated else {}
    failed = False
    for case in ET.parse(path).iter("testcase"):
        key = case.attrib["classname"], case.attrib["name"]
        if case.find("skipped") is not None:
            if key in expected or case.find("failure") is not None or case.find("error") is not None:
                raise ValueError(f"{path}: unexpected skipped result: {key}")
            continue
        if key in results:
            raise ValueError(f"duplicate nextest result: {key}")
        wall = float(case.attrib["time"])
        if not 0 <= wall < float("inf"):
            raise ValueError(f"{path}: invalid test duration: {key}")
        start = datetime.fromisoformat(case.attrib["timestamp"]).timestamp()
        waited = covered(waits.get(key, []), start, start + wall)
        seconds = wall - waited
        failures = case.findall("failure") + case.findall("error")
        timed_out = any(f.get("type") == TIMEOUT for f in failures)
        status = "pass"
        if seconds > CEILING and not failures:
            # In a gated group nextest kills later, to leave room for the wait: this is the timeout.
            status, timed_out = (TIMEOUT, True) if gated else ("over 5 s", False)
        if failures:
            failed = True
            status = "failure"
            if MEMORY in "".join(case.itertext()):
                status = MEMORY
            elif pure_timeout(case, failures):
                status = TIMEOUT
        results[key] = Result(seconds, waited, status, start, timed_out)
    if results.keys() != expected:
        raise ValueError(f"{path}: missing {sorted(expected - results.keys())[:5]}, "
                         f"unexpected {sorted(results.keys() - expected)[:5]}")
    # Never turn a runner/infra error into a passing check, even with complete JUnit.
    if code != (100 if failed else 0):
        raise ValueError(f"unexpected nextest exit {code}: {path}")
    return results


def escaped(name):
    # Escape filterset delimiters as well as regex metacharacters.
    return re.escape(name).replace("/", r"\/")


def exact_filter(keys):
    return " or ".join(f"(binary_id(/^{escaped(b)}$/) and test(/^{escaped(t)}$/))" for b, t in sorted(keys))


def peer_keys(expected):
    model = sorted(k for k in expected if k[0] == "leo-model")  # lib only, not integration binaries
    return {key for i, key in enumerate(model) if i % 3 != 2}


def peer_filter(expected):
    # One alternation rather than hundreds of nested nextest filter expressions.
    names = "|".join(escaped(name) for _, name in sorted(peer_keys(expected)))
    return rf"(binary_id(/^leo\-model$/) and test(/^({names})$/))" if names else ""


def throttle(text):
    """The effective setting, not the schedule: exactly one quiet_status event."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate quiet status field")
        return obj

    try:
        row = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return "unknown"
    if (isinstance(row, dict) and type(row.get("schema")) is int
            and row["schema"] == 1 and row.get("event") == "quiet_status"):
        value = row.get("throttle")
        if isinstance(value, str) and re.fullmatch(r"none|[1-9][0-9]*", value):
            return value
    return "unknown"


def report(first, retried, cpu, lanes):
    final = {**first, **retried}
    print(f"nextest: {len(final)} distinct tests")
    # A peer timeout retries here. Never form a span across the two clocks.
    for group, times, path in lanes:
        if times:
            span = max(r.start + r.seconds + r.waited for r in times) - min(r.start for r in times)
            total = sum(r.seconds for r in times)
            extra = ""
            if group.startswith("GPU") and path.exists():
                slots, elapsed, low = path.read_text().split()
                low = "unknown" if low == "unknown" else f"{int(low) / 1e9:.2f} GB"
                extra = f", {slots} slots, holder {elapsed} s, lowest available {low}"
            print(f"  {group}: {len(times)} tests, span {span:.3f} s, sum {total:.3f} s{extra}")
    waits = [(r.waited, *key) for run in (first, retried) for key, r in run.items() if r.waited]
    if waits:
        longest, binary, name = max(waits)
        print(f"  waits for the Metal cache gate, not counted in the tests' own times below: {len(waits)} tests, "
              f"sum {sum(w[0] for w in waits):.3f} s, longest {longest:.3f} s  {binary} {name}")
    if retried:
        print("  timeout retried (first → retry):")
        for (binary, name), r in sorted(retried.items()):
            print(f"    {first[binary, name].seconds:.3f} → {r.seconds:.3f} s  {r.status}  {binary} {name}")
    print("  slowest 15 tests and all other failures:")
    for i, ((binary, name), r) in enumerate(sorted(final.items(), key=lambda item: -item[1].seconds)):
        if i < 15 or r.status != "pass":
            group = "CPU" if binary.partition("::")[0] in cpu else "GPU"
            waited = f"  (+{r.waited:.3f} s gate wait)" if r.waited else ""
            print(f"    {r.seconds:7.3f} s  {group}  {r.status}  {binary} {name}{waited}")
    return int(any(r.status != "pass" for r in final.values()))


def workspace(store):
    listing = json.loads((store / "check/list.json").read_text())
    expected = {(binary, name) for binary, suite in listing["rust-suites"].items()
                for name, case in suite["testcases"].items() if case["filter-match"]["status"] == "matches"}
    if not expected:
        raise ValueError("empty workspace test list")
    return expected


def reconcile(store, codes, cpu, share="off"):
    expected = workspace(store)
    cpu_keys = {key for key in expected if key[0].partition("::")[0] in cpu}
    gpu_keys = expected - cpu_keys
    reserved = set() if share == "off" else peer_keys(gpu_keys)
    if share not in ("off", "peer", "recovery") or (share != "off" and not reserved):
        raise ValueError(f"invalid GPU share: {share}")
    groups = [("check-cpu", cpu_keys, "CPU"), ("check", gpu_keys, "GPU")]
    initial = [(profile, keys - reserved, label) for profile, keys, label in groups]
    if reserved:
        initial.append(("check-peer/check", reserved, f"GPU {share}"))
    if len(codes) not in (len(initial), len(initial) + 2):
        raise ValueError(f"expected one exit per nextest runner, got {codes}")
    lanes = []

    def collect(profile, keys, label, code):
        path = store / profile
        results = read_run(path / "junit.xml", keys, code, label.startswith("GPU"))
        lanes.append((label, results.values(), path / "gpu-stats"))
        return results

    first = {}
    for group, code in zip(initial, codes):
        first.update(collect(*group, code))
    count = sum(r.timed_out for r in first.values())
    if count > LIMIT:
        print(f"check: host overloaded: {count} timeouts (limit {LIMIT}); no retries")
        return report(first, {}, cpu, lanes)
    timed_out = {k for k, r in first.items() if r.status == TIMEOUT}
    retried = {}
    if timed_out:
        if len(codes) == len(initial):
            for profile, keys, _ in groups:
                if keys & timed_out:
                    (store / profile / "retry-filter").write_text(exact_filter(keys & timed_out))
            print(f"check: retrying {len(timed_out)} timeout(s) once")
            return 0
        for (profile, keys, label), code in zip(groups, codes[len(initial):]):
            retried.update(collect(profile + "-retry", keys & timed_out, label + " retry", code))
    elif len(codes) != len(initial):
        raise ValueError("unexpected retry without timeouts")
    return report(first, retried, cpu, lanes)


if __name__ == "__main__":
    try:
        if sys.argv[1] == "--split":
            sys.stdout.write(peer_filter(workspace(Path(sys.argv[2]))))
        elif sys.argv[1] == "--throttle":
            print(throttle(sys.stdin.read()))
        else:
            store, cpu, share, *codes = sys.argv[1:]
            sys.exit(reconcile(Path(store), list(map(int, codes)), set(cpu.split()), share))
    except (OSError, KeyError, ValueError, ET.ParseError) as error:
        sys.exit(f"check: {error}")
