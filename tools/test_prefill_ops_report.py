#!/usr/bin/env python3
"""Tests of prefill-ops-report.py on synthetic runs with known answers. No GPU.
Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("prefill_ops_report", HERE / "prefill-ops-report.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def synthetic(path, pairs=8, broken=None, seed=3):
    """A run of known answers: 2 chunks × 12 layers, two stages a half of 1 ms, `slow` in the MoE of 2 ms and as much more
    per repeat; a spin of 0.3 ms and an idle gap of 0.2 ms after each half."""
    rng = random.Random(seed)
    names, trace, records = {}, [], []
    ident = lambda s: names.setdefault(s, len(names) + 1)
    clock = [1_000_000]
    layers = [dict(layer=i, ratio=0 if i < 2 else 2, kv_source=i == 2, index_source=i == 2, candidate_source=False, candidates=False, engram=i == 1) for i in range(12)]
    order = [(0, 0), (0, 1)] + [(c, h - 2 * c) for h in range(2, 24) for c in (0, 1)] + [(1, 22), (1, 23)]
    buffer = [0]

    def row(name, a, b, **kw):
        trace.append(dict(dict(name=name, start_ns=int(a), end_ns=int(b), id=0, bytes=0, aux=0), **kw))

    def one(arm):
        start = clock[0]
        t = start + 50_000
        drift = 1 + rng.gauss(0, 0.0002)
        for i, (chunk, half) in enumerate(order):
            buffer[0] += 1
            b, enc, host = buffer[0], 1, start + 1000 + i * 10
            stages = [("a", 1.0), ("b", 1.0)] if half % 2 == 0 else [("c", 1.0), ("slow", 2.0)]
            begin, count = t, 0
            for k, (stage, ms) in enumerate(stages):
                n = arms[arm]["repeat"][1] if arms[arm] and arms[arm]["repeat"] and arms[arm]["repeat"][0] == stage else 0
                if k and arms[arm] and arms[arm]["split"]:
                    row("gpu_compute_pass", begin, t, id=b, bytes=enc, aux=4)
                    enc, begin = enc + 1, t
                for r in range(n + 1):
                    extra = dict(repeat=r) if r else {}
                    kernel = "other" if broken == "census" and arm == "R2" and i == 5 else "k_" + stage
                    row("gpu_dispatch", host + k, host + k, id=b, bytes=enc, aux=int(k > 0 or r > 0), kernel=ident(kernel), grid=[8, 1, 1], tg=[8, 1, 1],
                        stage=ident(f"{chunk}/{half}/{stage}"), **extra)
                    t += ms * 1e6 * drift
                count += 1
            row("gpu_compute_pass", begin, t, id=b, bytes=enc, aux=4)
            row("gpu_commit", host + 5, host + 5, id=b, aux=count)
            buffer[0] += 1
            row("gpu_dispatch", host + 6, host + 6, id=buffer[0], bytes=1, aux=0, kernel=ident(tool.SPIN), grid=[1, 1, 1], tg=[1, 1, 1])
            row("gpu_compute_pass", t, t + 300_000, id=buffer[0], bytes=1, aux=4)
            t += 500_000
        clock[0] = int(t) + 1_000_000
        return [start, int(t)]

    plain = dict(split=False, serial=False, repeat=None)
    again = lambda stage, n=1: dict(plain, repeat=[stage, n])
    arms = {"R": plain, "R2": plain, "N": None, "S": dict(plain, split=True), "X1": again("slow"), "X2": again("slow", 2)}
    arms |= {f"+{s}": again(s) for s in ("a", "b", "c", "slow")}
    head = dict(event="probe_prefill-ops", rank=0)
    records.append(dict(head, kind="case", case="synthetic", cached=0, rows=128, tokens_sha256="0", layers=layers, arms=arms, known="slow", chunks=[[0, 64], [64, 64]]))
    array = lambda from_, class_, mb: {"from": from_, "class": class_, "shape": [1], "dtype": "BF16", "bytes": mb * 1e6}
    records.append(dict(head, kind="stages", chunk=0, half=1, stages=[
        dict(stage="c", reads=[array("0/0/a", "residual", 8), array("", "weights", 3)], writes=[array("", "intermediate", 5)], macs=2e9, experts=None),
        dict(stage="slow", reads=[array("0/1/c", "intermediate", 5)], writes=[array("", "intermediate", 1)], macs=0, experts=[3, 16])]))
    ok = dict(residuals=True, taps=True, cache=broken != "bytes", repeated=0, skipped={}, unmarked={"Contiguous": 4} if broken == "unmarked" else {})
    for pair in range(pairs):
        names_ = list(arms)
        rng.shuffle(names_)
        for r, seq in ((2 * pair, names_), (2 * pair + 1, names_[::-1])):
            for i, a in enumerate(seq):
                mark = len(trace)
                w = one(a)
                if a == "N":
                    del trace[mark:]
                records.append(dict(head, kind="pass", arm=a, round=r, index=i, wall_ms=(w[1] - w[0]) / 1e6, host_ms=1.0, window_ns=w, **ok))
    records.append(dict(head, kind="end", pairs=pairs, planned=pairs))
    out = Path(path) / "rank0"
    out.mkdir(parents=True)
    (out / "probe-prefill-ops.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    meta = lambda name, **kw: dict(dict(name=name, start_ns=1, end_ns=1, id=1, bytes=1, aux=0), **kw)
    lines = [meta("timeline_start", bytes=4000000, aux=65536), meta("timeline_pass_start"), *trace, *(meta("gpu_op_name", id=i, bytes=0, op=s) for s, i in names.items())]
    passes = sum(r["name"] == "gpu_compute_pass" for r in trace)
    if broken == "trace":
        lines.append(meta("timeline_overflow", aux=5))
    lines += [meta("timeline_pass_end", id=passes, bytes=0), meta("timeline_end", bytes=len(trace), aux=5 if broken == "trace" else 0)]
    (out / "native-timeline.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in lines))


def near(got, want, tol):
    assert abs(got - want) <= tol, (got, want)


def report(broken=None):
    with tempfile.TemporaryDirectory() as d:
        synthetic(d, broken=broken)
        r = tool.Report([d], 0)
        return r, r.result(census=True)


class PrefillOpsReport(unittest.TestCase):
    def test_known_answers(self):
        r, out = report()
        result = {g["gate"].split(" (")[0].split(":")[0]: g["result"] for g in r.gates}
        assert set(result.values()) == {"PASS", "listed"} and list(result.values()).count("listed") == 1, r.gates
        halves = 48
        g = halves * 2 + halves / 2  # ms: two stages of 1 ms a half, one of the MoE's of 2 ms
        tables = {t["title"].split(":")[0]: t for t in out["tables"]}
        passes = {p["arm"]: p for p in tables["Passes, ms"]["rows"]}
        near(passes["R"]["g"], g, 0.1)
        near(passes["R"]["spin"], halves * 0.3, 0.05)
        near(passes["R"]["idle"], halves * 0.2 + 0.05, 0.05)
        near(passes["X1"]["diff"]["mean"], halves, 0.2)
        near(passes["X2"]["diff"]["mean"], 2 * halves, 0.4)
        assert passes["N"]["g"] is None and passes["R"]["both"] == 0
        waits = {(w["arm"], w["what"]): w for w in tables["Exposed waits, ms a pass"]["rows"]}
        near(waits["R", "before a"]["ms"], (halves / 2 - 1) * 0.5, 0.05)
        near(sum(w["ms"] for (arm, _), w in waits.items() if arm == "R"), passes["R"]["spin"] + passes["R"]["idle"], 0.01)
        stages = {(s["stage"], s["type"], s["chunk"]): s for s in tables["Stages, one encoder each"]["rows"]}
        for column in ("shared", "alone", "envelope"):
            near(stages["slow", "ratio 2", "0"][column], 2, 0.01)
            near(stages["a", "window only, Engram", "1"][column], 1, 0.01)
        whole = {s["stage"]: s for s in tables["Stages"]["rows"]}
        near(whole["slow"]["shared"], halves, 0.1)
        near(whole["slow"]["0"], 2, 0.01)
        assert whole["slow"]["count"] == halves / 2 and set(whole["c"]) >= {"0", "2", "sources"} and "1" not in whole["c"], whole
        assert [(g["group"], round(g["share"])) for g in tables["Groups of stages"]["rows"]] == [("other", 100)]
        one = {row["arm"]: row for row in tables["Stages one at a time, ms"]["rows"]}
        near(one["+slow"]["g"]["mean"], halves, 0.2)
        near(one["+slow"]["each"]["mean"], 2, 0.01)
        near(one["+slow"]["shared"], halves, 0.1)
        near(one["+a"]["g"]["mean"], halves / 2, 0.1)
        assert one["X2"]["count"] == 2 * one["X1"]["count"] == halves
        note = tables["Stages one at a time, ms"]["note"]
        assert "4 arms of --each add 120." in note, note
        graph, passed, census = (t["rows"] for t in out["tables"][-3:])
        assert [(s["stage"], s["residual"], s["weights"], s["between"], s["unit"], s["experts"]) for s in graph] == [
            ("c", 8, 3, 0, "SIMD", None), ("slow", 0, 0, 5, "—", "3 of 16")], graph
        assert [(x["stage"], x["readers"], x["mb"]) for x in passed] == [("c", "slow", 5)], passed
        assert [(d["stage"], d["before"], d["commit"]) for d in census[:2]] == [("a", "new buffer", None), ("b", "barrier", "end of eval")]
        tool.ops.markdown(out)
        json.dumps(tool.ops.plain(out), allow_nan=False)

    def test_stages_side_by_side(self):
        # Two encoders of 4 ms, the second 3 ms after the first: 1 ms side by side.
        p = tool.Pass(dict(arm="S", round=0, wall_ms=7, window_ns=[0, 7_000_000]), dict(
            gpu_compute_pass=[dict(id=i, bytes=1, start_ns=i * 3_000_000, end_ns=i * 3_000_000 + 4_000_000) for i in (0, 1)],
            gpu_dispatch=[dict(id=i, bytes=1, kernel_name="k", stage_name=f"{i}/0/{'ab'[i]}", grid=[1], tg=[1], aux=0) for i in (0, 1)],
            gpu_commit=[], gpu_commit_reason=[]))
        ms, beside = p.stage_ms()
        assert dict(ms) == {(0, 0, "a"): [3.5, 3, 4], (1, 0, "b"): [3.5, 3, 4]} and beside[0, 0, "a"] == {(1, 0, "b"): 1}, (ms, beside)
        assert sum(x[0] for x in ms.values()) == p.split()[0] == 7 and p.side_by_side() == 1

    def test_a_broken_run_fails_its_gate(self):
        for broken, gate in (("bytes", "bytes of every pass"), ("census", "every half's dispatches as in R"), ("trace", "trace complete"),
                             ("unmarked", "every dispatch has a stage")):
            r, out = report(broken)
            assert [g["gate"] for g in r.gates if g["result"] == "FAIL"] == [gate], (broken, r.gates)
            if broken == "unmarked":  # The arms that have it, the reference too.
                assert [g["detail"] for g in r.gates if g["gate"] == gate] == ["Contiguous (4) in " + ", ".join(r.arms)], r.gates
            assert "nothing below is evidence" in tool.ops.markdown(out)


if __name__ == "__main__":
    unittest.main()
