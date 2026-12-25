#!/usr/bin/env python3
"""Tests of the deep replay cohort (tools/prefix-subblock-cohort.py --deep) and its report
(tools/prefix-subblock-probe-report.py deep, deep-compare) on synthetic records. No model, tokenizer, ranks or GPU.
Run: python3 -m unittest discover -s tools -p 'test_*.py'"""
import copy
import hashlib
import importlib.util
import json
import os
import struct
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))


def tool(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), os.path.join(HERE, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cohort = tool("prefix-subblock-cohort")
report = tool("prefix-subblock-probe-report")
SHARDS = 9


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def record(rank, row, suffix, window, gain):
    """The record of one case whose hit scores every token `gain` nats above cold."""
    p = row["prefixes"][0]
    short = window < p and window >= 3 * 4096 and (p - window) % 4096 == 0
    side = {"tokens": [5, 6], "cold_lp_bits": [bits(-1.0)] * 2, "hit_lp_bits": [bits(-1.0 + gain)] * 2}
    return {"kind": "replay", "rank": rank, "id": row["id"], "P": p, "suffix_len": suffix, "replay_window": window,
            "plan": "grid", "lookback": min(window, p), "cuts": report.grid_cuts(p, suffix, min(window, p)),
            "short_span": short, "short_span_proven": True if short and suffix in row["proof_suffixes"] else None,
            "full_span_exact": None, "max_tokens": cohort.DEEP_TOKENS,
            "ranks_identical": True, "dspark_ranks_identical": True,
            "dspark_tokens": 9, "first_step_rel_l2": 0.01, "from_cold": side, "from_hit": copy.deepcopy(side),
            "cold_sha256": {"cache": "c", "taps": "t"}, "hit_sha256": {"cache": "h", "taps": "u"}}


def hit(r):
    """`r` as a build that cuts from the hit records it."""
    r.update(plan="hit", cuts=report.hit_cuts(r["P"], r["suffix_len"], r["lookback"]))
    return r


class Cohort(unittest.TestCase):
    def test_the_plan_is_balanced(self):
        rows = cohort.deep_plan()
        self.assertEqual(len({r["id"] for r in rows}), 16)
        cells, offsets = set(), {}
        for r in rows:
            (p,), depth = r["prefixes"], r["depth"]
            self.assertTrue(p % 128 == 0 and p % 4096 != 0 and 0 <= p - cohort.DEPTHS[depth] < 4096)
            offsets.setdefault(p % 4096, set()).add((depth, r["set"]))
            for s in r["suffixes"]:
                cells.add((depth, r["set"], min(cohort.SUFFIX_LENGTHS, key=lambda n: abs(n - s))))
            self.assertEqual(r["windows"][0], 128)
            self.assertEqual((p - r["windows"][1]) % 4096, 0)
            self.assertEqual(r["windows"][1], 3 * 4096 + p % 4096)
        self.assertEqual(len(cells), 2 * 2 * 5)
        self.assertTrue(len(offsets) == 8 and all(len({k for _, k in x}) == len({d for d, _ in x}) == 2
                                                  for x in offsets.values()))
        self.assertLessEqual({67584, 129024}, {r["prefixes"][0] for r in rows})
        shards = [[r for r in rows if r["shard"] == shard] for shard in range(SHARDS)]
        self.assertEqual(sum(map(len, shards)), 16)
        # the prompts that also replay the whole prefix are alone in their shard, one per depth
        self.assertEqual([[(r["depth"], r["proof_suffixes"]) for r in s] for s in shards[:2]],
                         [[(65536, [5000])], [(129024, [5000])]])
        for mine in shards[2:]:
            self.assertEqual(({r["depth"] for r in mine}, {r["set"] for r in mine}), ({65536, 129024}, {"prose", "code"}))
            self.assertFalse(any(r["proof_suffixes"] for r in mine))


class Report(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.rows = cohort.deep_plan()
        files = {}
        for shard in range(SHARDS):
            blob = "".join(json.dumps(r) + "\n" for r in self.rows if r["shard"] == shard).encode()
            name = "deep-shard-%d.jsonl" % shard
            with open(os.path.join(self.dir, name), "wb") as f:
                f.write(blob)
            files[name] = {"sha256": hashlib.sha256(blob).hexdigest()}
        self.manifest = os.path.join(self.dir, "deep-manifest.json")
        with open(self.manifest, "w") as f:
            json.dump({"files": files, "suffix_lengths": cohort.SUFFIX_LENGTHS, "max_tokens": cohort.DEEP_TOKENS}, f)

    def records(self, name, rank, gain=lambda row, window: 0.001, change=lambda r: r):
        """One records file per shard, `change` applied to every record (None drops it)."""
        paths = []
        for shard in range(SHARDS):
            rs = [record(rank, row, s, w, gain(row, w)) for row in self.rows if row["shard"] == shard
                  for s in row["suffixes"] for w in row["windows"]]
            paths.append(os.path.join(self.dir, "%s-%d.jsonl" % (name, shard)))
            with open(paths[-1], "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in map(change, rs) if r is not None)
        return paths

    def deep(self, change0=lambda r: r, change1=None, **kw):
        fails, out = report.deep(self.manifest, self.records("rank0", 0, change=change0, **kw),
                                 self.records("rank1", 1, change=change1 or change0, **kw)[::-1])
        return fails, "\n".join(out)

    def test_passes_and_names_the_spans(self):
        fails, out = self.deep()
        self.assertEqual(fails, [])
        self.assertIn("| full span (gate) | 20 | 14 | -0.00100 |", out)
        self.assertIn("proven here against the whole prefix", out)
        self.assertIn("proven at this depth by code-129024-128", out)
        self.assertEqual(out.count("| the window |"), 32)

    def test_the_gate_holds_the_full_span_only(self):
        self.assertEqual(self.deep(gain=lambda _, w: 0.04 if w == 128 else 0.0)[0], [])
        fails, _ = self.deep(gain=lambda _, w: 0.006 if w > 128 else 0.0)
        self.assertEqual(len(fails), 1)
        self.assertIn("full span: |dNLL| 0.00600", fails[0])

    def test_a_short_span_needs_a_proof_at_its_depth(self):
        def unproven(r):
            if r["P"] > 100000:
                r["short_span_proven"] = None
            return r
        fails, out = self.deep(unproven)
        self.assertEqual(sum("without a proof at depth 129024" in f for f in fails), 16)
        self.assertFalse(any("at depth 65536" in f for f in fails))
        self.assertIn("NOT PROVEN", out)
        self.assertIn("| full span (gate) | 10 | 7 |", out)

    def test_the_whole_prefix_needs_no_proof(self):
        def whole(r):
            if r["short_span"]:
                r.update(short_span=False, short_span_proven=None, lookback=r["P"],
                         cuts=report.grid_cuts(r["P"], r["suffix_len"], r["P"]))
            return r
        # Not this cohort's lookback, so the records are refused, but none for a missing proof.
        self.assertFalse(any("without a proof" in f for f in self.deep(whole)[0]))

    def test_refuses_missing_cases_other_cuts_and_rank_differences(self):
        def drop(r):
            return None if r["id"] == "prose-65536-1024" and r["replay_window"] == 128 else r
        self.assertTrue(any("2 missing" in f for f in self.deep(drop)[0]))

        def merged(r):
            r["cuts"] = [r["cuts"][0] + r["cuts"][1], *r["cuts"][2:]]
            return r
        self.assertTrue(any("not the grid plan's" in f for f in self.deep(merged)[0]))

        def shorter(r):
            r["max_tokens"] = 128
            return r
        self.assertEqual(sum("[128] tokens per direction" in f for f in self.deep(shorter)[0]), 2)

        def other(r):
            r["dspark_tokens"] += 1
            return r
        self.assertEqual(sum("ranks' records differ" in f for f in self.deep(change1=other)[0]), 64)
        with open(os.path.join(self.dir, "deep-shard-3.jsonl"), "a") as f:
            f.write("\n")
        with self.assertRaises(SystemExit):
            self.deep()

    def test_grid_cuts(self):
        self.assertEqual(report.grid_cuts(129024, 8192, 128), [128, 2048, 4096, 2048])
        self.assertEqual(report.grid_cuts(67584, 5000, 14336), [4096, 4096, 4096, 2048, 2048, 2952])
        self.assertEqual(report.grid_cuts(4096, 0, 4096), [4096])

    def test_hit_cuts(self):
        self.assertEqual(report.hit_cuts(129024, 8192, 128), [4224, 4096])
        self.assertEqual(report.hit_cuts(67584, 5000, 14336), [4096, 4096, 4096, 1920, 4224, 904])
        self.assertEqual(report.hit_cuts(65664, 4096, 128), [4224])

        fails, out = self.deep(hit)
        self.assertEqual(fails, [])
        self.assertIn("  40 cases serving cuts from the hit, run on the hit plan", out)
        self.assertIn("  24 cases serving cuts on the grid, run on the hit plan", out)
        # the grid's cuts under the other plan's name, an unknown plan, and the gate's cases on both plans
        self.assertEqual(sum("not the hit plan's" in f for f in self.deep(lambda r: {**r, "plan": "hit"})[0]), 64)
        self.assertEqual(sum("not the other plan's" in f for f in self.deep(lambda r: {**r, "plan": "other"})[0]), 64)
        mixed = self.deep(lambda r: hit(r) if r["P"] > 100000 else r)[0]
        self.assertEqual(mixed, ["the cases cut from the hit ran on several plans: grid, hit"])

    def test_the_rule(self):
        block = 4096
        for prefix, suffix, want in ((65664, 2 * block, True), (129024, 5000, True), (129024, 3 * block + 2049, True),
                                     (65664, block, False), (129024, 2 * block + 2048, False), (129024, 3 * block, False),
                                     (65664, block - 1, False), (65536, 4 * block, False), (65408, 4 * block, False),
                                     (65665, 4 * block, False), (0, 10 * block, False)):
            self.assertEqual(report.hit_rule(prefix, suffix), want, (prefix, suffix))
        # a last chunk needs a row per 512 tokens of the context
        for prefix, last, want in ((65664, 137, True), (65664, 136, False), (126720, 256, True), (127232, 257, False),
                                   (911616, 1792, True), (912128, 1793, False)):
            self.assertEqual(report.hit_rule(prefix, block + last), want, (prefix, last))
        # an even number of chunks counted from the hit, always fewer than on the grid
        for prefix in (65664, 67584, 129024, 130944):
            for suffix in range(block, 6 * block, 127):
                hits = report.hit_cuts(prefix, suffix, 128)
                fits = hits[-1] >= block or hits[-1] * 512 >= prefix + suffix
                self.assertEqual(report.hit_rule(prefix, suffix), fits and len(hits) % 2 == 0)
                self.assertGreater(len(report.grid_cuts(prefix, suffix, 128)), len(hits))

    def test_a_case_kept_on_the_grid_never_counts(self):
        kept = {(r["prefixes"][0], s) for r in self.rows for s in r["suffixes"] if not report.hit_rule(r["prefixes"][0], s)}
        self.assertEqual({min(cohort.SUFFIX_LENGTHS, key=lambda n: abs(n - s)) for _, s in kept}, {10240, 12288})
        self.assertEqual(sum((r["prefixes"][0], s) in kept for r in self.rows for s in r["suffixes"]), 12)

        def is_kept(r):
            return (r["P"], r["suffix_len"]) in kept
        # as serving runs them, and as a build that cuts every case from the hit
        for run in (lambda r: r if is_kept(r) else hit(r), hit):
            fails, out = self.deep(run)
            self.assertEqual(fails, [])
            self.assertIn("| full span (gate) | 20 |", out)
            self.assertIn("| full span, kept on the grid (not in the gate) | 12 |", out)
            self.assertIn("| P near 65536, code | 1 | 2 | 0 | 0 | 2 |", out)

        def kept_off(r):
            r = hit(r)
            if is_kept(r):
                for side in ("from_cold", "from_hit"):
                    r[side]["hit_lp_bits"] = [bits(-9.0)] * 2
            return r
        self.assertEqual(self.deep(kept_off)[0], [])
        # the same records fail once those cases are cut from the hit
        with mock.patch.object(report, "hit_rule", lambda prefix, suffix: True):
            self.assertTrue(any("full span: |dNLL|" in f for f in self.deep(kept_off)[0]))

    def test_compare_pairs_the_prompts_and_checks_the_cold_side(self):
        base = self.records("base", 0)
        new = self.records("new", 0, gain=lambda row, w: 0.003 if w > 128 else 0.001, change=hit)
        fails, out = report.deep_compare(self.manifest, base, new)
        self.assertEqual(fails, [])
        text = "\n".join(out)
        self.assertIn("full span: new minus base -0.00200 nats per token, 95% CI [-0.00200, -0.00200]", text)
        self.assertIn("lookback 128: new minus base +0.00000", text)
        self.assertEqual(text.count("| code-65536-640 |"), 2)
        self.assertIn("hit side: 0 cases with equal cuts, 0 of them differ", text)
        # one plan twice: the hits must be equal too
        self.assertEqual(report.deep_compare(self.manifest, base, base)[0], [])
        fails, _ = report.deep_compare(self.manifest, base, self.records("same", 0, gain=lambda row, w: 0.002))
        self.assertEqual(sum("equal cuts, but the hit side differs" in f for f in fails), 64)

        def other(r):
            r["from_cold"]["cold_lp_bits"][1] += 1
            return r
        fails, _ = report.deep_compare(self.manifest, base, self.records("other", 0, change=other))
        self.assertEqual(sum("the cold side differs" in f for f in fails), 64)


if __name__ == "__main__":
    unittest.main()
