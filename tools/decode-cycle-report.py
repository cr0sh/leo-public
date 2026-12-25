#!/usr/bin/env python3
"""Where a one-stream DSpark cycle's time goes, from one traced run (docs/ops.md, "Decode operator profile").

  tools/decode-cycle-report.py RUN_DIR [--json]
  tools/decode-cycle-report.py --self-test

RUN_DIR is a served run with LEO_TIMELINE=1 (better also LEO_TIMELINE_PASSES=1). Requests must have run alone.

The period of a cycle runs from its start to the next cycle's start in the same request. Every instant goes to exactly
one bucket, the first that applies:
  1. the GPU executes a buffer of the chain that ends at the next packet the host reads: the draft carried in from the
     previous cycle, the verify's layers, its head and sampling, or (once this cycle's packet is done) this draft;
  2. such a buffer only spins on a fence that a CPU-stream task (JACCL gather, Engram rows) has not set yet;
  3. the GPU executes other buffers only (this draft before the packet is done, index keys);
  4. the GPU is idle with a buffer committed: behind a CPU-stream task, or not started yet;
  5. the GPU is idle with nothing committed: by what the host does.
So the buckets add up to the period. What ran at the same time without deciding the bucket is listed apart as overlap
and never added. A buffer's span holds everything in it, also the TP sums' waits for the peer: those are in the sums'
table. Buffers are assigned to the chain by the evaluation they belong to, not by single dispatches.
"""
import argparse
import importlib.util
import json
import statistics
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path


def tool(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ops, profile, timeline = tool("decode-ops-report"), tool("decode-profile"), tool("timeline-report")

CHAIN = {"carried": "GPU: draft carried in from the previous cycle", "verify": "GPU: verify layers",
         "head": "GPU: head and sampling", "draft": "GPU: this cycle's draft, after its packet"}
CPU = {"jaccl_all_gather": "JACCL gather", "jaccl_all_sum": "JACCL sum", "engram_rows": "Engram rows", "engram_hash": "Engram hash"}
SPIN, OTHER = "GPU: spins on a CPU-stream task", "GPU: off the chain only"
BEHIND_CPU, QUEUED = "GPU idle: committed, behind a CPU-stream task", "GPU idle: committed, not started"
NATIVE = {"gpu_command_buffer", "gpu_commit", "gpu_commit_reason", "gpu_dispatch", "gpu_barrier", "gpu_encoder_end",
          "gpu_compute_pass", "gpu_fence_wait", "gpu_event_signal", "cpu_fence_set", "host_phase", *CPU, *timeline.TRANSPORT}


def partition(start, end, spans, first=None):
    """({bucket: ns}, {overlap: ns}) of [start, end] from (kind, label, start, end) spans.

    Kinds, in the order that decides: chain, spin, other, wait, queued (with cpu: behind it), host. cpu alone never
    decides. Within one kind the labels' order in `first` does.
    """
    cuts = defaultdict(list)
    for kind, label, a, b in spans:
        a, b = max(a, start), min(b, end)
        if a < b:
            cuts[a].append((1, kind, label))
            cuts[b].append((-1, kind, label))
    order = {label: i for i, label in enumerate(first or CHAIN.values())}
    active, buckets, overlap, now = Counter(), Counter(), Counter(), start
    for t in sorted({*cuts, end}):
        on = {k for k, n in active.items() if n}
        by = {kind: sorted((label for k, label in on if k == kind), key=lambda x: (order.get(x, 0), x)) for kind, _ in on}
        named = next((k for k in ("chain", "spin", "other", "wait") if k in by), None)
        if named:
            chosen = (named, by[named][0])
            bucket = chosen[1]
        elif "queued" in by:
            chosen, bucket = ("queued", QUEUED), BEHIND_CPU if "cpu" in by else QUEUED
        elif "host" in by:
            chosen = ("host", by["host"][0])
            bucket = f"GPU idle: {chosen[1]}"
        else:
            chosen, bucket = None, "unclassified"
        if t > now:
            buckets[bucket] += t - now
            for kind, label in on:
                if (kind, label) != chosen and kind not in ("queued", "wait"):
                    overlap[label if kind != "chain" else label + " (second buffer)"] += t - now
        for sign, kind, label in cuts.get(t, ()):
            active[kind, label] += sign
        now = t
    return buckets, overlap


def served_cycles(run, rank):
    """[(request, index, start, end of the step, next start or None, (depth, R, draft rows))], without activations."""
    path = Path(run) / f"rank{rank}" / "serve-timeline.jsonl"
    rows = sorted(ops.jsonl(path), key=lambda e: e["start_ns"])
    if any(e["name"] == "serve_apply_spec" for e in rows):
        raise ValueError(f"{path}: batched cycles; this report takes one stream alone")
    applies = [e for e in rows if e["name"] == "serve_apply_decode"]
    steps = [e for e in rows if e["name"] == "serve_spec_cycle"]
    logs = {r["id"]: r["trace"] for r in profile.requests(Path(run) / f"rank{rank}" / "log")[0]}
    requests, starts = defaultdict(list), [e["start_ns"] for e in steps]
    for a in applies:
        i = bisect_left(starts, a["start_ns"])
        if i < len(steps) and steps[i]["end_ns"] <= a["end_ns"]:
            requests[a.get("request_id")].append(steps[i])
    out = []
    for request, mine in requests.items():
        trace = logs.get(request)
        mine = mine[1:]  # the step that emits the prefill's token and queues the first draft: no verify, no record
        if trace is None or len(trace) != len(mine):
            raise ValueError(f"{path}: request {request}: {len(mine)} cycles traced, {len(trace or [])} in the log")
        for i, (e, t) in enumerate(zip(mine, trace)):
            if abs((e["end_ns"] - e["start_ns"]) / 1e6 - t[3]) > 1 or t[5] != 1:
                raise ValueError(f"{path}: request {request}, cycle {i}: the log has another cycle, or it was not alone")
            after = mine[i + 1]["start_ns"] if i + 1 < len(mine) else None
            out.append((request, i, e["start_ns"], e["end_ns"], after, (t[0], t[1], t[7])))
    return out


class Cycle:
    """The rows encoded by one step, and which of its buffers are which part."""

    def __init__(self, info, rows, spans):
        self.request, self.index, self.start, self.end, self.next, self.cls = info
        self.rows = rows
        self.phases = [(e["op"].replace("serve_spec_model_", ""), e["start_ns"], e["end_ns"]) for e in rows if e["name"] == "host_phase"]
        self.read_end = next((b for name, _, b in self.phases if name == "read"), self.end)
        commits = [e for e in rows if e["name"] == "gpu_commit"]
        self.committed = {e["id"]: e["end_ns"] for e in commits}
        signals = {e["id"] for e in rows if e["name"] == "gpu_event_signal"}
        fences = {e["id"] for e in rows if e["name"] == "gpu_fence_wait"}
        # An evaluation's buffers end with the one that signals its event.
        evals = [[]]
        for e in commits:
            evals[-1].append(e["id"])
            if e["id"] in signals:
                evals.append([])
        # The packet's evaluation: the last one holding a CPU gather that was done when the host read returned.
        self.part, self.packet, head = {}, None, None
        for n, ids in enumerate(evals):
            ends = [spans[i][1] for i in ids if i in spans]
            if ends and fences & set(ids) and max(ends) <= self.read_end + 50_000:
                head, self.packet = n, max(ends)
        for n, ids in enumerate(evals):
            what = None if head is None else "verify" if n < head else "head" if n == head else "draft" if fences & set(ids) else "other"
            self.part.update({i: what for i in ids})


def cycles_of(run, rank, infos=None, native=None, kind=Cycle):
    """(cycles, spans of the GPU buffers, CPU-stream rows, fence spins) of one rank. The batched report gives its own
    ticks, rows and class of cycle."""
    native = ops.native(run, rank, NATIVE) if native is None else native
    infos = sorted(served_cycles(run, rank) if infos is None else infos, key=lambda c: c[2])
    if not infos:
        raise ValueError(f"{run}: rank {rank} traced no cycles")
    spans = {e["id"]: (e["start_ns"], e["end_ns"]) for e in native if e["name"] == "gpu_command_buffer" and e["end_ns"] > e["start_ns"]}
    encoded = [e for e in native if e["name"] != "gpu_command_buffer" and e["name"] not in CPU]
    times = [e["start_ns"] for e in encoded]
    out = []
    for info in infos:
        a, b = (bisect_left(times, t) for t in (info[2], info[4] or info[3]))
        out.append(kind(info, encoded[a:b], spans))
    passes = {(e["id"], e["bytes"]): (e["start_ns"], e["end_ns"]) for e in native if e["name"] == "gpu_compute_pass"}
    sets, ended, spins = defaultdict(list), Counter(), defaultdict(list)
    for e in native:
        if e["name"] == "cpu_fence_set":
            sets[e["id"]].append((e["start_ns"], e["bytes"]))
    for e in native:
        if e["name"] == "gpu_encoder_end":
            ended[e["id"]] += 1
        elif e["name"] == "gpu_fence_wait" and (e["id"], ended[e["id"]] + 1) in passes:
            a, b = passes[e["id"], ended[e["id"]] + 1]
            done = next((t for t, value in sets[e["aux"]] if t >= e["start_ns"] and value >= e["bytes"]), None)
            if done and a < done <= b + 50_000:  # later: the fence's address was reused, and this wait never spun
                spins[e["id"]].append((a, min(done, b)))
    return out, spans, [e for e in native if e["name"] in CPU], spins


def classify(cycle, before, spans, cpu, spins):
    """The (kind, label, start, end) spans of one period; None when its packet or the previous one is unknown."""
    if cycle.packet is None or before is None or before.packet is None:
        return None
    out = []
    for c in (before, cycle):
        for i, part in c.part.items():
            if i not in spans:
                continue
            a, b = spans[i]
            pieces, at = [], a
            for x, y in sorted(spins.get(i, ())):
                pieces += [(at, x, False), (x, y, True)]
                at = max(at, y)
            for x, y, spin in pieces + [(at, b, False)]:
                if c is before and part == "draft":
                    part_spans = [("carried", x, y)]
                elif part == "draft":  # off the chain until the packet the host waits for is done
                    part_spans = [(None, x, min(y, c.packet)), ("draft", max(x, c.packet), y)]
                else:
                    part_spans = [(part if part in CHAIN else None, x, y)]
                for name, p, q in part_spans:
                    if p < q:
                        out.append(("other", OTHER, p, q) if name is None else ("spin", SPIN, p, q) if spin else ("chain", CHAIN[name], p, q))
            out.append(("queued", QUEUED, c.committed[i], a))
    out += [("cpu", CPU[e["name"]], e["start_ns"], e["end_ns"]) for e in cpu if e["end_ns"] > cycle.start and e["start_ns"] < cycle.next]
    phases = cycle.phases
    if not phases:
        last = max(cycle.committed.values())
        phases = [("builds and encodes", cycle.start, last), ("read and after", last, cycle.end)]
    out += [("host", f"host, {name}", a, b) for name, a, b in phases]
    return out + [("host", "engine between steps", cycle.end, cycle.next)]


def counts(cycle):
    c = Counter(e["name"] for e in cycle.rows)
    why = Counter(e["aux"] for e in cycle.rows if e["name"] == "gpu_commit_reason")
    out = {"command buffers committed": c["gpu_commit"],
           "of them empty": sum(e["name"] == "gpu_commit" and not e["aux"] for e in cycle.rows), "encoders": c["gpu_encoder_end"]}
    if c["gpu_dispatch"]:
        out.update({"by the ops limit": why[1] + why[3], "by the element limit": why[2] + why[3], "dispatches": c["gpu_dispatch"],
                    "automatic barriers": sum(e["aux"] for e in cycle.rows if e["name"] == "gpu_dispatch"),
                    "explicit barriers": c["gpu_barrier"]})
    return dict(out, **{"TP sums": len(sums(cycle))})


def sums(cycle):
    """[(the kernel encoded before it or None, [message sequence numbers])] of the step's TpAllSum launches, in encode
    order. A launch encodes its messages on link 0, then those on link 1 (ids from 2^32), each with that link's count."""
    out, left, last = [], 0, None
    for e in cycle.rows:
        if e["name"] == "gpu_dispatch":
            if "tpc_" not in e["op"]:
                last = e["op"]
        elif e["name"] == "tpc_encode":
            if not left:
                left = e["aux"]
                if not (out and e["id"] >> 32 and not out[-1][1][-1] >> 32):
                    out.append((last, []))
            out[-1][1].append(e["id"])
            left -= 1
    return out


def transport(cycles, native, by_link=False):
    """{class: {producer: [per sum: (rank 0 wait, rank 1 wait, skew, flight, uncertainty) ns]}} from both ranks' rows.
    by_link: a sum's messages on each link apart, under (producer, link)."""
    index = [timeline.transport_index(rows) for rows in native]
    out = defaultdict(lambda: defaultdict(list))
    for cycle in cycles:
        mine = sums(cycle)
        seqs = [s for _, ids in mine for s in ids]
        if not all((s, name) in ix for s in seqs for name in timeline.TRANSPORT for ix in index) or not seqs:
            continue
        rows = [[ix[s, name] for s in seqs for name in ("tpc_post", "tpc_recv_cqe")] for ix in index]
        try:
            lo, hi = timeline.alignment(*rows)[0]
        except ValueError:
            continue
        offset = (lo + hi) / 2
        if by_link:
            mine = [((producer, link), of) for producer, ids in mine for link in (0, 1) if (of := [s for s in ids if s >> 32 == link])]
        for producer, ids in mine:
            at = lambda r, name, field: [index[r][s, name][field] for s in ids]
            rung = [max(at(r, "tpc_doorbell", "start_ns")) for r in (0, 1)]
            wait = [max(at(r, "tpc_recv_cqe", "end_ns")) - rung[r] for r in (0, 1)]
            # Averaged over the two directions, the clock offset cancels.
            flight = [a - b for r in (0, 1) for a, b in zip(at(1 - r, "tpc_recv_cqe", "end_ns"), at(r, "tpc_post", "start_ns"))]
            out[cycle.cls][producer].append((*wait, rung[1] + offset - rung[0], statistics.fmean(flight), (hi - lo) / 2))
    return out


def report(run):
    ranks = (0, 1)
    done, left_out, by_class = {}, Counter(), defaultdict(lambda: defaultdict(list))
    for r in ranks:
        cycles, spans, cpu, spins = cycles_of(run, r)
        done[r] = cycles
        known = {(c.request, c.index): c for c in cycles}
        for c in cycles:
            if c.index == 0 or c.next is None:
                left_out["first or last of its request"] += r == 0
                continue
            parts = classify(c, known.get((c.request, c.index - 1)), spans, cpu, spins)
            if parts is None:
                left_out[f"rank {r}: no packet found"] += 1
                continue
            buckets, overlap = partition(c.start, c.next, parts)
            assert sum(buckets.values()) == c.next - c.start
            layers = ops.layer_times([e for e in c.rows if e["name"] == "gpu_dispatch"], spans)
            by_class[c.cls][r].append((c.next - c.start, buckets, overlap, counts(c), layers))
    if [c.cls for c in done[0]] != [c.cls for c in done[1]]:
        raise ValueError(f"{run}: the ranks ran different cycles")
    native = [ops.native(run, r, set(timeline.TRANSPORT)) for r in ranks]
    transports = transport([c for c in done[0] if c.index and c.next], native)
    ms = lambda x: ops.num(x, 3)
    tables, total = [], sum(p for v in by_class.values() for p, *_ in v[0])
    for k, data in sorted(by_class.items(), key=lambda kv: -sum(p for p, *_ in kv[1][0])):
        name = f"depth {k[0]}, R = {k[1]}, {k[2]} draft rows"
        periods = {r: [p for p, *_ in data[r]] for r in ranks}

        def means(which, scale=1e6):
            rows = {}
            for r in ranks:
                for one in data[r]:
                    for label, value in one[which].items():
                        rows.setdefault(label, dict(r0=0.0, r1=0.0))[f"r{r}"] += value / scale / len(data[r])
            return rows

        period = {f"r{r}": statistics.fmean(periods[r]) / 1e6 if periods[r] else None for r in ranks}
        rows = [dict(v, what=label, share=v["r0"] / period["r0"] if period["r0"] else None,
                     tag="inference" if label in (SPIN, BEHIND_CPU) else "direct") for label, v in means(1).items()]
        first = {label: i for i, label in enumerate([*CHAIN.values(), SPIN, OTHER, BEHIND_CPU, QUEUED])}
        rows.sort(key=lambda x: (first.get(x["what"], len(first)), -x["r0"]))
        rows.append(dict(period, what="**period**", share=1.0, tag="direct"))
        cols = [(f"r{r}", f"rank {r} ms", ms) for r in ranks]
        n = " / ".join(str(len(data[r])) for r in ranks)
        tables.append(ops.table(f"{name}: the period", [("what", "Bucket", str), *cols, ("share", "share", lambda x: f"{x:.1%}")], rows,
                                f"Means over {n} cycles; {sum(periods[0]) / total:.1%} of the traced time. The buckets are "
                                "exclusive and sum to the period."))
        rows = [dict(v, what=label, tag="inference" if label == SPIN else "direct")
                for label, v in sorted(means(2).items(), key=lambda kv: -max(kv[1].values()))]
        tables.append(ops.table(f"{name}: overlapped, not in the sum", [("what", "Ran at the same time", str), *cols], rows))
        rows = [dict(v, what=label, tag="direct") for label, v in means(3, 1).items()]
        tables.append(ops.table(f"{name}: counts per cycle", [("what", "", str), *((c, h.replace(" ms", ""), ops.num) for c, h, _ in cols)], rows))
        tables.append(ops.layer_table(f"{name}: GPU time by layer", [("served", [[x[4] for x in data[r] if x[4]] for r in ranks])]))
        rows = []
        for producer, xs in transports.get(k, {}).items():
            med = [statistics.median(col) / 1e3 for col in zip(*xs)]
            rows.append(dict(producer=producer or "unknown (no gpu_dispatch rows)", n=len(xs), wait0=med[0], wait1=med[1], skew=med[2],
                             absskew=statistics.median(abs(x[2]) for x in xs) / 1e3, flight=med[3], sure=med[4], tag="inference"))
        tables.append(ops.table(f"{name}: TP sums (E)", [
            ("producer", "After", str), ("n", "sums", str), ("wait0", "rank 0 wait µs", ops.num), ("wait1", "rank 1 wait µs", ops.num),
            ("skew", "rank 1 − rank 0 ready µs", ops.num), ("absskew", "distance µs", ops.num), ("flight", "post to peer's reap µs", ops.num),
            ("sure", "clock ± µs", ops.num)], rows,
            "Medians. Ready: the proxy saw the last doorbell of the rank's own frames. Wait: from there until it reaped the "
            "peer's last message, an observation by the proxy, not the arrival, and not GPU time."))
    notes = [f"Run `{Path(run).name}`. " + ("; ".join(f"{n} cycles left out ({why})" for why, n in left_out.items()) or "No cycle left out") + "."]
    if not any(e["name"] == "gpu_compute_pass" for c in done[0] for e in c.rows):
        notes.append("No compute-pass rows: spins on CPU-stream tasks are inside the GPU buckets.")
    if not any(c.phases for c in done[0]):
        notes.append("No host phases in this trace: the host's part is split at its last commit only.")
    return dict(report="cycle", title="The decode cycle's period", run=str(run), notes=notes + ["Traced: not production times."], tables=tables)


def self_test():
    chain, spin, queued = (lambda name, a, b: ("chain", CHAIN[name], a, b)), (lambda a, b: ("spin", SPIN, a, b)), (lambda a, b: ("queued", QUEUED, a, b))
    # Overlap: the draft and the gather run beside the head and count once, for the head.
    buckets, overlap = partition(0, 100, [chain("verify", -5, 60), chain("head", 60, 90), ("other", OTHER, 70, 95), ("cpu", "JACCL gather", 80, 85),
                                          ("host", "host, verify", 0, 100)])
    assert buckets == {CHAIN["verify"]: 60, CHAIN["head"]: 30, OTHER: 5, "GPU idle: host, verify": 5}, buckets
    assert overlap == {OTHER: 20, "JACCL gather": 5, "host, verify": 95}, overlap
    # Starved: each buffer ends before the host commits the next; a committed one waits for the CPU stream, then to start.
    buckets, _ = partition(0, 100, [chain("verify", 0, 20), chain("verify", 40, 50), queued(35, 40), queued(50, 80), spin(80, 90),
                                    ("cpu", "Engram rows", 55, 70), ("host", "host, verify", 0, 50)])
    assert buckets == {CHAIN["verify"]: 30, "GPU idle: host, verify": 15, QUEUED: 5 + 5 + 10, BEHIND_CPU: 15, SPIN: 10, "unclassified": 10}, buckets
    assert sum(buckets.values()) == 100
    print("self-test ok")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rep = report(a.run)
    print(json.dumps(ops.plain(rep), ensure_ascii=False) if a.json else ops.markdown(rep), end="\n" if a.json else "")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as e:
        sys.exit(f"decode-cycle-report: {e}")
