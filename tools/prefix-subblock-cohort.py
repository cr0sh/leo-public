#!/usr/bin/env python3
"""The replay cohorts of the sub-block prefix-reuse exactness phase (input of `leo-rank probe prefill --parts replay
--replay-jsonl`): real text, exact token ids, deterministic.

  uv run --with 'tokenizers<1' tools/prefix-subblock-cohort.py CORPUS_DIR OUT_DIR [--tokenizer FILE] [--prompts 48]
  uv run --with 'tokenizers<1' tools/prefix-subblock-cohort.py CORPUS_DIR OUT_DIR --deep Python-3.12.11.tar.xz

CORPUS_DIR holds plain-text books (the PG-19 test split: one `<number>.txt` per book, from
https://storage.googleapis.com/deepmind-gutenberg/test/<number>.txt; the split list is at
https://huggingface.co/datasets/deepmind/pg19/raw/4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b/data/test_files.txt). Books are
taken in the order of the sha256 of their name, a 6.3K-token excerpt from token 8192 of each. The tokenizer defaults to
<data>/models/flash-1017/tokenizer.json. Writes:

  OUT_DIR/cohort-offgrid.jsonl   N prompts, one restored prefix P each (cycling through the 10 values below) with one suffix
                                 each (cycling through 0, 1, 2, 31, 64, 256 in a shifted order so the pairs differ), and
                                 the lookbacks 128 and 8192 (full span: exact against cold when the suffix is empty).
  OUT_DIR/cohort-grid.jsonl      8 prompts at the block-grid P = 4096 with suffixes 0, 1, 64, 256 and lookbacks 128 and 4096
                                 (the on-grid control: base and new builds must produce the same records).
  OUT_DIR/cohort-manifest.json   the sha256 of each file, the tokenizer and the books.

P values: 128 (the smallest hit), 384, 1536, 2688, 3968 (the replay window ends 128 before the grid line: suffixes 2 and 31
make the first suffix chunk tiny), 4096, 4224 (the replay window starts on the grid line), 4736 (4096 + 640), 5120, 6016.

`--deep` writes another cohort instead, for hits deep in a long context with a long suffix (a tool output after a cached
conversation), which the cohorts above never reach:

  OUT_DIR/deep-shard-<n>.jsonl   9 shards, one lease each: 0 and 1 hold one prompt each, the others two. 16 prompts, one of
                                 each pair near P = 65536 and one near P = 129024 (31.5 blocks).
                                 P is a multiple of 128 and never on the block grid; 8 values of P mod 4096, each at both
                                 depths and with both kinds of text. Two suffixes per prompt, near 5000, 8192, 10240,
                                 12288 and 16384 tokens, each length at both depths and with both kinds. The lookbacks are
                                 128 and the short span: from the block boundary three whole blocks before P's own block.
                                 Shards 0 (P near 65536) and 1 (near 129024) also prove, at the smallest P mod 4096 (where
                                 the short span has the fewest rows), that the short span equals the full one
                                 (`proof_suffixes`): they replay the whole prefix too, hence one prompt each.
  OUT_DIR/deep-manifest.json     the sha256 of each shard, the tokenizer and the sources, every case, and the tokens per
                                 direction to run them with (`--replay-max-tokens 256`).

Half the prompts are PG-19 books (a deep prompt takes the first unused book long enough in the order of the sha256 of the
names, then the others choose; from token 8192 of each), half are source files of CPython 3.12.11 (the release tarball
https://www.python.org/ftp/python/3.12.11/Python-3.12.11.tar.xz, checked against its sha256): .py, .c, .h and .rst files in
the order of the sha256 of their path, each after a line with its path and cut at 32768 characters, until the prompt is full.
"""
import hashlib
import json
import os
import sys

OFFSET = 8192
PREFIXES = [128, 384, 1536, 2688, 3968, 4096, 4224, 4736, 5120, 6016]
SUFFIXES = [0, 1, 2, 31, 64, 256]
LOOKBACKS = [128, 8192]
GRID_SUFFIXES = [0, 1, 64, 256]
GRID_LOOKBACKS = [128, 4096]

BLOCK = 4096
DEPTHS = {65536: 65536, 129024: 126976}  # depth: the block boundary its P values start from
DEEP_OFFSETS = [128, 640, 1024, 2048, 2560, 3072, 3584, 3968]  # P mod 4096
SUFFIX_LENGTHS = [5000, 8192, 10240, 12288, 16384]  # the lengths the suffixes lie near
# The suffix pairs of the prompt pairs: the first four on prose at 65536 and code at 129024, the others the other way round.
DEEP_SUFFIXES = [(5000, 12203), (8192, 16211), (10240, 4871), (12288, 8137),
                 (5000, 16211), (8192, 10339), (10240, 12203), (16384, 8137)]
DEEP_TOKENS = 256  # per direction: `probe prefill --replay-max-tokens`
CODE_SHA256 = "c30bb24b7f1e9a19b11b55a546434f74e739bb4c271a3e3a80ff4380d49f7adb"
CODE_SUFFIXES = (".py", ".c", ".h", ".rst")
CODE_FILE_CHARS = 32768


def sha(b):
    return hashlib.sha256(b).hexdigest()


def deep_plan():
    """The prompts of the deep cohort without their text, in shard order."""
    rows = []
    for pair, suffixes in enumerate(DEEP_SUFFIXES):
        offset = DEEP_OFFSETS[(2 * pair) % 8 + pair // 4]
        kinds = ("prose", "code") if pair < 4 else ("code", "prose")
        for i, ((depth, base), kind) in enumerate(zip(DEPTHS.items(), kinds)):
            rows.append({"id": "%s-%d-%d" % (kind, depth, offset), "set": kind, "depth": depth,
                         "shard": i if pair == 0 else pair + 1,
                         "prefixes": [base + offset], "suffixes": list(suffixes), "windows": [128, 3 * BLOCK + offset],
                         "proof_suffixes": list(suffixes[:1]) if pair == 0 else []})
    return rows


def deep_length(row):
    """The tokens of a prompt: its longest context and the last input."""
    return row["prefixes"][0] + max(row["suffixes"]) + 1


def code_files(tarball):
    """(path, text) of the source files, in the order of the sha256 of their path."""
    import tarfile

    with tarfile.open(tarball) as t:
        files = {m.name.split("/", 1)[1]: m for m in t if m.isfile() and m.name.endswith(CODE_SUFFIXES)}
        for path in sorted(files, key=lambda p: sha(("prefix-subblock-deep:" + p).encode())):
            try:
                text = t.extractfile(files[path]).read().decode("utf-8")
            except UnicodeDecodeError:
                continue
            yield path, text[:CODE_FILE_CHARS]


def deep(corpus, tarball, out, tok, tok_sha):
    rows, sources = deep_plan(), {}
    with open(tarball, "rb") as f:
        if sha(f.read()) != CODE_SHA256:
            print("%s is not the pinned CPython tarball" % tarball, file=sys.stderr)
            return 1

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    prose = sorted((r for r in rows if r["set"] == "prose"), key=lambda r: -r["depth"])
    names = sorted((f for f in os.listdir(corpus) if f.endswith(".txt")), key=lambda f: sha(("prefix-subblock-deep:" + f).encode()))
    books = {}
    for row in prose:
        for name in names:
            if name in sources:
                continue
            if name not in books:
                with open(os.path.join(corpus, name), "rb") as f:
                    raw = f.read()
                books[name] = sha(raw), encode(raw.decode("utf-8")[:1500000])[OFFSET:]
            if len(books[name][1]) >= deep_length(row):
                row["ids"], row["source"] = books[name][1][:deep_length(row)], [name]
                sources[name] = books[name][0]
                break
        else:
            print("no unused book of %d tokens for %s" % (OFFSET + deep_length(row), row["id"]), file=sys.stderr)
            return 1
    files = code_files(tarball)
    for row in rows:
        if row["set"] == "code":
            row["ids"], row["source"] = [], []
            while len(row["ids"]) < deep_length(row):
                path, text = next(files)
                row["ids"] += encode("==> %s <==\n%s\n" % (path, text))
                row["source"].append(path)
            del row["ids"][deep_length(row):]

    os.makedirs(out, exist_ok=True)
    manifest = {"tokenizer_sha256": tok_sha, "books": sources, "code_sha256": CODE_SHA256,
                "max_tokens": DEEP_TOKENS, "suffix_lengths": SUFFIX_LENGTHS, "files": {}, "cases": []}
    for shard in sorted({r["shard"] for r in rows}):
        data = [{k: v for k, v in r.items() if k not in ("shard", "source")} for r in rows if r["shard"] == shard]
        blob = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in data).encode()
        name = "deep-shard-%d.jsonl" % shard
        with open(os.path.join(out, name), "wb") as f:
            f.write(blob)
        manifest["files"][name] = {"sha256": sha(blob), "prompts": len(data),
                                   "cases": sum(len(r["suffixes"]) * len(r["windows"]) for r in data)}
    manifest["cases"] = [{k: v for k, v in r.items() if k != "ids"} for r in rows]
    with open(os.path.join(out, "deep-manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest["files"]))
    return 0


def main(argv):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--prompts", type=int, default=48)
    ap.add_argument("--tokenizer", default=os.path.join(
        os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share")), "leo", "models", "flash-1017", "tokenizer.json"))
    ap.add_argument("--deep", metavar="TARBALL", help="write the deep cohort, with this CPython source tarball")
    a = ap.parse_args(argv)
    corpus, out, n, tok_path = a.corpus, a.out, a.prompts, a.tokenizer
    from tokenizers import Tokenizer  # noqa: imported late so --help needs nothing

    tok = Tokenizer.from_file(tok_path)
    if a.deep:
        with open(tok_path, "rb") as f:
            return deep(corpus, a.deep, out, tok, sha(f.read()))
    names = sorted((f for f in os.listdir(corpus) if f.endswith(".txt")), key=lambda f: sha(("prefix-subblock:" + f).encode()))
    length = max(PREFIXES) + max(SUFFIXES) + 1
    grid_n = 8
    rows, books = [], []
    for name in names:
        if len(rows) >= n + grid_n:
            break
        with open(os.path.join(corpus, name), "rb") as f:
            raw = f.read()
        ids = tok.encode(raw.decode("utf-8")[:250000], add_special_tokens=False).ids[OFFSET:OFFSET + length]
        if len(ids) != length:
            continue
        rows.append((name, ids))
        books.append({"book": name, "sha256": sha(raw)})
    if len(rows) < n + grid_n:
        print("only %d usable books of %d wanted" % (len(rows), n + grid_n), file=sys.stderr)
        return 1
    os.makedirs(out, exist_ok=True)
    off = []
    for i, (name, ids) in enumerate(rows[:n]):
        p = PREFIXES[i % len(PREFIXES)]
        s = SUFFIXES[(i * 7 + i // len(PREFIXES)) % len(SUFFIXES)]
        off.append({"id": "pg19-" + name[:-4], "set": "pg19", "ids": ids, "prefixes": [p], "suffixes": [s], "windows": LOOKBACKS})
    grid = [{"id": "grid-" + name[:-4], "set": "pg19", "ids": ids[:4096 + max(GRID_SUFFIXES) + 1], "prefixes": [4096],
             "suffixes": GRID_SUFFIXES, "windows": GRID_LOOKBACKS} for name, ids in rows[n:n + grid_n]]
    manifest = {"tokenizer_sha256": sha(open(tok_path, "rb").read()), "books": books, "files": {}}
    for fname, data in (("cohort-offgrid.jsonl", off), ("cohort-grid.jsonl", grid)):
        blob = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in data).encode()
        with open(os.path.join(out, fname), "wb") as f:
            f.write(blob)
        manifest["files"][fname] = {"sha256": sha(blob), "prompts": len(data),
                                    "cases": sum(len(r["prefixes"]) * len(r["suffixes"]) * len(r["windows"]) for r in data)}
    with open(os.path.join(out, "cohort-manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest["files"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
