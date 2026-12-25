#!/usr/bin/env python3
"""Reference oracle for DeepSeek-V4.1-Flash-1214 vision (see docs/vision-reference.md).

Runs the snapshot's own `inference/image_processor.py` and `inference/vision.py` (never copied here) on CPU
in fp32-accumulating torch with the real tower weights, and records per-stage digests.

    oracle.py plan   --snapshot DIR [--out F]            grid plans, pure python (no weights)
    oracle.py expand --snapshot DIR [--out F]            prompt -> token ids / types with a synthetic image
    oracle.py patches --snapshot DIR [--out F]           pixel patches only (no weights), incl. RGBA/palette/gray
    oracle.py engram --snapshot DIR [--out F]            image mask and Engram hash ids around spans (CPU, no weights)
    oracle.py stages --snapshot DIR --weights W.safetensors [--out F] [--dump DIR]

--snapshot is a directory holding the snapshot's `inference/`, `encoding/`, `config.json`, `tokenizer.json`.
--weights is the subset written by extract_vision_weights.py (vision.*, aligner.*, image_*, *.bias_vl).
"""
import argparse, hashlib, json, math, os, sys
from types import SimpleNamespace

SYNTH_SIZES = [(1, 1), (14, 14), (100, 60), (544, 544), (640, 480), (480, 640), (1024, 768), (1920, 1080),
               (1080, 1920), (4000, 3000), (3000, 100), (100, 3000), (5000, 40), (40, 5000), (13, 2000),
               (2000, 13), (299, 301), (542, 543), (720, 1280), (4096, 4096)]


def load_args(snap):
    cfg = json.load(open(os.path.join(snap, "inference", "config.json")))
    return SimpleNamespace(**cfg, vision_enabled=cfg["vision_n_layers"] > 0)


def import_official(snap):
    sys.path.insert(0, os.path.join(snap, "inference"))
    sys.path.insert(0, os.path.join(snap, "encoding"))
    import image_processor, vision  # noqa
    return image_processor, vision


def sha(b):
    return hashlib.sha256(b).hexdigest()


def tensor_digest(t):
    """sha256 of the raw little-endian bytes plus summary stats (float64 of the values)."""
    import torch
    t = t.detach().cpu().contiguous()
    raw = t.view(torch.uint8 if t.dtype == torch.uint8 else {torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype])
    f = t.double()
    return dict(shape=list(t.shape), dtype=str(t.dtype).replace("torch.", ""), sha256=sha(raw.numpy().tobytes()),
                mean=f.mean().item(), absmean=f.abs().mean().item(), std=f.std().item(), max=f.max().item(),
                min=f.min().item(), head=[round(v, 6) for v in f.flatten()[:8].tolist()])


def synth_image(w, h, seed=7):
    """Deterministic smooth+noisy RGB image from integer arithmetic only (portable, no RNG library)."""
    from PIL import Image
    px = bytearray()
    for y in range(h):
        for x in range(w):
            s = (x * 73856093 ^ y * 19349663 ^ seed * 83492791) & 0xFFFFFFFF
            px += bytes(((x * 255 // max(w - 1, 1) + (s & 15)) & 255, (y * 255 // max(h - 1, 1) + (s >> 4 & 15)) & 255,
                         ((x + y) * 255 // max(w + h - 2, 1) + (s >> 8 & 15)) & 255))
    return Image.frombytes("RGB", (w, h), bytes(px))


def png_bytes(img):
    import io
    b = io.BytesIO(); img.save(b, "PNG"); return b.getvalue()


def cmd_plan(a):
    ip, _ = import_official(a.snapshot)
    args = load_args(a.snapshot)
    rows = []
    for w, h in SYNTH_SIZES:
        nh, nw, bh, bw = ip.plan_image_grid(w, h, args)
        rows.append(dict(width=w, height=h, n_llm_h=nh, n_llm_w=nw, padded_height=bh, padded_width=bw,
                         n_vit_h=bh // 14, n_vit_w=bw // 14, n_tokens=ip.num_image_tokens(nh, nw)))
    return dict(config={k: getattr(args, k) for k in ("vision_patch_size", "vision_downsample_ratio", "vision_max_n_token",
                "vision_min_pixels", "vision_max_wh_ratio", "image_token_id")}, plans=rows)


def cmd_expand(a):
    ip, _ = import_official(a.snapshot)
    from transformers import PreTrainedTokenizerFast
    from encoding import encode_case
    args = load_args(a.snapshot)
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(a.snapshot, "tokenizer.json"))
    out = []
    for mode in ("chat", "thinking"):
        w1, h1, w2, h2 = 120, 90, 31, 77
        case = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "first"}, {"type": "image", "data": __import__("base64").b64encode(png_bytes(synth_image(w1, h1))).decode()},
            {"type": "text", "text": "and second"}, {"type": "image", "data": __import__("base64").b64encode(png_bytes(synth_image(w2, h2))).decode()},
            {"type": "text", "text": "what?"}]}]}
        prompt, recs = encode_case(case, mode)
        toks, types, imgs = ip.prepare_vl_inputs(prompt, recs, tok, args)
        out.append(dict(mode=mode, prompt_text=str(prompt), placeholder_token_id=args.image_token_id,
                        n_tokens=len(toks), prompt_tokens_before_expansion=len(tok.encode(str(prompt))) if isinstance(prompt, str) else None,
                        tokens_sha256=sha(json.dumps(toks).encode()), token_types_sha256=sha(json.dumps(types).encode()),
                        spans=[dict(start=i.start, rows=int(i.types.numel()), n_vit_h=i.n_vit_h, n_vit_w=i.n_vit_w,
                                    types_sha256=sha(json.dumps(i.types.tolist()).encode())) for i in imgs],
                        _tokens=toks, _types=types, first_tokens=toks[:24], type_counts={str(t): types.count(t) for t in sorted(set(types))}))
    return dict(cases=out)


def patch_inputs():
    """(name, PNG bytes) list: opaque RGB, downscale, over-cap extremes, RGBA and palette sources."""
    from PIL import Image
    out = []
    for w, h in [(256, 256), (640, 480), (1920, 1080), (1080, 1920), (3000, 100), (100, 3000), (1, 1)]:
        out.append((f"rgb_{w}x{h}", png_bytes(synth_image(w, h))))
    base = synth_image(120, 90)
    rgba = base.convert("RGBA")
    rgba.putalpha(Image.frombytes("L", (120, 90), bytes((x * 2 + y) & 255 for y in range(90) for x in range(120))))
    out.append(("rgba_120x90", png_bytes(rgba)))
    out.append(("palette_120x90", png_bytes(base.convert("P", palette=Image.Palette.ADAPTIVE, colors=32))))
    out.append(("gray_120x90", png_bytes(base.convert("L"))))
    return out


def cmd_patches(a):
    import torch
    ip, _ = import_official(a.snapshot)
    import PIL
    args = load_args(a.snapshot)
    res = []
    for name, png in patch_inputs():
        patches, nvh, nvw, nlh, nlw = ip.load_image({"data": png}, args)
        res.append(dict(name=name, png_sha256=sha(png), n_vit=[nvh, nvw], n_llm=[nlh, nlw], patches=tensor_digest(patches)))
    return dict(pillow=PIL.__version__, torch=torch.__version__, images=res)


def cmd_engram(a):
    """Image mask and Engram hash ids from the snapshot's engram.py (CPU, no weights) for the expanded prompts."""
    import torch
    ip, _ = import_official(a.snapshot)
    import engram
    from transformers import PreTrainedTokenizerFast
    args = load_args(a.snapshot)
    args.engram_pad_id = args.engram_pad_id if hasattr(args, "engram_pad_id") else 2
    args.max_batch_size, args.max_seq_len = 1, 2048
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(a.snapshot, "tokenizer.json"))
    layout = engram.EngramLayout.from_args(args)
    state = engram.NgramHashState(args, layout, tok)
    exp = cmd_expand(a)

    def run(tokens, types):
        ids = torch.tensor([tokens])
        mask = torch.tensor([types]) >= 0
        h = state(ids, 0, ~mask)
        return mask[0], h[0]

    def rows(h, i):
        return h[i].flatten().tolist()

    out = dict(layout=dict(layer_ids=list(layout.layer_ids), primes=[[list(x) for x in l] for l in layout.primes]),
               hash_shape="[seq, n_engram_layers, (max_ngram_size-1)*n_heads]", cases=[])
    # (a short hand-built prompt with a tiny span is recorded in full below)
    for case in exp["cases"]:
        ip_tokens, ip_types = case["_tokens"], case["_types"]
        mask, h = run(ip_tokens, ip_types)
        c = dict(mode=case["mode"], image_mask_sha256=sha(json.dumps(mask.tolist()).encode()),
                 hash_ids_sha256=sha(h.numpy().tobytes()), positions=len(ip_tokens), spans=[])
        for sp in case["spans"]:
            a0, n = sp["start"], sp["rows"]
            keep = sorted({*range(max(a0 - 4, 0), a0 + 3), *range(a0 + n - 3, a0 + n + 5)})
            c["spans"].append(dict(start=a0, rows=n, sampled={str(i): dict(token=ip_tokens[i], in_span=bool(mask[i]),
                                                                           hash_ids=rows(h, i)) for i in keep}))
        out["cases"].append(c)
    toks = [0, 128803, 13213, 129264, 129264, 129264, 129264, 129264, 129264, 270, 271, 272, 273]
    types = [-1, -1, -1, 0, 1, 1, 2, 1, 3, -1, -1, -1, -1]
    mask, h = run(toks, types)
    out["tiny"] = dict(tokens=toks, token_types=types, image_mask=mask.tolist(), positions=list(range(len(toks))),
                       hash_ids=[rows(h, i) for i in range(len(toks))])
    return out


def cmd_stages(a):
    import torch
    from safetensors.torch import load_file
    ip, vis = import_official(a.snapshot)
    args = load_args(a.snapshot)
    torch.set_default_dtype(torch.bfloat16)
    sd = load_file(a.weights)
    tower, aligner = vis.ViT(args), vis.Aligner(args)
    tower.load_state_dict({k[7:]: v for k, v in sd.items() if k.startswith("vision.")})
    aligner.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("aligner.")})
    tower.eval(); aligner.eval()
    res = []
    for w, h in [(60, 40), (112, 84), (200, 150)]:
        png = png_bytes(synth_image(w, h))
        patches, nvh, nvw, nlh, nlw = ip.load_image({"data": png}, args)
        stages = {"png_sha256": sha(png), "n_vit": [nvh, nvw], "n_llm": [nlh, nlw], "patches": tensor_digest(patches)}
        with torch.inference_mode():
            x = tower.patch_embed(patches); stages["patch_embed"] = tensor_digest(x)
            cos, sin = vis.get_vision_cos_sin(nvh, nvw, tower.rope_dim, tower.rope_theta)
            stages["rope_cos"] = tensor_digest(cos); stages["rope_sin"] = tensor_digest(sin)
            for i, b in enumerate(tower.blocks):
                x = b(x, cos, sin)
                if i in (0, 1, 15, 30, 31): stages[f"block_{i}"] = tensor_digest(x)
            x = tower.norm(x); stages["vit_norm"] = tensor_digest(x)
            y = aligner(x, nvh, nvw); stages["aligner"] = tensor_digest(y)
        if a.dump:
            os.makedirs(a.dump, exist_ok=True)
            torch.save({"patches": patches, "aligner": y}, f"{a.dump}/stage_{w}x{h}.pt")
        res.append(dict(width=w, height=h, **stages))
    delim = {k: tensor_digest(sd[k]) for k in ("image_start", "image_end", "image_newline")}
    return dict(torch=torch.__version__, stages=res, delimiters=delim,
                bias_vl_layers=sorted(int(k.split(".")[1]) for k in sd if k.endswith("gate.bias_vl") and k.startswith("layers.")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["plan", "expand", "patches", "engram", "stages"])
    p.add_argument("--snapshot", required=True); p.add_argument("--weights"); p.add_argument("--out"); p.add_argument("--dump")
    a = p.parse_args()
    r = {"plan": cmd_plan, "expand": cmd_expand, "patches": cmd_patches, "engram": cmd_engram, "stages": cmd_stages}[a.cmd](a)
    if a.cmd == "expand":
        for c in r["cases"]: c.pop("_tokens"), c.pop("_types")
    s = json.dumps(r, indent=1)
    open(a.out, "w").write(s + "\n") if a.out else print(s)
