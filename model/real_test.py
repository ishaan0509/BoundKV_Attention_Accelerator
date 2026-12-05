#!/usr/bin/env python3
"""BoundKV go/no-go: how many older value blocks can be skipped on a real small LLM?

    python3 real_test.py --selftest          # tiny random model, no download
    python3 real_test.py                     # SmolLM2-135M on Python documentation text
    python3 real_test.py --text mybook.txt   # same model, your own text

For sampled queries in every layer and head, the budget rule decides which 16-token
value blocks to skip. Scores use int8 queries and keys unless marked "float".
This measures skip rate and omitted attention weight. It does NOT measure how int8
scores or skipping change the model's output quality.
"""
import argparse, json, time
import numpy as np

BS, CTX = 16, 512
EPS = np.array([0.001, 0.01, 0.05])
L2 = np.log2(np.e)
# name, score source, fraction bits (None = exact), per-token ("naive") or "block", read first block early
VARIANTS = [
    ("float scores, exact",        "float", None, "block", False),
    ("int8 scores, exact",         "int8",  None, "block", False),
    ("int8, 12-bit naive",         "int8",  12,   "naive", False),
    ("int8, 12-bit block",         "int8",  12,   "block", False),
    ("int8, 16-bit naive",         "int8",  16,   "naive", False),
    ("int8, 16-bit block",         "int8",  16,   "block", False),
    ("int8, 12-bit block, first",  "int8",  12,   "block", True),
]
DECIDE = "int8, 12-bit block"


def skip_blocks(s, t, F, mode, first):
    """Apply the rule to scores s (natural log units) for the query at position t.
    Returns (skipped older blocks per eps, true omitted weight per eps, older blocks,
    skipped tokens per eps)."""
    nb = (t + 1) // BS - 1                       # older blocks; the newest 16..31 tokens are always read
    spans = [(nb * BS, t + 1)] + [(b * BS, (b + 1) * BS) for b in range(nb - 1, -1, -1)]
    if first:                                    # visit the oldest block right after the newest ones
        spans = [spans[0], spans[-1]] + spans[1:-1]
    x = np.concatenate([s[a:b] for a, b in spans])
    size = np.array([b - a for a, b in spans])
    start = np.concatenate([[0], np.cumsum(size)[:-1]])
    mx = np.maximum.reduceat(x, start)
    lo_r = (np.floor, np.ceil)
    if F is not None:
        scale = float(2 ** F)
        rel = (x - np.repeat(mx, size)) * L2 * 64
        local = [np.add.reduceat(r(np.exp2(r(rel) / 64) * scale), start) / scale for r in lo_r]

    def masses(m, n):
        """Lower and upper mass of the first n blocks, relative to running maximum m."""
        if F is None:
            e = np.add.reduceat(np.exp(x[:start[n - 1] + size[n - 1]] - m), start[:n])
            return e, e
        out = []
        for k, r in enumerate(lo_r):
            if mode == "block":                  # one alignment rounding per block
                al = r((mx[:n] - m) * L2 * 64) / 64
                out.append(r(local[k][:n] * np.exp2(al) * scale) / scale)
            else:                                # round every token against the running maximum
                z = r((x[:start[n - 1] + size[n - 1]] - m) * L2 * 64) / 64
                out.append(np.add.reduceat(r(np.exp2(z) * scale), start[:n]) / scale)
        return out[0], out[1]

    skipped = np.zeros((len(EPS), len(spans)))
    begin = 2 if first else 1
    running = mx[:begin].max()
    for i in range(begin, len(spans)):
        running = max(running, mx[i])
        low, up = masses(running, i + 1)
        ok = skipped[:, :i + 1] @ up + up[i] <= EPS * low.sum()
        skipped[ok, i] = 1
    w = np.add.reduceat(np.exp(x - mx.max()), start)
    true = skipped @ w / w.sum()
    return skipped.sum(1), true, nb, skipped @ size


def rotate(model, hidden, q, k):
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    import torch
    pos = torch.arange(q.shape[2])[None]
    cos, sin = model.model.rotary_emb(hidden, pos)
    return apply_rotary_pos_emb(q, k, cos, sin)


def capture(model, ids, check):
    """Run one context. Returns per layer (q, k) as float64 arrays [heads, tokens, dim]."""
    import torch
    layers = model.model.layers
    store = [dict() for _ in layers]
    hooks = []
    for i, layer in enumerate(layers):
        a = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj"):
            hooks.append(getattr(a, name).register_forward_hook(
                lambda m, inp, out, i=i, n=name: store[i].__setitem__(n, out.detach())))
        hooks.append(a.o_proj.register_forward_pre_hook(
            lambda m, inp, i=i: store[i].__setitem__("o_in", inp[0].detach())))
    with torch.no_grad():
        model.model(ids, use_cache=False)
    for h in hooks:
        h.remove()
    H = model.config.num_attention_heads
    KVH = model.config.num_key_value_heads
    D = getattr(model.config, "head_dim", None) or model.config.hidden_size // H
    T = ids.shape[1]
    out, worst = [], 0.0
    for st in store:
        q, k, v = [st[n].view(1, -1, h, D).transpose(1, 2)
                   for n, h in (("q_proj", H), ("k_proj", KVH), ("v_proj", KVH))]
        q, k = rotate(model, st["q_proj"], q, k)
        if check:                                # rebuilt attention must match the model's own
            kk = k.repeat_interleave(H // KVH, 1)
            vv = v.repeat_interleave(H // KVH, 1)
            sc = (q @ kk.transpose(2, 3)) / D ** 0.5
            sc = sc + torch.full((T, T), float("-inf")).triu(1)
            mine = (sc.softmax(-1) @ vv).transpose(1, 2).reshape(1, T, H * D)
            worst = max(worst, float((mine - st["o_in"]).abs().max() / st["o_in"].abs().max()))
        kk = k.repeat_interleave(H // KVH, 1)
        out.append((q[0].double().numpy(), kk[0].double().numpy()))
    if check:
        print(f"self-check: rebuilt attention differs from the model by at most {worst:.1e} (relative)")
        if worst > 1e-3:
            raise SystemExit("self-check FAILED: captured Q/K/V do not reproduce the model. Stop here.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--text", help="plain text file (default: Python's documentation topics)")
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--queries", type=int, default=4, help="sampled positions per context, layer and head")
    ap.add_argument("--clip", type=float, default=100.0, help="percentile of |q|, |k| mapped to 127")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="real_test_results.json")
    args = ap.parse_args()

    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    need = args.contexts + 1                     # one extra context sets the int8 scales
    if args.selftest:
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=CTX,
                          attn_implementation="eager")
        model = LlamaForCausalLM(cfg).eval()
        ids = torch.randint(0, 200, (need * CTX,))
        name = "random self-test model"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32,
                                                     attn_implementation="eager").eval()
        if args.text:
            text = open(args.text, encoding="utf-8", errors="ignore").read()
        else:
            import pydoc_data.topics
            text = "\n".join(v for _, v in sorted(pydoc_data.topics.topics.items()))
        ids = torch.tensor(tok(text)["input_ids"])
        name = args.model
    if len(ids) < need * CTX:
        raise SystemExit(f"text too short: {len(ids)} tokens, need {need * CTX}")
    starts = np.linspace(0, len(ids) - CTX, need).astype(int)

    cal = capture(model, ids[starts[0]:starts[0] + CTX][None], check=True)
    scales = []
    for q, k in cal:
        sq = 127 / np.percentile(np.abs(q), args.clip, axis=(1, 2))
        sk = 127 / np.percentile(np.abs(k), args.clip, axis=(1, 2))
        scales.append((sq, sk))

    n = len(VARIANTS)
    skip = np.zeros((n, 3)); true_max = np.zeros((n, 3)); saved = np.zeros((n, 3))
    layers = len(cal); per_layer = np.zeros((layers, 2))
    blocks = 0; count = 0; tv = []; violations = 0
    t0 = time.time()
    for c in range(1, need):
        data = capture(model, ids[starts[c]:starts[c] + CTX][None], check=False)
        for li, (q, k) in enumerate(data):
            sq, sk = scales[li]
            for h in range(q.shape[0]):
                qi = np.clip(np.round(q[h] * sq[h]), -127, 127)
                ki = np.clip(np.round(k[h] * sk[h]), -127, 127)
                D = q.shape[2]
                for t in rng.integers(CTX // 2, CTX, args.queries):
                    flt = k[h][:t + 1] @ q[h][t] / D ** 0.5
                    i8 = ki[:t + 1] @ qi[t] / (sq[h] * sk[h] * D ** 0.5)
                    a = np.exp(flt - flt.max()); b = np.exp(i8 - i8.max())
                    tv.append(0.5 * np.abs(a / a.sum() - b / b.sum()).sum())
                    for v, (vn, src, F, mode, first) in enumerate(VARIANTS):
                        sc, true, nb, toks = skip_blocks(flt if src == "float" else i8, t, F, mode, first)
                        skip[v] += sc; true_max[v] = np.maximum(true_max[v], true)
                        saved[v] += toks / (2 * (t + 1))
                        violations += int((true > EPS + 1e-12).sum())
                        if vn == DECIDE:
                            per_layer[li] += (sc[1], nb)
                    blocks += nb; count += 1
        print(f"context {c}/{args.contexts} done ({time.time() - t0:.0f} s)", flush=True)

    print(f"\nModel: {name}   layers {layers}   query samples {count}   head size {D}")
    print("\nShare of older value blocks skipped (worst true omitted weight in brackets)")
    print(f"{'variant':28s}" + "".join(f"{'eps ' + format(e, '.1%'):>20s}" for e in EPS))
    for v, (vn, *_) in enumerate(VARIANTS):
        print(f"{vn:28s}" + "".join(
            f"{100 * skip[v, j] / blocks:9.1f}% ({100 * true_max[v, j]:6.3f}%)" for j in range(3)))
    d = [x[0] for x in VARIANTS].index(DECIDE)
    print(f"\nKV bytes saved, equal K and V widths ({DECIDE}): "
          + ", ".join(f"{100 * saved[d, j] / count:.1f}% at eps {EPS[j]:.1%}" for j in range(3)))
    lp = 100 * per_layer[:, 0] / per_layer[:, 1]
    print(f"Per layer at eps 1%: min {lp.min():.1f}%  median {np.median(lp):.1f}%  max {lp.max():.1f}%")
    tv = np.array(tv)
    print(f"int8 vs float attention weights, total variation distance: "
          f"mean {tv.mean():.3f}  95th percentile {np.percentile(tv, 95):.3f}")
    print(f"Budget violations: {violations}")
    result = 100 * skip[d, 1] / blocks
    if args.selftest:
        print("\nSELF-TEST finished. A random model's numbers mean nothing.")
    else:
        verdict = "PASS" if result >= 15 and violations == 0 else "FAIL"
        print(f"\nGO/NO-GO: {DECIDE} at eps 1% skips {result:.1f}% (need 15%) -> {verdict}")
    json.dump({"model": name, "text": args.text or "default", "samples": count, "clip": args.clip,
               "variants": [x[0] for x in VARIANTS], "eps": EPS.tolist(),
               "skip_percent": (100 * skip / blocks).tolist(), "worst_omitted": true_max.tolist(),
               "bytes_saved_percent": (100 * saved / count).tolist(), "per_layer_eps1": lp.tolist(),
               "tv_mean": float(tv.mean()), "violations": violations}, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
