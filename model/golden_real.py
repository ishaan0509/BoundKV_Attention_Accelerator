#!/usr/bin/env python3
"""Run the integer golden model on queries taken from a real small language model.

    python3 golden_real.py                          # SmolLM2-135M, Python documentation text
    python3 golden_real.py --text book.txt --out golden_book.json
    python3 golden_real.py --selftest               # tiny random model, no download

Uses the same sampled queries as real_test.py, so the "earlier float rule" row should
reproduce that test's 12-bit block figures. Queries, keys AND values are int8 here.
Needs golden.py and real_test.py in the same folder.
"""
import argparse, json, math, time
import numpy as np
from golden import Config, Golden, eps_to_q, head_scale
from real_test import BS, CTX, EPS, capture, skip_blocks

ALLOWED_GAP = 2.0      # points: golden may skip at most this much less than the float rule at eps 1%
ALLOWED_ERR = 1.0      # percent: median output error with nothing skipped
ROWS = ["earlier float rule", "golden model", "earlier float rule, first", "golden model, first"]


def capture_all(model, ids, check):
    """Per layer (q, k, v) as float64 [heads, tokens, dim]."""
    store, hooks = [], []
    for layer in model.model.layers:
        store.append({})
        hooks.append(layer.self_attn.v_proj.register_forward_hook(
            lambda m, i, o, s=store[-1]: s.__setitem__("v", o.detach())))
    qk = capture(model, ids, check)
    for h in hooks:
        h.remove()
    cfg = model.config
    heads = cfg.num_attention_heads
    out = []
    for (q, k), st in zip(qk, store):
        v = st["v"][0].reshape(ids.shape[1], cfg.num_key_value_heads, q.shape[2]).transpose(0, 1)
        v = v.repeat_interleave(heads // cfg.num_key_value_heads, 0).double().numpy()
        out.append((q, k, v))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--text")
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--queries", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="golden_results.json")
    args = ap.parse_args()

    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    need = args.contexts + 1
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
    starts = np.linspace(0, len(ids) - CTX, need).astype(int)

    cal = capture_all(model, ids[starts[0]:starts[0] + CTX][None], True)
    scales = [[127 / np.abs(x).max(axis=(1, 2)) for x in layer] for layer in cal]

    golds = [Golden(Config()), Golden(Config(read_first=True))]
    n = len(ROWS)
    skipped = np.zeros((n, 3)); worst = np.zeros((n, 3)); older = 0; samples = 0
    viol = np.zeros(2, int); worst_int8 = 0.0
    err = {k: [] for k in ("no skip", "eps 0.1%", "eps 1.0%", "eps 5.0%", "against float model, eps 1.0%")}
    peak = dict(score=0, mass=0, acc=0); ms, pss = [], []
    t0 = time.time()
    for c in range(1, need):
        data = capture_all(model, ids[starts[c]:starts[c] + CTX][None], False)
        for li, (q, k, v) in enumerate(data):
            sq, sk, sv = scales[li]
            for h in range(q.shape[0]):
                D = q.shape[2]
                qi = np.clip(np.round(q[h] * sq[h]), -127, 127).astype(np.int64)
                ki = np.clip(np.round(k[h] * sk[h]), -127, 127).astype(np.int64)
                vi = np.clip(np.round(v[h] * sv[h]), -127, 127).astype(np.int64)
                m, ps = head_scale(sq[h], sk[h], D)
                ms.append(m); pss.append(ps)
                for t in rng.integers(CTX // 2, CTX, args.queries):
                    dots = ki[:t + 1] @ qi[t]
                    L = [int(x) for x in (dots * m) >> ps]
                    x8 = dots / (sq[h] * sk[h] * D ** 0.5)           # int8 attention, natural log
                    a8 = np.exp(x8 - x8.max()); a8 /= a8.sum()
                    xl = np.array(L) / 65536 * math.log(2)           # attention the hardware defines
                    al = np.exp(xl - xl.max()); al /= al.sum()
                    for i, first in ((0, False), (2, True)):
                        count, true, nb, _ = skip_blocks(x8, t, 12, "block", first)
                        skipped[i] += count; worst[i] = np.maximum(worst[i], true)
                    older += nb; samples += 1
                    want = a8 @ vi[:t + 1]
                    flt = k[h][:t + 1] @ q[h][t] / D ** 0.5
                    af = np.exp(flt - flt.max()); want_f = (af / af.sum()) @ v[h][:t + 1]
                    rel = lambda a, b: 100 * np.linalg.norm(a - b) / np.linalg.norm(b)
                    base = golds[0].attend(L, vi[:t + 1], 0)
                    err["no skip"].append(rel(np.array(base["out"]) / 256, want))
                    peak["score"] = max(peak["score"], max(abs(s) for s in L))
                    for g, gold in enumerate(golds):
                        for j, e in enumerate(EPS):
                            r = gold.attend(L, vi[:t + 1] if g == 0 else None, eps_to_q(e))
                            om = sum(al[b * BS:(b + 1) * BS].sum() for b in r["skipped"])
                            om8 = sum(a8[b * BS:(b + 1) * BS].sum() for b in r["skipped"])
                            row = 1 + 2 * g
                            skipped[row, j] += len(r["skipped"]); worst[row, j] = max(worst[row, j], om)
                            viol[g] += om > eps_to_q(e) / 65536 + 1e-12
                            if g == 0:
                                worst_int8 = max(worst_int8, om8 - e)
                                out = np.array(r["out"]) / 256
                                err[f"eps {e:.1%}"].append(rel(out, want))
                                if j == 1:
                                    err["against float model, eps 1.0%"].append(rel(out / sv[h], want_f))
                                peak["mass"] = max(peak["mass"], r["Z"])
                                peak["acc"] = max(peak["acc"], int(max(abs(o) * r["W"] for o in r["out"])) >> 8)
        print(f"context {c}/{args.contexts} done ({time.time() - t0:.0f} s)", flush=True)

    print(f"\nModel: {name}   query samples {samples}   head size {D}")
    print("\nShare of older value blocks skipped (worst true omitted weight in brackets)")
    print(f"{'row':28s}" + "".join(f"{'eps ' + format(e, '.1%'):>20s}" for e in EPS))
    for i, r in enumerate(ROWS):
        print(f"{r:28s}" + "".join(f"{100 * skipped[i, j] / older:9.1f}% ({100 * worst[i, j]:6.3f}%)"
                                   for j in range(3)))
    print(f"\nBudget violations: golden {viol[0]}, golden first {viol[1]}")
    print(f"Largest excess over the limit if measured with unrounded int8 scales: {100 * max(worst_int8, 0):.4f}%")
    print("\nOutput error, relative to exact attention on the same int8 data (median / 95th percentile):")
    for key, vals in err.items():
        print(f"  {key:32s}{np.median(vals):7.2f}% / {np.percentile(vals, 95):7.2f}%")
    bits = lambda x: int(x).bit_length()
    cfg = golds[0].cfg
    print(f"\nBits needed / provided: score {bits(peak['score']) + 1}/{cfg.score_bits}, "
          f"mass {bits(peak['mass'])}/{cfg.mass_bits}, value acc {bits(peak['acc']) + 1}/{cfg.acc_bits}")
    print(f"Head multipliers: M {min(ms)}..{max(ms)}, PS {min(pss)}..{max(pss)}")
    gap = 100 * (skipped[0, 1] - skipped[1, 1]) / older
    med = float(np.median(err["no skip"]))
    if args.selftest:
        print("\nSELF-TEST finished. A random model's numbers mean nothing.")
        verdict = "SELF-TEST"
    else:
        good = gap <= ALLOWED_GAP and viol.sum() == 0 and med <= ALLOWED_ERR
        verdict = "PASS" if good else "FAIL"
        print(f"\nGOLDEN MODEL: skips {100 * skipped[1, 1] / older:.1f}% at eps 1% "
              f"(float rule {100 * skipped[0, 1] / older:.1f}%, allowed gap {ALLOWED_GAP}), "
              f"violations {viol.sum()}, no-skip median error {med:.2f}% (allowed {ALLOWED_ERR}%) -> {verdict}")
    json.dump({"model": name, "text": args.text or "default", "samples": samples, "rows": ROWS,
               "skip_percent": (100 * skipped / older).tolist(), "worst_omitted": worst.tolist(),
               "violations": viol.tolist(), "median_error": {k: float(np.median(v)) for k, v in err.items()},
               "p95_error": {k: float(np.percentile(v, 95)) for k, v in err.items()},
               "peak": {k: int(v) for k, v in peak.items()}, "M": [min(ms), max(ms)],
               "PS": [min(pss), max(pss)], "verdict": verdict}, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
