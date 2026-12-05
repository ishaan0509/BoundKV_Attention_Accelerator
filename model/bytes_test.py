#!/usr/bin/env python3
"""BoundKV equal-bytes test: our skipping rule against skipping by age, saving the same bytes.

    python3 bytes_test.py                                   # Python documentation text
    python3 bytes_test.py --text book.txt --out bytes_book.json

Our rule must read a block's keys to decide, so it saves only that block's values.
Age-based skipping saves keys and values, so for the same bytes it skips fewer blocks
(half as many when keys and values are equally wide). The age rival keeps the first
block and recent text, and drops the oldest of the rest. It is a simplified rival that
is handed our rule's block count for every query, not a published method as released.
Needs quality_test.py and real_test.py in the same folder.
"""
import argparse, json, time
import numpy as np
from quality_test import CTX, HALF, Run, forward, capture

RULE_EPS = (0.01, 0.05)


def share(count, f):
    """Scale per-query block counts [heads, T] by f, keeping each head's total within one block."""
    total = np.floor(np.cumsum(count, axis=1) * f + 0.5).astype(int)
    return np.diff(total, axis=1, prepend=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--text", help="plain text file (default: Python's documentation topics)")
    ap.add_argument("--contexts", type=int, default=16)
    ap.add_argument("--value-width", type=float, default=1.0, help="value bytes divided by key bytes")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="bytes_results.json")
    args = ap.parse_args()
    f = args.value_width / (1 + args.value_width)        # age blocks per block our rule skips

    import torch
    torch.manual_seed(0)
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
    if len(ids) < need * CTX:
        raise SystemExit(f"text too short: {len(ids)} tokens, need {need * CTX}")
    starts = np.linspace(0, len(ids) - CTX, need).astype(int)
    window = lambda c: ids[starts[c]:starts[c] + CTX]

    cal = capture(model, window(0)[None], check=True)
    run = Run([(127 / np.abs(q).max(axis=(1, 2)), 127 / np.abs(k).max(axis=(1, 2))) for q, k in cal])
    a = forward(model, window(0))
    run.reset("exact", 0.0, False)
    diff = float((a.exp() - forward(model, window(0), run).exp()).abs().max())
    print(f"self-check: replacement attention changes output probabilities by at most {diff:.1e}")
    if diff > 1e-3:
        raise SystemExit("self-check FAILED: replacement attention does not reproduce the model. Stop.")

    names = ["original model", "int8 scores, no skipping"]
    for e in RULE_EPS:
        names += [f"our rule, eps {e:.0%}", "  age, equal bytes"]
    names.insert(3, "  age, same blocks")
    n = len(names)
    loss = np.zeros((args.contexts, n)); top = np.zeros(n)
    skipped = np.zeros(n); older = np.zeros(n); omitted = np.zeros(n); queries = np.zeros(n)
    worst = np.zeros(n); viol = 0
    t0 = time.time()
    for c in range(1, need):
        x = window(c); target = x[1:]
        results = {}

        def record(v, lp):
            loss[c - 1, v] = -lp.gather(1, target[:, None])[HALF:, 0].mean().item()
            if v >= 1:
                results[v] = lp[HALF:].argmax(-1)
                top[v] += (results[v] == results[1]).float().mean().item()

        def go(v, mode, eps):
            run.reset(mode, eps, False, record=(mode == "skip"))
            record(v, forward(model, x, run))
            skipped[v] += run.skipped[1]; older[v] += run.older[1]
            omitted[v] += run.total; queries[v] += run.queries; worst[v] = max(worst[v], run.worst)
            return run.violations

        record(0, forward(model, x))
        go(1, "int8", 0.0)
        v = 2
        for i, e in enumerate(RULE_EPS):
            viol += go(v, "skip", e); v += 1
            counts = dict(run.matched)
            if i == 0:
                go(v, "window", e); v += 1               # same number of blocks, as before
            run.matched = {l: share(m, f) for l, m in counts.items()}
            go(v, "window", e); v += 1                   # same bytes
        print(f"context {c}/{args.contexts} done ({time.time() - t0:.0f} s)", flush=True)

    C = args.contexts
    frac = np.divide(skipped, older, out=np.zeros(n), where=older > 0)
    saved = frac.copy()
    for v, nm in enumerate(names):
        if nm.startswith("our rule"):
            saved[v] *= f

    def paired(v, w):
        d = loss[:, v] - loss[:, w]
        return d.mean(), 2 * d.std(ddof=1) / np.sqrt(C) if C > 1 else float("nan")

    print(f"\nModel: {name}   windows {C} x {CTX} tokens   positions {HALF}+   "
          f"value/key width {args.value_width:g}")
    print("Blocks and bytes are shares of the older blocks.\n")
    print(f"{'method':26s}{'blocks':>8s}{'bytes':>8s}{'loss':>8s}{'rise vs int8':>20s}"
          f"{'same top-1':>12s}{'omitted mean / worst':>23s}")
    for v, nm in enumerate(names):
        d, e = paired(v, 1)
        row = f"{nm:26s}"
        if v >= 2:
            row += f"{100 * frac[v]:7.1f}%{100 * saved[v]:7.1f}%"
        else:
            row += f"{'-':>8s}{'-':>8s}"
        row += f"{loss[:, v].mean():8.3f}"
        row += f"{f'{d:+.4f} +/- {e:.4f}' if v >= 2 else '-':>20s}"
        row += f"{f'{100 * top[v] / C:.1f}%' if v >= 1 else '-':>12s}"
        if v >= 2:
            row += f"{100 * omitted[v] / queries[v]:12.2f}% / {100 * worst[v]:6.2f}%"
        print(row)

    print(f"\nBudget violations by our rule: {viol}")
    verdicts = []
    for e, ours, age in ((RULE_EPS[0], 2, 4), (RULE_EPS[1], 5, 6)):
        d, err = paired(age, ours)
        if args.selftest:
            verdict = "SELF-TEST, meaningless"
        elif d - err > 0:
            verdict = "OUR RULE has lower loss"
        elif d + err < 0:
            verdict = "AGE has lower loss"
        else:
            verdict = "NO CLEAR DIFFERENCE"
        verdicts.append(verdict)
        print(f"EQUAL BYTES at our eps {e:.0%}: age loss minus our loss = {d:+.4f} +/- {err:.4f} -> {verdict}")
    json.dump({"model": name, "text": args.text or "default", "windows": C, "value_width": args.value_width,
               "methods": names, "blocks_skipped": frac.tolist(), "bytes_saved": saved.tolist(),
               "loss_per_window": loss.tolist(), "top1_vs_int8": (top / C).tolist(),
               "mean_omitted": (omitted / np.maximum(queries, 1)).tolist(), "worst_omitted": worst.tolist(),
               "violations": viol, "verdicts": verdicts}, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
