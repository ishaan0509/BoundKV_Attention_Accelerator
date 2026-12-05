#!/usr/bin/env python3
"""BoundKV memory recall test: after skipping, can the model still repeat a fact seen earlier?

    python3 recall_test.py                      # SmolLM2-135M, Python documentation as filler
    python3 recall_test.py --text book.txt --out recall_book.json

A sentence with a random 4-digit code is hidden at a random place in 512 tokens of other
text. The text ends with the same sentence without the code, and the model must supply it.
A trial counts for the comparison only if the model with int8 scores (no skipping)
recalls the code, so that failures afterwards are caused by skipping.
The age-based rival saves the same bytes (equal key and value widths), keeps the first
block and recent text, and drops the oldest of the rest.
Needs bytes_test.py, quality_test.py and real_test.py in the same folder.
"""
import argparse, json, math, time
import numpy as np
from quality_test import CTX, BS, Run, forward, capture
from bytes_test import share

FACT = "\nThe secret code for the blue door is {}.\n"
ASK = "\nThe secret code for the blue door is"
METHODS = ["original model", "int8 scores, no skipping",
           "our rule, eps 1%", "  age, equal bytes",
           "our rule, eps 5%", "  age, equal bytes"]
PAIRS = ((0.01, 2, 3), (0.05, 4, 5))
MIN_ELIGIBLE = 30


def build(encode, filler, rng, code):
    """Return (ids of length CTX, number of answer tokens, start of the fact)."""
    fact = encode(FACT.format(code))
    ask = encode(ASK)
    full = encode(ASK + " " + code)
    if full[:len(ask)] != ask:
        raise SystemExit("tokenizer splits the question differently with the answer attached. Stop.")
    answer = full[len(ask):]
    room = CTX - len(fact) - len(ask) - len(answer)
    # the fact starts after the first block and ends well before the newest tokens
    last = CTX - len(ask) - len(answer) - 3 * BS - len(fact)
    at = int(rng.integers(BS, last + 1))
    begin = int(rng.integers(0, len(filler) - room))
    text = filler[begin:begin + room]
    ids = text[:at] + fact + text[at:] + ask + answer
    assert len(ids) == CTX
    return ids, len(answer), at


def recalled(logp, ids, n):
    """True if greedy decoding would produce all n answer tokens. logp[p] predicts ids[p+1]."""
    return bool((logp[CTX - 1 - n:CTX - 1].argmax(-1) == ids[CTX - n:]).all())


def sign_test(b, c):
    """Two-sided exact test that b and c come from a fair coin."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--text", help="plain text file for filler (default: Python's documentation topics)")
    ap.add_argument("--eligible", type=int, default=64, help="stop after this many trials int8 recalls")
    ap.add_argument("--max-trials", type=int, default=200)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="recall_results.json")
    args = ap.parse_args()

    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    if args.selftest:
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=CTX,
                          attn_implementation="eager")
        model = LlamaForCausalLM(cfg).eval()
        encode = lambda s: [ord(ch) % 200 for ch in s]
        filler = [int(v) for v in rng.integers(0, 200, 4000)]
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
        encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        filler = encode(text)
        name = args.model
    if len(filler) < 4 * CTX:
        raise SystemExit("filler text too short")

    cal = capture(model, torch.tensor(filler[:CTX])[None], check=True)
    run = Run([(127 / np.abs(q).max(axis=(1, 2)), 127 / np.abs(k).max(axis=(1, 2))) for q, k in cal])
    probe = torch.tensor(filler[CTX:2 * CTX])
    a = forward(model, probe)
    run.reset("exact", 0.0, False)
    diff = float((a.exp() - forward(model, probe, run).exp()).abs().max())
    print(f"self-check: replacement attention changes output probabilities by at most {diff:.1e}")
    if diff > 1e-3:
        raise SystemExit("self-check FAILED. Stop.")

    trials, rows, blocks = 0, [], np.zeros((len(METHODS), 2))
    orig_ok = int8_ok = viol = 0
    t0 = time.time()
    while len(rows) < args.eligible and trials < args.max_trials:
        trials += 1
        code = str(int(rng.integers(1000, 10000)))
        ids, n, at = build(encode, filler, rng, code)
        ids = torch.tensor(ids)
        orig_ok += recalled(forward(model, ids), ids, n)
        run.reset("int8", 0.0, False)
        base = recalled(forward(model, ids, run), ids, n)
        int8_ok += base
        if base or args.selftest:
            ok = [None, base] + [False] * 4
            for e, ours, age in PAIRS:
                run.reset("skip", e, False, record=True)
                ok[ours] = recalled(forward(model, ids, run), ids, n)
                viol += run.violations
                blocks[ours] += run.skipped[1], run.older[1]
                run.matched = {l: share(m, 0.5) for l, m in run.matched.items()}
                run.reset("window", e, False)
                ok[age] = recalled(forward(model, ids, run), ids, n)
                blocks[age] += run.skipped[1], run.older[1]
            rows.append((at, ok[2:]))
        print(f"trial {trials}: usable {len(rows)}/{args.eligible} ({time.time() - t0:.0f} s)", flush=True)

    N = len(rows)
    print(f"\nModel: {name}   trials {trials}")
    print(f"Code recalled on all trials: original model {orig_ok}/{trials}, int8 scores {int8_ok}/{trials}")
    if N == 0:
        raise SystemExit("MODEL TOO WEAK: it never recalled the code, so nothing can be compared.")
    ok = np.array([r[1] for r in rows], bool)             # [N, 4] for METHODS[2:]
    at = np.array([r[0] for r in rows])
    third = np.minimum(at * 3 // (CTX - 4 * BS), 2)
    print(f"\nOf the {N} trials int8 recalls, how many does each method still recall?")
    print(f"{'method':22s}{'blocks':>8s}{'recalled':>16s}     fact early / middle / late")
    for j, m in enumerate(METHODS[2:]):
        sk = blocks[j + 2]
        parts = " / ".join(f"{int(ok[third == t, j].sum())}/{int((third == t).sum())}" for t in range(3))
        print(f"{m:22s}{100 * sk[0] / max(sk[1], 1):7.1f}%{f'{int(ok[:, j].sum())}/{N}':>9s}"
              f" ({100 * ok[:, j].mean():5.1f}%)     {parts}")
    print(f"\nBudget violations by our rule: {viol}")
    verdicts = []
    for e, ours, age in PAIRS:
        x, y = ok[:, ours - 2], ok[:, age - 2]
        b, c = int((x & ~y).sum()), int((~x & y).sum())
        p = sign_test(b, c)
        if args.selftest:
            v = "SELF-TEST, meaningless"
        elif N < MIN_ELIGIBLE:
            v = "NOT ENOUGH RECALLS to judge"
        elif p < 0.05:
            v = "OUR RULE keeps more facts" if b > c else "AGE keeps more facts"
        else:
            v = "NO CLEAR DIFFERENCE"
        verdicts.append(v)
        print(f"RECALL at our eps {e:.0%}: only ours right {b}, only age right {c}, p = {p:.4f} -> {v}")
    json.dump({"model": name, "text": args.text or "default", "trials": trials, "usable": N,
               "original_recalled": orig_ok, "int8_recalled": int8_ok, "methods": METHODS[2:],
               "fact_start": at.tolist(), "recalled": ok.tolist(), "violations": viol,
               "verdicts": verdicts}, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
