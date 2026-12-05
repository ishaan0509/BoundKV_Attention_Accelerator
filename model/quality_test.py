#!/usr/bin/env python3
"""BoundKV output-quality test: does the model still predict well when value blocks are skipped?

    python3 quality_test.py --selftest          # tiny random model, no download
    python3 quality_test.py                     # SmolLM2-135M on Python documentation text
    python3 quality_test.py --text book.txt     # same model, your own text

Skipping is applied to every query, in every layer and head, so errors carry forward
into later layers. Queries and keys are int8 for scoring; values stay in floating point.
Skipped blocks get weight zero and the rest are renormalised, as the hardware would do.
Needs real_test.py in the same folder.
"""
import argparse, json, time
import numpy as np
from real_test import BS, CTX, L2, capture, skip_blocks

F = 12                                    # fraction bits of the block accounting
HALF = CTX // 2                           # "long context" part: positions from here on
SKIP_LIMIT = 0.01                         # nats: allowed loss rise from skipping at eps 1%
INT8_LIMIT = 0.02                         # nats: loss rise from int8 scoring above this is flagged

# name, mode, eps, read oldest block first
VARIANTS = [
    ("original model",             "float",  0.0,   False),
    ("int8 scores, no skipping",   "int8",   0.0,   False),
    ("int8 + skip, eps 0.1%",      "skip",   0.001, False),
    ("int8 + skip, eps 1%",        "skip",   0.01,  False),
    ("int8 + skip, eps 5%",        "skip",   0.05,  False),
    ("int8 + skip 1%, first",      "skip",   0.01,  True),
    ("control: drop oldest",       "oldest", 0.01,  False),
    ("control: keep first block",  "window", 0.01,  False),
]
CONTROLS = ("oldest", "window")           # same block count per query as the rule at eps 1%


def skip_mask(s, eps, first=False):
    """Block-accounting skip rule for many queries at once.
    s: [heads, T, T] scores in natural log units (row = query position).
    Returns bool [heads, T, T//BS]: True where that query skips that block."""
    H, T, _ = s.shape
    NB = T // BS
    scale = float(2 ** F)
    out = np.zeros((H, T, NB), bool)
    t = np.arange(BS * 2 - 1, T)                  # earlier queries have no older block
    if len(t) == 0:
        return out
    nb = (t + 1) // BS - 1                        # older blocks; newest 16..31 tokens always read
    nq = len(t)
    x = s[:, t, :].reshape(H * nq, T)             # [N, T]
    nbq = np.tile(nb, H)
    tq = np.tile(t, H)
    N = H * nq

    def block_stats(vals, valid):
        """vals [N, blocks, width] -> block maximum, lower and upper local mass."""
        v = np.where(valid, vals, -np.inf)
        mx = v.max(-1)
        safe = np.where(np.isfinite(mx), mx, 0.0)
        rel = (np.where(valid, vals, 0.0) - safe[..., None]) * L2 * 64
        loc = []
        for r in (np.floor, np.ceil):
            term = np.where(valid, r(np.exp2(r(rel) / 64) * scale), 0.0)
            loc.append(term.sum(-1) / scale)
        return mx, loc[0], loc[1]

    full = x[:, :NB * BS].reshape(N, NB, BS)
    mx_b, lo_b, up_b = block_stats(full, np.ones_like(full, bool))

    start = (nbq * BS)[:, None]                   # the newest span, handled as one block
    idx = start + np.arange(2 * BS - 1)[None, :]
    valid = idx <= tq[:, None]
    span = np.take_along_axis(x, np.minimum(idx, T - 1), 1)
    mx_n, lo_n, up_n = block_stats(span[:, None, :], valid[:, None, :])

    # visit order: newest span, then older blocks newest first (optionally block 0 early)
    most = int(nbq.max())
    j = np.arange(1, most + 1)[None, :]
    if first:                                     # block 0, then nb-1 down to 1
        order = np.where(j == 1, 0, nbq[:, None] - j + 1)
    else:
        order = nbq[:, None] - j
    active = j <= nbq[:, None]
    order = np.where(active, order, 0)

    def visit(newest, older):
        return np.concatenate([newest, np.take_along_axis(older, order, 1)], 1)

    mx = visit(mx_n, mx_b); lo = visit(lo_n, lo_b); up = visit(up_n, up_b)
    skipped = np.zeros((N, most + 1), bool)
    begin = 2 if first else 1
    running = mx[:, :begin].max(1)
    for i in range(begin, most + 1):
        a = np.flatnonzero(nbq >= i)
        if len(a) == 0:
            break
        running[a] = np.maximum(running[a], mx[a, i])
        gap = (mx[a, :i + 1] - running[a][:, None]) * L2 * 64
        low = np.floor(lo[a, :i + 1] * np.exp2(np.floor(gap) / 64) * scale) / scale
        upp = np.ceil(up[a, :i + 1] * np.exp2(np.ceil(gap) / 64) * scale) / scale
        spent = (upp * skipped[a, :i + 1]).sum(1)
        skipped[a, i] = spent + upp[:, i] <= eps * low.sum(1)

    mask = np.zeros((N, NB), bool)
    rows, pos = np.nonzero(skipped[:, 1:])
    mask[rows, order[rows, pos]] = True
    out[:, t, :] = mask.reshape(H, nq, NB)
    return out


def control_mask(count, NB, keep_first):
    """Skip `count` [heads, T] blocks per query by age alone: the oldest ones, or,
    with keep_first, the oldest ones after block 0 (first block plus recent window)."""
    block = np.arange(NB)[None, None, :]
    if not keep_first:
        return block < count[..., None]
    older = np.maximum((np.arange(count.shape[1]) + 1) // BS - 1, 0)
    n = np.minimum(count, np.maximum(older - 1, 0)[None, :])
    return (block >= 1) & (block <= n[..., None])


class Run:
    """State shared with the replacement attention function."""
    def __init__(self, scales):
        self.scales = scales
        self.matched = {}                         # layer -> blocks skipped by the rule, per query
        self.reset("int8", 0.0, False)

    def reset(self, mode, eps, first, record=False):
        self.mode, self.eps, self.first, self.record = mode, eps, first, record
        self.total = 0.0; self.queries = 0
        self.skipped = np.zeros(2); self.older = np.zeros(2)
        self.worst = 0.0; self.violations = 0

    def attention(self, module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        import torch
        H, T, D = query.shape[1:]
        g = module.num_key_value_groups
        k = key[0].repeat_interleave(g, 0)
        v = value[0].repeat_interleave(g, 0)
        sq, sk = self.scales[module.layer_idx]
        if self.mode == "exact":                  # for the self-check only
            s = (query[0] @ k.transpose(1, 2) * scaling).double().numpy()
        else:
            sq_t = torch.from_numpy(sq).float()[:, None, None]
            sk_t = torch.from_numpy(sk).float()[:, None, None]
            qi = torch.clamp(torch.round(query[0] * sq_t), -127, 127)
            ki = torch.clamp(torch.round(k * sk_t), -127, 127)
            dot = (qi @ ki.transpose(1, 2)).double().numpy()      # integers, exact in float32
            s = dot / (sq * sk * D ** 0.5)[:, None, None]
        future = np.triu(np.ones((T, T), bool), 1)
        s = np.where(future[None], -np.inf, s)
        w = np.exp(s - s.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)

        if self.mode == "skip" or self.mode in CONTROLS:
            NB = T // BS
            if self.mode == "skip":
                mask = skip_mask(s, self.eps, self.first)
                if self.record:
                    self.matched[module.layer_idx] = mask.sum(-1)
            else:
                mask = control_mask(self.matched[module.layer_idx], NB, self.mode == "window")
            blockw = w[:, :, :NB * BS].reshape(H, T, NB, BS).sum(-1)
            omitted = (blockw * mask).sum(-1)
            self.worst = max(self.worst, float(omitted.max()))
            if self.mode == "skip":
                self.violations += int((omitted > self.eps + 1e-12).sum())
            self.total += float(omitted[:, HALF:].sum()); self.queries += omitted[:, HALF:].size
            nb = np.maximum((np.arange(T) + 1) // BS - 1, 0)
            for n, part in enumerate((slice(0, T), slice(HALF, T))):
                self.skipped[n] += mask[:, part].sum()
                self.older[n] += H * nb[part].sum()
            tok = np.zeros((H, T, T), bool)
            tok[:, :, :NB * BS] = np.repeat(mask, BS, axis=2)
            w = np.where(tok, 0.0, w)
            w /= w.sum(-1, keepdims=True)

        wt = torch.from_numpy(w).float()
        out = (wt @ v).unsqueeze(0).transpose(1, 2).contiguous()
        return out, None


def forward(model, ids, run=None):
    """Next-token log-probabilities [T-1, vocab]; run=None means the untouched model."""
    import torch
    from transformers.models.llama import modeling_llama as llama
    original = llama.eager_attention_forward
    if run is not None:
        llama.eager_attention_forward = run.attention
    try:
        with torch.no_grad():
            logits = model(ids[None], use_cache=False).logits[0, :-1]
    finally:
        llama.eager_attention_forward = original
    return torch.log_softmax(logits.float(), -1)


def check_against_reference(rng):
    """The fast rule must make exactly the decisions of skip_blocks in real_test.py."""
    T, cases = 160, 0
    s = rng.normal(0, 3, (2, T, T))
    s[0, :, 3] += 12                              # a strong early token, as real models often have
    s[1] += np.arange(T)[None, :] / 20
    s = np.where(np.triu(np.ones((T, T), bool), 1)[None], -np.inf, s)
    for first in (False, True):
        for j, eps in enumerate((0.001, 0.01, 0.05)):
            mask = skip_mask(s, eps, first)
            for h in range(2):
                for t in range(31, T):
                    count, true, _, _ = skip_blocks(s[h, t], t, F, "block", first)
                    mine = np.exp(s[h, t, :t + 1] - s[h, t, :t + 1].max())
                    tok = np.repeat(mask[h, t], BS)[:t + 1]
                    tok = np.concatenate([tok, np.zeros(t + 1 - len(tok), bool)])
                    om = mine[tok].sum() / mine.sum()
                    if mask[h, t].sum() != count[j] or abs(om - true[j]) > 1e-9:
                        raise SystemExit(f"rule check FAILED at head {h}, t {t}, eps {eps}, first {first}")
                    cases += 1
    print(f"rule check: {cases} decisions match real_test.py exactly")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--text", help="plain text file (default: Python's documentation topics)")
    ap.add_argument("--contexts", type=int, default=16)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--controls", action="store_true", help="shorter run: only the comparison rows")
    ap.add_argument("--out", default="quality_results.json")
    args = ap.parse_args()

    global VARIANTS
    if args.controls:
        VARIANTS = [v for v in VARIANTS if v[0] not in ("int8 + skip, eps 0.1%", "int8 + skip, eps 5%")]
    names = [v[0] for v in VARIANTS]
    BASE, DECIDE = names.index("int8 scores, no skipping"), names.index("int8 + skip, eps 1%")
    import torch
    torch.manual_seed(0)
    check_against_reference(np.random.default_rng(5))
    need = args.contexts + 1                      # one extra context sets the int8 scales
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
    scales = [(127 / np.abs(q).max(axis=(1, 2)), 127 / np.abs(k).max(axis=(1, 2))) for q, k in cal]
    run = Run(scales)

    a = forward(model, window(0))
    run.reset("exact", 0.0, False)
    diff = float((a.exp() - forward(model, window(0), run).exp()).abs().max())
    print(f"self-check: replacement attention changes output probabilities by at most {diff:.1e}")
    if diff > 1e-3:
        raise SystemExit("self-check FAILED: replacement attention does not reproduce the model. Stop.")

    n = len(VARIANTS)
    loss = np.zeros((args.contexts, n, 2))        # context, variant, (all positions, long context)
    top_f = np.zeros(n); top_b = np.zeros(n); kl = np.zeros(n)
    skipped = np.zeros((n, 2)); older = np.zeros((n, 2)); worst = np.zeros(n); viol = np.zeros(n, int)
    omitted_sum = np.zeros(n); omitted_n = np.zeros(n)
    t0 = time.time()
    for c in range(1, need):
        x = window(c); target = x[1:]
        ref = base = None
        for v, (vn, mode, eps, first) in enumerate(VARIANTS):
            if mode == "float":
                lp = forward(model, x)
            else:
                run.reset(mode, eps, first, record=(v == DECIDE))
                lp = forward(model, x, run)
                skipped[v] += run.skipped; older[v] += run.older
                omitted_sum[v] += run.total; omitted_n[v] += run.queries
                worst[v] = max(worst[v], run.worst); viol[v] += run.violations
            nll = -lp.gather(1, target[:, None])[:, 0]
            loss[c - 1, v] = nll.mean().item(), nll[HALF:].mean().item()
            if v == 0:
                ref = lp
            if v == BASE:
                base = lp
            top = lp[HALF:].argmax(-1)
            top_f[v] += (top == ref[HALF:].argmax(-1)).float().mean().item()
            if v >= BASE:
                top_b[v] += (top == base[HALF:].argmax(-1)).float().mean().item()
            kl[v] += (ref[HALF:].exp() * (ref[HALF:] - lp[HALF:])).sum(-1).mean().item()
        print(f"context {c}/{args.contexts} done ({time.time() - t0:.0f} s)", flush=True)

    C = args.contexts
    mean = loss.mean(0)

    def delta(v, other, col=1):
        d = loss[:, v, col] - loss[:, other, col]
        return d.mean(), 2 * d.std(ddof=1) / np.sqrt(C) if C > 1 else float("nan")

    print(f"\nModel: {name}   windows {C} x {CTX} tokens   positions {HALF}+ (long context)")
    print(f"\n{'variant':27s}{'skipped':>9s}{'loss':>8s}{'vs original':>20s}{'vs int8':>20s}"
          f"{'same top-1 as orig / int8':>28s}")
    for v, (vn, mode, *_) in enumerate(VARIANTS):
        sk = f"{100 * skipped[v, 1] / older[v, 1]:.1f}%" if older[v, 1] else "-"
        d0, e0 = delta(v, 0); d1, e1 = delta(v, BASE)
        a0 = "-" if v == 0 else f"{d0:+.4f} +/- {e0:.4f}"
        a1 = "-" if v <= BASE else f"{d1:+.4f} +/- {e1:.4f}"
        tb = "-" if v < BASE else f"{100 * top_b[v] / C:.1f}%"
        print(f"{vn:27s}{sk:>9s}{mean[v, 1]:8.3f}{a0:>20s}{a1:>20s}"
              f"{f'{100 * top_f[v] / C:.1f}%':>17s} / {tb:>7s}")

    print("\nAll positions (including short context):")
    for v, (vn, *_) in enumerate(VARIANTS):
        sk = f"{100 * skipped[v, 0] / older[v, 0]:.1f}%" if older[v, 0] else "-"
        print(f"  {vn:27s} skipped {sk:>6s}   loss {mean[v, 0]:.3f}")

    print("\nAttention weight left out (mean for positions %d+, worst anywhere):" % HALF)
    for v, (vn, mode, eps, _) in enumerate(VARIANTS):
        if mode == "skip" or mode in CONTROLS:
            note = f"limit {eps:.1%}, violations {viol[v]}" if mode == "skip" else "control, has no limit"
            print(f"  {vn:27s} mean {100 * omitted_sum[v] / max(omitted_n[v], 1):7.3f}%"
                  f"   worst {100 * worst[v]:7.3f}%   ({note})")

    skip_cost, skip_err = delta(DECIDE, BASE)
    int8_cost, int8_err = delta(BASE, 0)
    rule_violations = int(sum(viol[v] for v, x in enumerate(VARIANTS) if x[1] == "skip"))
    if args.selftest:
        print("\nSELF-TEST finished. A random model's numbers mean nothing.")
    else:
        ok = skip_cost <= SKIP_LIMIT and rule_violations == 0
        print(f"\nSKIPPING: loss change at eps 1% vs int8 = {skip_cost:+.4f} +/- {skip_err:.4f} nats "
              f"(limit {SKIP_LIMIT}) -> {'PASS' if ok else 'FAIL'}")
        print(f"INT8 SCORING: loss change vs original = {int8_cost:+.4f} +/- {int8_err:.4f} nats "
              f"(limit {INT8_LIMIT}) -> {'OK' if int8_cost <= INT8_LIMIT else 'NEEDS WORK'}")
    json.dump({"model": name, "text": args.text or "default", "windows": C,
               "variants": [x[0] for x in VARIANTS], "loss_all_long": mean.tolist(),
               "loss_per_window": loss.tolist(), "top1_vs_original": (100 * top_f / C).tolist(),
               "top1_vs_int8": (100 * top_b / C).tolist(), "kl_vs_original": (kl / C).tolist(),
               "skip_percent_all_long": (100 * skipped / np.maximum(older, 1)).tolist(),
               "worst_omitted": worst.tolist(), "violations": viol.tolist(),
               "mean_omitted_long": (omitted_sum / np.maximum(omitted_n, 1)).tolist()},
              open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
