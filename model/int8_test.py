#!/usr/bin/env python3
"""BoundKV with the chip's number formats: int8 queries, keys AND values.

    python3 int8_test.py                                   # loss test, then recall test
    python3 int8_test.py --text book.txt --no-recall --out int8_book.json
    python3 int8_test.py --selftest                        # tiny random model, no download

Every layer and head of the model computes its attention exactly as the golden model (and
so the Verilog) does: integer scores, the fixed-point skip rule, int8 values, integer
output. Earlier quality and recall tests kept the values in floating point.
The age rival saves the same bytes (keys and values are both int8), keeps the first block
and recent text, and drops the oldest of the rest.
Needs golden.py, golden_real.py, real_test.py, quality_test.py, bytes_test.py and
recall_test.py in the same folder.
"""
import argparse, json, math, time
import numpy as np

from golden import Config, Golden, eps_to_q, exp_table, head_scale
from golden_real import capture_all
from quality_test import BS, CTX, HALF, Run, control_mask, forward
from bytes_test import share
from recall_test import MIN_ELIGIBLE, build, recalled, sign_test

INT8_LIMIT = 0.02          # nats: loss rise of int8 q, k, v (nothing skipped) above this is flagged
SKIP_LIMIT = 0.01          # nats: allowed loss rise from skipping at eps 1%
TLO, THI = (np.array(t, np.int64) for t in exp_table(Config()))


def ceil_shr(x, s):
    return -((-x) >> s)


def weight(d, up):
    """2**(d / 2**16) for d <= 0 as (table entry, right shift), the shift limited to 63."""
    x = ceil_shr(d, 10) if up else d >> 10
    return (THI if up else TLO)[x & 63], np.minimum(-(x >> 6), 63)


def attend_many(L, V, eps_q, drop=None):
    """golden.Golden.attend for every query position of every head at once, bit for bit.
    L [H, T, T] int64 scores (row = query), V [H, T, D] int8 values,
    drop [H, T, blocks] blocks that are removed altogether (used for the age rival).
    Returns (out [H, T, D] int64 in 1/256 value steps, skipped [H, T, blocks] bool,
    totals (S, Z, W), each [H, T])."""
    H, T, _ = L.shape
    D = V.shape[2]
    NB = (T + BS - 1) // BS
    E, S, Z, W = (np.zeros((H, T), np.int64) for _ in range(4))
    A = np.zeros((H, T, D), np.int64)
    started = np.zeros((H, T), bool)
    skipped = np.zeros((H, T, NB), bool)
    Vf = V.astype(np.float64)                      # sums stay far below 2**53, so they are exact
    for b in range(NB - 1, -1, -1):                # newest block first
        first = b * BS
        t = np.arange(first, T)                    # queries that can see block b
        j = np.arange(first, min(first + BS, T))
        valid = (j[None, :] <= t[:, None])[None]
        part = L[:, first:, first:first + len(j)]
        mx = np.where(valid, part, np.iinfo(np.int64).min).max(-1)
        d = np.where(valid, part - mx[..., None], 0)
        entry, sh = weight(d, False)
        terms = np.where(valid, entry >> sh, 0)
        entry, sh = weight(d, True)
        up = np.where(valid, ceil_shr(entry, sh), 0).sum(-1)
        low = terms.sum(-1)

        use = np.ones((H, len(t)), bool)
        if drop is not None and b < drop.shape[2]:
            use = ~drop[:, first:, b]
        need = ceil_shr(mx, 16)
        e = E[:, first:]
        fresh = use & ~started[:, first:]
        rise = use & started[:, first:] & (need > e)
        r = np.where(rise, np.minimum(need - e, 63), 0)
        s = ceil_shr(S[:, first:], r)
        z = Z[:, first:] >> r
        w = W[:, first:] >> r
        a = A[:, first:] >> np.minimum(r, 62)[..., None]
        e = np.where(fresh | rise, need, e)
        gap = np.where(use, mx - (e << 16), 0)
        t_lo, n_lo = weight(gap, False)
        t_up, n_up = weight(gap, True)
        sh_lo = np.minimum(8 + n_lo, 63)
        e_lo = np.where(use, (low * t_lo) >> sh_lo, 0)
        e_up = np.where(use, ceil_shr(up * t_up, np.minimum(8 + n_up, 63)), 0)
        z = z + e_lo
        forced = b >= (t + 1) // BS - 1
        skip = use & ~forced[None] & (((s + e_up) << 16) <= eps_q * z)
        s = s + np.where(skip, e_up, 0)
        read = use & ~skip
        w = w + np.where(read, e_lo, 0)
        sums = np.matmul(terms.astype(np.float64), Vf[:, first:first + len(j)]).astype(np.int64)
        a = a + np.where(read[..., None], (sums * t_lo[..., None]) >> np.minimum(sh_lo, 62)[..., None], 0)
        E[:, first:], S[:, first:], Z[:, first:], W[:, first:], A[:, first:] = e, s, z, w, a
        started[:, first:] |= use
        skipped[:, first:, b] = skip
    assert (W > 0).all()
    return (A << 8) // W[..., None], skipped, (S, Z, W)


def check_against_golden(rng):
    """attend_many must equal golden.py exactly, query by query."""
    T, D, gold = 100, 8, Golden(Config())
    x = rng.normal(0, 3, (2, T, T))
    x[0, :, 3] += 12                               # a strong early token
    x[1] += np.arange(T)[None, :] / 6              # newer tokens stronger: much skipping
    x[1, :, 20] += 25                              # an old block that raises the reference
    L = np.round(x * 65536).astype(np.int64)
    V = rng.integers(-127, 128, (2, T, D))
    cases = skips = 0
    for eps in (0.0, 0.01, 0.2, 0.5):
        out, skipped, totals = attend_many(L, V, eps_to_q(eps))
        for h in range(2):
            for t in range(T):
                ref = gold.attend([int(v) for v in L[h, t, :t + 1]], V[h, :t + 1], eps_to_q(eps))
                if (list(out[h, t]) != ref["out"] or sorted(np.flatnonzero(skipped[h, t])) != sorted(ref["skipped"])
                        or [int(x[h, t]) for x in totals] != [ref["S"], ref["Z"], ref["W"]]):
                    raise SystemExit(f"golden check FAILED at head {h}, query {t}, eps {eps}")
                cases += 1
                skips += len(ref["skipped"])
    drop = np.zeros((2, T, (T + BS - 1) // BS), bool)
    drop[:, 60:, 1:3] = True                       # age rival: the same as removing those tokens
    out = attend_many(L, V, 0, drop)[0]
    for h in range(2):
        for t in range(60, T):
            keep = np.array([i for i in range(t + 1) if not BS <= i < 3 * BS])
            ref = gold.attend([int(v) for v in L[h, t, keep]], V[h, keep], 0)
            if list(out[h, t]) != ref["out"]:
                raise SystemExit(f"golden check FAILED for removed blocks at head {h}, query {t}")
    print(f"golden check: {cases} queries match golden.py exactly ({skips} block skips)")


class Chip:
    """Replacement attention that computes as the hardware does."""

    def __init__(self, scales):
        self.scales = scales                       # per layer: (sq, sk, sv, M, PS), per head
        self.matched = {}                          # layer -> blocks skipped by the rule, per query
        self.reset(0.0)

    def reset(self, eps, age=False, record=False):
        self.eps, self.age, self.record = eps, age, record
        self.skipped = np.zeros(2); self.older = np.zeros(2)
        self.worst = 0.0; self.violations = 0
        return self

    def attention(self, module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        import torch
        H, T, _ = query.shape[1:]
        g = module.num_key_value_groups
        k = key[0].repeat_interleave(g, 0)
        v = value[0].repeat_interleave(g, 0)
        sq, sk, sv, m, ps = self.scales[module.layer_idx]
        int8 = lambda x, f: torch.clamp(torch.round(x * torch.from_numpy(f).float()[:, None, None]), -127, 127)
        dot = (int8(query[0], sq) @ int8(k, sk).transpose(1, 2)).numpy().astype(np.int64)  # exact
        L = (dot * m[:, None, None]) >> ps[:, None, None]
        V = int8(v, sv).numpy().astype(np.int64)

        drop = None
        if self.age:
            drop = control_mask(self.matched[module.layer_idx], T // BS, keep_first=True)
        out, skipped, _ = attend_many(L, V, 0 if self.age else eps_to_q(self.eps), drop)
        if drop is not None:
            skipped = drop
        elif self.record:
            self.matched[module.layer_idx] = skipped.sum(-1)

        if skipped.any():                          # true share of attention that was left out
            rel = np.where(np.triu(np.ones((T, T), bool), 1)[None], -np.inf, L / 65536 * math.log(2))
            p = np.exp(rel - rel.max(-1, keepdims=True))
            blocks = np.add.reduceat(p, np.arange(0, T, BS), axis=-1)
            omitted = (blocks * skipped).sum(-1) / p.sum(-1)
            self.worst = max(self.worst, float(omitted.max()))
            if not self.age:
                self.violations += int((omitted > eps_to_q(self.eps) / 65536 + 1e-12).sum())
        older = np.maximum((np.arange(T) + 1) // BS - 1, 0)
        for n, rows in enumerate((slice(0, T), slice(HALF, T))):
            self.skipped[n] += skipped[:, rows].sum()
            self.older[n] += H * older[rows].sum()
        result = torch.from_numpy((out / 256 / sv[:, None, None]).astype(np.float32))
        return result.unsqueeze(0).transpose(1, 2).contiguous(), None


def calibrate(model, ids):
    """Per layer and head: factors that map q, k, v to int8, and the score multiplier."""
    out = []
    for data in capture_all(model, ids[None], True):
        sq, sk, sv = (127 / np.abs(x).max(axis=(1, 2)) for x in data)
        D = data[0].shape[2]
        m, ps = zip(*(head_scale(a, b, D) for a, b in zip(sq, sk)))
        out.append((sq, sk, sv, np.array(m, np.int64), np.array(ps, np.int64)))
    return out


def loss_test(model, ids, windows, chip, floatv, selftest):
    need = windows + 1
    starts = np.linspace(0, len(ids) - CTX, need).astype(int)
    names = ["original model", "int8 scores, float values", "chip int8, no skipping",
             "chip int8, eps 0.1%", "chip int8, eps 1%", "  age, equal bytes",
             "chip int8, eps 5%", "  age, equal bytes"]
    BASE, ONE, ONE_AGE, FIVE, FIVE_AGE = 2, 4, 5, 6, 7
    n = len(names)
    loss = np.zeros((windows, n)); top = np.zeros(n)
    skipped = np.zeros(n); older = np.zeros(n); worst = np.zeros(n); viol = 0
    t0 = time.time()
    for c in range(1, need):
        x = ids[starts[c]:starts[c] + CTX]
        target = x[1:]
        picks = {}

        def note(v, lp):
            loss[c - 1, v] = -lp.gather(1, target[:, None])[HALF:, 0].mean().item()
            if v >= BASE:
                picks[v] = lp[HALF:].argmax(-1)
                top[v] += (picks[v] == picks[BASE]).float().mean().item()

        def hw(v, eps, age=False, record=False):
            chip.reset(eps, age, record)
            note(v, forward(model, x, chip))
            skipped[v] += chip.skipped[1]; older[v] += chip.older[1]
            worst[v] = max(worst[v], chip.worst)
            return chip.violations

        note(0, forward(model, x))
        floatv.reset("int8", 0.0, False)
        note(1, forward(model, x, floatv))
        hw(BASE, 0.0)
        viol += hw(3, 0.001)
        for e, ours, age in ((0.01, ONE, ONE_AGE), (0.05, FIVE, FIVE_AGE)):
            viol += hw(ours, e, record=True)
            chip.matched = {l: share(m, 0.5) for l, m in chip.matched.items()}
            hw(age, e, age=True)
        print(f"loss test: window {c}/{windows} done ({time.time() - t0:.0f} s)", flush=True)

    frac = np.divide(skipped, older, out=np.zeros(n), where=older > 0)
    saved = np.array([f if nm.startswith("  age") else f / 2 for f, nm in zip(frac, names)])

    def paired(v, w):
        d = loss[:, v] - loss[:, w]
        return float(d.mean()), float(2 * d.std(ddof=1) / np.sqrt(windows)) if windows > 1 else float("nan")

    print(f"\nLOSS  ({windows} windows of {CTX} tokens, positions {HALF}+; blocks and bytes are of older blocks)")
    print(f"{'method':28s}{'blocks':>8s}{'bytes':>8s}{'loss':>8s}{'rise vs original':>20s}"
          f"{'rise vs chip':>20s}{'same top-1':>12s}{'worst omitted':>15s}")
    for v, nm in enumerate(names):
        row = f"{nm:28s}"
        row += f"{100 * frac[v]:7.1f}%{100 * saved[v]:7.1f}%" if v > BASE else f"{'-':>8s}{'-':>8s}"
        row += f"{loss[:, v].mean():8.3f}"
        row += f"{'%+.4f +/- %.4f' % paired(v, 0) if v else '-':>20s}"
        row += f"{'%+.4f +/- %.4f' % paired(v, BASE) if v > BASE else '-':>20s}"
        row += f"{'%.1f%%' % (100 * top[v] / windows) if v > BASE else '-':>12s}"
        row += f"{'%.3f%%' % (100 * worst[v]) if v > BASE else '-':>15s}"
        print(row)
    print(f"\nRuns where the skipped attention weight exceeded the limit: {viol}")

    verdicts = {}
    int8_cost, int8_err = paired(BASE, 0)
    skip_cost, skip_err = paired(ONE, BASE)
    verdicts["int8"] = "OK" if int8_cost <= INT8_LIMIT else "NEEDS WORK"
    verdicts["skip"] = "PASS" if skip_cost <= SKIP_LIMIT and viol == 0 else "FAIL"
    if selftest:
        verdicts = dict.fromkeys(verdicts, "SELF-TEST, meaningless")
    print(f"INT8 Q, K, V: loss change vs original = {int8_cost:+.4f} +/- {int8_err:.4f} nats "
          f"(limit {INT8_LIMIT}) -> {verdicts['int8']}")
    print(f"SKIPPING: loss change at eps 1% vs chip = {skip_cost:+.4f} +/- {skip_err:.4f} nats "
          f"(limit {SKIP_LIMIT}) -> {verdicts['skip']}")
    for e, ours, age in ((1, ONE, ONE_AGE), (5, FIVE, FIVE_AGE)):
        d, err = paired(age, ours)
        v = ("SELF-TEST, meaningless" if selftest else "OUR RULE has lower loss" if d - err > 0
             else "AGE has lower loss" if d + err < 0 else "NO CLEAR DIFFERENCE")
        verdicts[f"bytes{e}"] = v
        print(f"EQUAL BYTES at eps {e}%: age loss minus our loss = {d:+.4f} +/- {err:.4f} -> {v}")
    return dict(methods=names, windows=windows, loss_per_window=loss.tolist(), blocks_skipped=frac.tolist(),
                bytes_saved=saved.tolist(), worst_omitted=worst.tolist(), violations=viol,
                top1_vs_chip=(top / windows).tolist(), verdicts=verdicts)


def recall_test(model, encode, filler, chip, floatv, wanted, most, selftest):
    import torch
    rng = np.random.default_rng(7)                 # the same trials as recall_test.py
    names = ["chip int8, eps 1%", "  age, equal bytes", "chip int8, eps 5%", "  age, equal bytes"]
    trials, rows, viol = 0, [], 0
    counts = np.zeros(3, int)                      # original, float values, chip: over all trials
    pair = np.zeros(2, int)                        # only original right, only chip right
    blocks = np.zeros((4, 2))
    t0 = time.time()
    while len(rows) < wanted and trials < most:
        trials += 1
        code = str(int(rng.integers(1000, 10000)))
        ids, n, at = build(encode, filler, rng, code)
        ids = torch.tensor(ids)
        orig = recalled(forward(model, ids), ids, n)
        floatv.reset("int8", 0.0, False)
        flt = recalled(forward(model, ids, floatv), ids, n)
        base = recalled(forward(model, ids, chip.reset(0.0)), ids, n)
        counts += (orig, flt, base)
        pair += (orig and not base, base and not orig)
        if base or selftest:
            ok = []
            for k, e in enumerate((0.01, 0.05)):
                ok.append(recalled(forward(model, ids, chip.reset(e, record=True)), ids, n))
                viol += chip.violations
                blocks[2 * k] += chip.skipped[1], chip.older[1]
                chip.matched = {l: share(m, 0.5) for l, m in chip.matched.items()}
                ok.append(recalled(forward(model, ids, chip.reset(e, age=True)), ids, n))
                blocks[2 * k + 1] += chip.skipped[1], chip.older[1]
            rows.append((at, ok))
        print(f"recall test: trial {trials}, usable {len(rows)}/{wanted} ({time.time() - t0:.0f} s)", flush=True)

    N = len(rows)
    print(f"\nRECALL  trials {trials}")
    print(f"Code recalled on all trials: original {counts[0]}, int8 scores with float values {counts[1]}, "
          f"chip int8 {counts[2]}")
    print(f"Original against chip int8: only original right {pair[0]}, only chip right {pair[1]}, "
          f"p = {sign_test(int(pair[0]), int(pair[1])):.4f}")
    if N == 0:
        print("The model never recalled the code with int8 values, so skipping cannot be compared.")
        return dict(trials=trials, usable=0, all_trials=counts.tolist(), violations=viol)
    ok = np.array([r[1] for r in rows], bool)
    at = np.array([r[0] for r in rows])
    third = np.minimum(at * 3 // (CTX - 4 * BS), 2)
    print(f"\nOf the {N} trials the chip recalls with nothing skipped, how many does each method still recall?")
    print(f"{'method':22s}{'blocks':>8s}{'recalled':>16s}     fact early / middle / late")
    for j, nm in enumerate(names):
        parts = " / ".join(f"{int(ok[third == t, j].sum())}/{int((third == t).sum())}" for t in range(3))
        print(f"{nm:22s}{100 * blocks[j, 0] / max(blocks[j, 1], 1):7.1f}%{f'{int(ok[:, j].sum())}/{N}':>9s}"
              f" ({100 * ok[:, j].mean():5.1f}%)     {parts}")
    print(f"\nRuns where the skipped attention weight exceeded the limit: {viol}")
    verdicts = []
    for e, j in ((1, 0), (5, 2)):
        x, y = ok[:, j], ok[:, j + 1]
        b, c = int((x & ~y).sum()), int((~x & y).sum())
        p = sign_test(b, c)
        v = ("SELF-TEST, meaningless" if selftest else "NOT ENOUGH RECALLS to judge" if N < MIN_ELIGIBLE
             else "NO CLEAR DIFFERENCE" if p >= 0.05 else "OUR RULE keeps more facts" if b > c
             else "AGE keeps more facts")
        verdicts.append(v)
        print(f"RECALL at eps {e}%: only ours right {b}, only age right {c}, p = {p:.4f} -> {v}")
    return dict(trials=trials, usable=N, all_trials=counts.tolist(), original_vs_chip=pair.tolist(),
                methods=names, fact_start=at.tolist(), recalled=ok.tolist(), violations=viol,
                verdicts=verdicts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--text", help="plain text file (default: Python's documentation topics)")
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--eligible", type=int, default=64, help="recall: stop after this many usable trials")
    ap.add_argument("--max-trials", type=int, default=200)
    ap.add_argument("--no-recall", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="int8_results.json")
    args = ap.parse_args()

    import torch
    torch.manual_seed(0)
    check_against_golden(np.random.default_rng(3))
    if args.selftest:
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(vocab_size=200, hidden_size=256, intermediate_size=256, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=CTX,
                          attn_implementation="eager")
        model = LlamaForCausalLM(cfg).eval()
        ids = torch.randint(0, 200, ((args.windows + 1) * CTX,))
        encode = lambda s: [ord(ch) % 200 for ch in s]
        filler = [int(v) for v in np.random.default_rng(2).integers(0, 200, 4000)]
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
        encode = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        filler = encode(text)
        name = args.model
    if len(ids) < (args.windows + 1) * CTX:
        raise SystemExit("text too short")

    starts = np.linspace(0, len(ids) - CTX, args.windows + 1).astype(int)
    scales = calibrate(model, ids[starts[0]:starts[0] + CTX])
    chip = Chip(scales)
    floatv = Run([(s[0], s[1]) for s in scales])
    print(f"\nModel: {name}   text: {args.text or 'default'}")

    result = dict(model=name, text=args.text or "default")

    def save():
        json.dump(result, open(args.out, "w"), indent=1)
        print("saved", args.out)

    result["loss"] = loss_test(model, ids, args.windows, chip, floatv, args.selftest)
    save()
    if not args.no_recall:
        # recall keeps the calibration used by recall_test.py: the start of the filler text
        scales = calibrate(model, torch.tensor(filler[:CTX]))
        result["recall"] = recall_test(model, encode, filler, Chip(scales), Run([(s[0], s[1]) for s in scales]),
                                       args.eligible, args.max_trials, args.selftest)
        save()


if __name__ == "__main__":
    main()
