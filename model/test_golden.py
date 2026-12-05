#!/usr/bin/env python3
"""Self-checks for golden.py. Needs numpy only:  python3 test_golden.py"""
import math, random
import numpy as np
from golden import Config, Golden, ceil_shr, eps_to_q, exp_table, head_scale, score

ONE = 1 << 16


def true_weights(scores, E):
    return [2.0 ** ((s - E * ONE) / ONE) for s in scores]


def random_scores(rng, n, kind):
    base = [rng.gauss(0, 1) for _ in range(n)]
    if kind == "narrow":
        x = [0.3 * v for v in base]
    elif kind == "wide":
        x = [6 * v for v in base]
    elif kind == "sink":
        x = [3 * v for v in base]; x[min(3, n - 1)] = 20 + rng.random() * 10
    elif kind == "rising":                      # reference raised again and again
        x = [-(i / 7.0) + 0.5 * v for i, v in enumerate(base)]
    elif kind == "falling":
        x = [(i / 7.0) + 0.5 * v for i, v in enumerate(base)]
    elif kind == "flat":
        x = [1.0] * n
    elif kind == "needle":
        x = [0.1 * v for v in base]; x[rng.randrange(n)] = 30.0
    else:                                       # huge: shifts far beyond the word width
        x = [rng.choice([-2000.0, -30.0, 0.0, 700.0, 701.5]) for _ in range(n)]
    off = rng.uniform(-50, 50)
    return [int(round((v + off) * ONE)) for v in x]


KINDS = ["narrow", "wide", "sink", "rising", "falling", "flat", "needle", "huge"]


def check_table():
    for term_frac in (8, 12, 16):
        cfg = Config(term_frac=term_frac)
        lo, hi = exp_table(cfg)
        for f, (a, b) in enumerate(zip(lo, hi)):
            x = 2 ** (f / 64) * 2 ** term_frac
            assert a <= x <= b and b - a <= 1
        assert lo[0] == hi[0] == 1 << term_frac
    print("exp table: bounds hold")


def check_bounds(cases):
    rng = random.Random(1)
    steps = 0
    worst = {}
    for i in range(cases):
        cfg = Config(read_first=bool(i & 1), guard=rng.choice([0, 2, 4]))
        g = Golden(cfg)
        n = rng.choice([1, 2, 15, 16, 17, 31, 32, 33, 47, 48, rng.randint(1, 200), rng.randint(200, 900)])
        scores = random_scores(rng, n, KINDS[i % len(KINDS)])
        eps = rng.choice([0.0, 0.001, 0.01, 0.05, 0.2])
        r = g.attend(scores, None, eps_to_q(eps), trace=True)
        unit = 2.0 ** -(cfg.term_frac + cfg.guard)
        seen, gone = [], []
        for step in r["trace"]:                 # the bounds must hold after every block
            b = step["block"]
            w = true_weights(scores[b * 16:(b + 1) * 16], step["E"])
            seen.append(b)
            if step["skip"]:
                gone.append(b)
            total = math.fsum(math.fsum(true_weights(scores[x * 16:(x + 1) * 16], step["E"])) for x in seen)
            lost = math.fsum(math.fsum(true_weights(scores[x * 16:(x + 1) * 16], step["E"])) for x in gone)
            assert step["Z"] * unit <= total * (1 + 1e-12), "Z is not a lower bound"
            assert step["S"] * unit >= lost * (1 - 1e-12), "S is not an upper bound"
            steps += 1
        peak = max(scores)
        w = [2.0 ** ((s - peak) / ONE) for s in scores]
        omitted = math.fsum(math.fsum(w[b * 16:(b + 1) * 16]) for b in r["skipped"]) / math.fsum(w)
        limit = eps_to_q(eps) / ONE
        assert omitted <= limit * (1 + 1e-12), f"budget exceeded: {omitted} > {limit}"
        if eps == 0:
            assert not r["skipped"]
        newest = n // 16 - 1
        assert all(b < newest for b in r["skipped"]), "a newest block was skipped"
        assert not (cfg.read_first and newest > 0 and 0 in r["skipped"])
        worst[eps] = max(worst.get(eps, 0), omitted)
    print(f"bounds: {cases} queries, {steps} block steps, no violation; worst omitted share per limit: "
          + ", ".join(f"{e:.1%} -> {100 * v:.3f}%" for e, v in sorted(worst.items())))


def check_block_unit(cases):
    """The block unit on its own, including score differences that fall exactly on table
    steps, where no other rounding can hide a wrong direction."""
    rng = random.Random(4)
    g = Golden(Config())
    for i in range(cases):
        n = rng.randint(1, 16)
        if i % 2:
            scores = [rng.randint(-40 * 64, 0) * 1024 for _ in range(n)]
        elif i % 4:
            scores = [0] + [-rng.randint(0, 30) * ONE for _ in range(n - 1)]
        else:
            scores = [rng.randint(-40 * ONE, 40 * ONE) for _ in range(n)]
        mx, terms, lo, hi = g.block(scores)
        true = math.fsum(2.0 ** ((s - mx) / ONE) for s in scores) * 4096
        assert lo <= true * (1 + 1e-12), "local lower bound wrong"
        assert hi >= true * (1 - 1e-12), "local upper bound wrong"
        assert sum(terms) == lo
        d = -rng.choice([rng.randint(0, 50 * ONE), rng.randint(0, 40) * ONE, rng.randint(0, 900) * 1024])
        for local, up in ((lo, False), (hi, True)):
            got = g.align(local, d, up)
            real = local * 2.0 ** (d / ONE) * 16          # 16 = 2**guard
            assert (got >= real * (1 - 1e-12)) if up else (got <= real * (1 + 1e-12)), "alignment bound wrong"
    print(f"block unit: {cases} blocks, local and alignment bounds hold")


def check_output(cases):
    """With nothing skipped, the integer output must be close to floating-point attention."""
    rng = random.Random(2)
    worst = 0.0
    for i in range(cases):
        g = Golden(Config())
        n = rng.randint(1, 300)
        scores = random_scores(rng, n, KINDS[i % len(KINDS)])
        values = [[rng.randint(-128, 127) for _ in range(4)] for _ in range(n)]
        if i % 10 == 0:
            values = [[-128, 127, -128, 127] for _ in range(n)]
        out = g.attend(scores, values, 0)["out"]
        peak = max(scores)
        w = np.array([2.0 ** ((s - peak) / ONE) for s in scores])
        want = w @ np.array(values, float) / w.sum()
        worst = max(worst, float(np.abs(np.array(out) / 256 - want).max()))
    assert worst < 3.0, worst
    print(f"output: {cases} queries without skipping, largest error {worst:.2f} value steps (range -128..127)")


def check_hand_cases():
    g = Golden(Config())
    flat = [5 * ONE] * 64
    vals = [[i - 32] for i in range(64)]
    r = g.attend(flat, vals, eps_to_q(0.01))
    assert r["skipped"] == [] and r["out"] == [-128]         # mean of -32..31 is -0.5, times 256
    one = [0] * 64 ; one[63] = 40 * ONE                       # newest token takes everything
    r = g.attend(one, [[100]] * 63 + [[-7]], eps_to_q(0.01))
    assert r["skipped"] == [2, 1, 0] and r["out"] == [-7 * 256]
    old = [0] * 64 ; old[5] = 40 * ONE                        # an old token takes everything: must be read
    r = g.attend(old, [[0]] * 5 + [[99]] + [[0]] * 58, eps_to_q(0.05))
    assert 0 not in r["skipped"] and r["out"] == [99 * 256]
    assert eps_to_q(0.01) == 655 and 655 / 65536 <= 0.01
    q = [127] * 64 ; k = [-128] * 64
    assert score(q, k, 1 << 15, 15) == -127 * 128 * 64
    for sq, sk in ((3.0, 4.0), (25.0, 25.0), (200.0, 90.0), (0.7, 1.1)):
        m, ps = head_scale(sq, sk, 64)
        want = math.log2(math.e) / (sq * sk * 8) * ONE
        assert abs(m / 2 ** ps - want) / want < 2 ** -15
    print("hand cases: pass")


def compare_with_float_rule():
    """How much skipping does the hardware arithmetic give up against the earlier rule?"""
    try:
        from real_test import skip_blocks
    except ImportError:
        print("comparison skipped: real_test.py not in this folder")
        return
    rng = random.Random(3)
    data = []
    for i in range(400):
        scores = random_scores(rng, rng.randint(256, 512), ["wide", "sink", "falling"][i % 3])
        data.append(scores)
    print("\nshare of older blocks skipped on synthetic scores:")
    print(f"{'arithmetic':34s}{'eps 0.1%':>10s}{'eps 1%':>10s}{'eps 5%':>10s}")
    rows = [("earlier float rule, 12-bit block", None)] + [(f"golden, {g} guard bits", g) for g in (0, 2, 4, 6)]
    for name, guard in rows:
        tot = np.zeros(3); older = 0
        for scores in data:
            t = len(scores) - 1
            older += len(scores) // 16 - 1
            if guard is None:
                x = np.array(scores) / ONE * math.log(2)
                tot += skip_blocks(x, t, 12, "block", False)[0]
            else:
                g = Golden(Config(guard=guard))
                tot += [len(g.attend(scores, None, eps_to_q(e))["skipped"]) for e in (0.001, 0.01, 0.05)]
        print(f"{name:34s}" + "".join(f"{100 * v / older:9.2f}%" for v in tot))


if __name__ == "__main__":
    check_table()
    check_hand_cases()
    check_block_unit(20000)
    check_bounds(4000)
    check_output(600)
    compare_with_float_rule()
    print("\nALL GOLDEN MODEL CHECKS PASSED")
