#!/usr/bin/env python3
"""Prepare real queries for the power run.   Run in the normal terminal (needs numpy):

    python3 power/make_images.py                 # 6 queries with 256 or more tokens
    python3 power/make_images.py --count 3 --minlen 400

For each chosen query it writes  power/out/img_<id>.hex  (the memory the chip reads: one byte per line)
and one line in  power/out/queries.txt:   id  tokens  scale_m  scale_ps  eps0  eps1  eps5
The memory layout follows the AXI wrapper: query at 0x0000, keys at 0x0400, values at 0x8400.
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
from golden import Config, Golden, eps_to_q                    # same model and conversion the real-query test uses

QUERY, KEYS, VALUES, SIZE = 0x0000, 0x0400, 0x8400, 0x11000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default=os.path.join(ROOT, "model", "real_queries.npz"))
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--minlen", type=int, default=256, help="only queries with at least this many tokens")
    ap.add_argument("--pool", type=int, default=600, help="how many long queries to score for skipping")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    z = dict(np.load(a.queries))                  # read every array from disk once, not on every access
    pos = z["pos"]
    cand = np.nonzero(pos + 1 >= a.minlen)[0]
    if len(cand) < a.count:
        sys.exit(f"only {len(cand)} queries have {a.minlen} or more tokens")
    # Rank a spread of long queries by how many blocks the reference model skips at a 5% limit, then
    # take queries evenly along that ranking, so the runs cover little, typical and heavy skipping.
    pool = cand[np.linspace(0, len(cand) - 1, min(a.pool, len(cand))).astype(int)]
    gold = Golden(Config(read_first=False))
    skips = []
    for i in pool:
        e, n = int(z["entry"][i]), int(pos[i]) + 1
        keys = z["keys"][e, :n].astype(np.int64)
        vals = z["values"][e, :n].astype(np.int64)
        scores = [int(x) for x in ((keys @ z["q"][i].astype(np.int64)) * int(z["m"][e])) >> int(z["ps"][e])]
        skips.append(len(gold.attend(scores, vals, eps_to_q(0.05), trace=True)["skipped"]))
        if len(skips) % 100 == 0:
            print(f"  scored {len(skips)}/{len(pool)} queries ...", flush=True)
    order = np.argsort(skips, kind="stable")
    pick = order[np.linspace(0, len(pool) - 1, a.count).astype(int)]
    chosen = pool[pick]
    skip_of = dict(zip(chosen, np.array(skips)[pick]))

    lines = []
    for k, i in enumerate(chosen):
        e, n = int(z["entry"][i]), int(pos[i]) + 1
        mem = np.zeros(SIZE, np.uint8)
        mem[QUERY:QUERY + 64] = z["q"][i].view(np.uint8)
        mem[KEYS:KEYS + 64 * n] = z["keys"][e, :n].reshape(-1).view(np.uint8)
        mem[VALUES:VALUES + 64 * n] = z["values"][e, :n].reshape(-1).view(np.uint8)
        with open(os.path.join(a.out, f"img_{k}.hex"), "w") as f:
            f.write("\n".join(f"{b:02x}" for b in mem) + "\n")
        m, ps = int(z["m"][e]), int(z["ps"][e])
        assert 0 <= m < 65536 and 0 <= ps < 64, "scale does not fit the registers"
        eps = [eps_to_q(x) for x in (0.0, 0.01, 0.05)]
        lines.append(f"{k} {n} {m} {ps} {eps[0]} {eps[1]} {eps[2]}")
        print(f"query {k}: input index {i}, {n} tokens, {n // 16} blocks, reference skips {skip_of[i]} at a 5% limit")
    with open(os.path.join(a.out, "queries.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("written to", a.out)


if __name__ == "__main__":
    main()
