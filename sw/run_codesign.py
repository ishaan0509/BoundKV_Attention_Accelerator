#!/usr/bin/env python3
"""Hardware-software co-design run on real queries.

Software (this script and boundkv_driver) loads each KV cache into the simulated chip's
memory and runs queries through the registers. Every result is compared with
model/golden.py. Then the same queries are repeated with slower memory.

    python3 run_codesign.py                # all queries in ../model/real_queries.npz
    python3 run_codesign.py --every 20     # quick try

Needs numpy and verilator.
"""
import argparse, json, os, sys, time
from multiprocessing import get_context

import numpy as np

from boundkv_driver import BoundKV, KVCache, DIM
from sim_bus import SimBus, build
from golden import Config, Golden, eps_to_q, head_scale      # path set by boundkv_driver

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = [0.0, 0.001, 0.01, 0.05]
NAMES = ["no skipping", "eps 0.1%", "eps 1%", "eps 5%"]
LATENCIES = [0, 20, 50, 100, 200]
DATA = {}


def work(job):
    binary, chosen, sweep = job
    d = DATA
    bus = SimBus(binary)
    acc = BoundKV(bus, query_addr=0x100)
    cache = KVCache(bus, key_base=0x10000, value_base=0x80000)
    gold = Golden(Config())
    cycles = {}                      # (latency, setting) -> [sum, count]
    stats = np.zeros((len(EPS), 4), np.int64)                 # skipped, blocks, key beats, value beats
    runs, bad, loaded = 0, [], None
    for i in chosen:
        e, n = int(d["entry"][i]), int(d["pos"][i]) + 1
        if e != loaded:
            cache.load_raw(d["keys"][e].tobytes(), d["values"][e].tobytes())
            loaded = e
        m, ps = head_scale(float(d["sq"][e]), float(d["sk"][e]), DIM)       # software's job
        if (m, ps) != (int(d["m"][e]), int(d["ps"][e])):
            bad.append(f"query {i}: score scale differs from the exported one")
        dots = d["keys"][e, :n].astype(np.int64) @ d["q"][i].astype(np.int64)
        scores = [int(x) for x in (dots * m) >> ps]
        values = d["values"][e, :n].astype(np.int64)
        query = d["q"][i].tolist()
        refs = [gold.attend(scores, values, eps_to_q(x)) for x in EPS]
        for latency in LATENCIES if i in sweep else LATENCIES[:1]:
            bus.memory_timing(latency)
            for s, eps in enumerate(EPS):
                r = acc.run(query, cache, m, ps, eps_to_q(eps), tokens=n)
                ref = refs[s]
                runs += 1
                blocks = (n + 15) // 16
                read = sum(min(16, n - 16 * b) for b in range(blocks) if b not in ref["skipped"])
                if (r.out != ref["out"] or r.skipped != len(ref["skipped"]) or r.blocks != blocks
                        or r.key_beats != 8 * n or r.value_beats != 8 * read or r.score_clipped):
                    bad.append(f"query {i}, {NAMES[s]}, latency {latency}: "
                               f"{sum(a != b for a, b in zip(r.out, ref['out']))} outputs differ")
                if latency == 0:
                    stats[s] += (r.skipped, r.blocks, r.key_beats, r.value_beats)
                if i in sweep:
                    c = cycles.setdefault((latency, s), [0, 0])
                    c[0] += r.cycles; c[1] += 1
                if latency == 0:
                    c = cycles.setdefault(("all", s), [0, 0])
                    c[0] += r.cycles; c[1] += 1
    violations = bus.violations()
    bus.close()
    return len(chosen), runs, cycles, stats, violations, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default=os.path.join(HERE, "..", "model", "real_queries.npz"))
    ap.add_argument("--every", type=int, default=1, help="use only every N-th query")
    ap.add_argument("--sweep-every", type=int, default=4,
                    help="of those, every N-th is repeated with slow memory")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", default=os.path.join(HERE, "codesign_results.json"))
    args = ap.parse_args()
    if not os.path.exists(args.queries):
        sys.exit(f"{args.queries} not found: run model/export_queries.py first")
    with np.load(args.queries) as z:
        DATA.update({k: z[k] for k in z.files})
    print("building the simulated chip ...", flush=True)
    binary = build()
    chosen = list(range(0, len(DATA["pos"]), args.every))
    sweep = frozenset(chosen[::args.sweep_every])
    chosen.sort(key=lambda i: (int(DATA["entry"][i]), i))        # load each cache only once
    parts = [p.tolist() for p in np.array_split(chosen, min(len(chosen), max(40, args.jobs * 8))) if len(p)]
    total, stats = {}, np.zeros((len(EPS), 4), np.int64)
    finished = runs = violations = 0
    bad, t0 = [], time.time()
    with get_context("fork").Pool(args.jobs) as pool:
        jobs = [(binary, p, sweep) for p in parts]
        for k, (count, r, cycles, st, v, b) in enumerate(pool.imap_unordered(work, jobs)):
            finished += count; runs += r; violations += v; bad += b; stats += st
            for key, (a, n) in cycles.items():
                t = total.setdefault(key, [0, 0]); t[0] += a; t[1] += n
            if (k + 1) % max(1, len(parts) // 10) == 0 or k + 1 == len(parts):
                print(f"  {finished}/{len(chosen)} queries ({time.time() - t0:.0f} s)", flush=True)

    mean = lambda key: total[key][0] / total[key][1]
    print(f"\nModel: {DATA['model']}   text: {DATA['text']}")
    print(f"queries {len(chosen)} (slow-memory sweep on {len(sweep)})   runs through the driver {runs}")
    print(f"\nAll queries, memory without extra delay")
    print(f"{'setting':14s}{'blocks skipped':>16s}{'bytes saved':>13s}{'cycles per query':>18s}{'saved':>8s}")
    rows = []
    for s, name in enumerate(NAMES):
        bytes_saved = 100 * (1 - (stats[s, 2] + stats[s, 3]) / (stats[0, 2] + stats[0, 3]))
        row = dict(setting=name, blocks_skipped=100 * stats[s, 0] / stats[s, 1], bytes_saved=bytes_saved,
                   cycles=mean(("all", s)), cycles_saved=100 * (1 - mean(("all", s)) / mean(("all", 0))))
        rows.append(row)
        print(f"{name:14s}{row['blocks_skipped']:15.1f}%{bytes_saved:12.1f}%{row['cycles']:18.0f}"
              f"{row['cycles_saved']:7.1f}%")
    print(f"\nSlow memory: extra cycles before each burst ({len(sweep)} queries)")
    print(f"{'extra delay':12s}{'cycles, no skipping':>21s}" + "".join(f"{'saved ' + n:>16s}" for n in NAMES[1:]))
    sweep_rows = []
    for latency in LATENCIES:
        base = mean((latency, 0))
        saved = [100 * (1 - mean((latency, s)) / base) for s in range(1, len(EPS))]
        sweep_rows.append(dict(latency=latency, cycles_no_skip=base, saved=saved))
        print(f"{latency:<12d}{base:21.0f}" + "".join(f"{x:15.1f}%" for x in saved))
    print(f"\nRuns that differ from the golden model: {len(bad)} of {runs}")
    for line in bad[:5]:
        print("   ", line)
    print(f"Protocol violations seen on the memory port: {violations}")
    verdict = "PASS" if not bad and not violations else "FAIL"
    print(f"\nCO-DESIGN RUN: {verdict}")
    json.dump({"model": str(DATA["model"]), "text": str(DATA["text"]), "queries": len(chosen),
               "sweep_queries": len(sweep), "runs": runs, "mismatches": len(bad),
               "violations": violations, "rows": rows, "sweep": sweep_rows, "verdict": verdict},
              open(args.out, "w"), indent=1)
    print("saved", args.out)
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
