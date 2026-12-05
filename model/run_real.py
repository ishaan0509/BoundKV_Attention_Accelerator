#!/usr/bin/env python3
"""Run real queries (from export_queries.py) through the Verilog accelerator and check
every run against the golden model.

    python3 run_real.py                  # all queries in real_queries.npz
    python3 run_real.py --every 20       # quick try: every 20th query

Needs numpy and verilator. Builds the simulator in tb/obj_real.
"""
import argparse, json, math, os, subprocess, sys, tempfile, time
from multiprocessing import get_context

import numpy as np

from golden import Config, Golden, eps_to_q

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OBJ = os.path.join(ROOT, "tb", "obj_real")
RTL = ["dot_product", "score_scale", "exp_rom", "exp_weight", "block_mass",
       "budget_gate", "value_acc", "divider", "boundkv_top"]
SETTINGS = [("no skipping", 0.0, False),
            ("eps 0.1%", 0.001, False), ("eps 1%", 0.01, False), ("eps 5%", 0.05, False),
            ("eps 0.1%, first", 0.001, True), ("eps 1%, first", 0.01, True), ("eps 5%, first", 0.05, True)]
SUMS = ("older", "skipped", "blocks", "key_beats", "value_beats", "cycles", "violations")
DATA = {}


def build():
    cmd = ["verilator", "--cc", "--exe", "--build", "-j", "0", "-O3", "--timescale", "1ns/1ps",
           "--top-module", "boundkv_top", "--Mdir", OBJ, "-o", "real_run", "-CFLAGS", "-O2"]
    cmd += [os.path.join(ROOT, "rtl", f"{n}.v") for n in RTL] + [os.path.join(ROOT, "tb", "real_run.cpp")]
    print("building the simulator ...", flush=True)
    try:
        done = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        sys.exit('verilator not found. Run:  export PATH="$PATH:$HOME/oss-cad-suite/bin"')
    if done.returncode:
        sys.exit(done.stdout[-3000:] + done.stderr[-3000:])
    return os.path.join(OBJ, "real_run")


def work(job):
    binary, chosen = job
    d = DATA
    with tempfile.TemporaryDirectory() as tmp:
        fin, fout = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.bin")
        with open(fin, "wb") as f:
            for i in chosen:
                e, n = d["entry"][i], int(d["pos"][i]) + 1
                np.array([n, d["m"][e], d["ps"][e], len(SETTINGS)], np.int32).tofile(f)
                d["q"][i].tofile(f)
                d["keys"][e, :n].tofile(f)
                d["values"][e, :n].tofile(f)
                np.array([[eps_to_q(eps), first] for _, eps, first in SETTINGS], np.int32).tofile(f)
        done = subprocess.run([binary, fin, fout], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stderr)
        raw = np.fromfile(fout, np.int32)

    gold = [Golden(Config(read_first=False)), Golden(Config(read_first=True))]
    tot = [dict.fromkeys(SUMS, 0) for _ in SETTINGS]
    worst = [0.0] * len(SETTINGS)
    err = [[] for _ in SETTINGS]
    bad, at = [], 0
    for i in chosen:
        e, n = d["entry"][i], int(d["pos"][i]) + 1
        keys = d["keys"][e, :n].astype(np.int64)
        values = d["values"][e, :n].astype(np.int64)
        dots = keys @ d["q"][i].astype(np.int64)
        scores = [int(x) for x in (dots * int(d["m"][e])) >> int(d["ps"][e])]
        x8 = dots / (d["sq"][e] * d["sk"][e] * 8.0)                  # exact attention on int8 data
        a8 = np.exp(x8 - x8.max()); a8 /= a8.sum()
        want = a8 @ values
        xl = np.array(scores) / 65536 * math.log(2)                  # attention as the hardware defines it
        al = np.exp(xl - xl.max()); al /= al.sum()
        older = n // 16 - 1
        for s, (_, eps, first) in enumerate(SETTINGS):
            cycles, kb, vb, blocks, skipped, error, nreq = (int(x) for x in raw[at:at + 7])
            at += 7
            requests = raw[at:at + nreq].tolist(); at += nreq
            out = raw[at:at + 64].tolist(); at += 64
            # skip decisions are taken from what the Verilog actually asked memory for
            had_keys = [(r >> 8) & 255 for r in requests if not r >> 16]
            had_values = {(r >> 8) & 255 for r in requests if r >> 16}
            skipped_blocks = [b for b in had_keys if b not in had_values]
            omitted = float(sum(al[16 * b:16 * b + 16].sum() for b in skipped_blocks))
            ref = gold[first].attend(scores, values, eps_to_q(eps), trace=True)
            expect = []
            for step in ref["trace"]:
                b = step["block"]
                count = min(16, n - 16 * b)
                expect.append(b << 8 | count)
                if not step["skip"]:
                    expect.append(1 << 16 | b << 8 | count)
            if (out != ref["out"] or requests != expect or error or blocks != len(ref["trace"])
                    or skipped != len(ref["skipped"]) or skipped != len(skipped_blocks) or kb != 8 * n):
                bad.append(f"query {i}, {SETTINGS[s][0]}: error flags {error}, "
                           f"{sum(a != b for a, b in zip(out, ref['out']))} outputs differ")
            t = tot[s]
            t["older"] += older; t["skipped"] += skipped; t["blocks"] += blocks
            t["key_beats"] += kb; t["value_beats"] += vb; t["cycles"] += cycles
            t["violations"] += omitted > eps_to_q(eps) / 65536 + 1e-12
            worst[s] = max(worst[s], omitted)
            err[s].append(100 * np.linalg.norm(np.array(out) / 256 - want) / np.linalg.norm(want))
    assert at == len(raw), "result file has the wrong length"
    return len(chosen), tot, worst, err, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default=os.path.join(HERE, "real_queries.npz"))
    ap.add_argument("--every", type=int, default=1, help="use only every N-th query")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", default=os.path.join(HERE, "real_hw_results.json"))
    args = ap.parse_args()

    if not os.path.exists(args.queries):
        sys.exit(f"{args.queries} not found: run export_queries.py first")
    with np.load(args.queries) as z:
        DATA.update({k: z[k] for k in z.files})
    binary = build()
    chosen = np.arange(0, len(DATA["pos"]), args.every)
    parts = [p for p in np.array_split(chosen, min(len(chosen), max(40, args.jobs * 8))) if len(p)]
    total = [dict.fromkeys(SUMS, 0) for _ in SETTINGS]
    worst = [0.0] * len(SETTINGS)
    err = [[] for _ in SETTINGS]
    bad, finished, t0 = [], 0, time.time()
    with get_context("fork").Pool(args.jobs) as pool:                # fork: workers share the data
        for k, (count, tot, w, e, b) in enumerate(pool.imap_unordered(work, [(binary, p) for p in parts])):
            finished += count
            bad += b
            for s in range(len(SETTINGS)):
                for key in SUMS:
                    total[s][key] += tot[s][key]
                worst[s] = max(worst[s], w[s])
                err[s] += e[s]
            if (k + 1) % max(1, len(parts) // 10) == 0 or k + 1 == len(parts):
                print(f"  {finished}/{len(chosen)} queries ({time.time() - t0:.0f} s)", flush=True)

    base = total[0]
    runs = len(chosen) * len(SETTINGS)
    pct = lambda new, old: 100 * (1 - new / old)
    print(f"\nModel: {DATA['model']}   text: {DATA['text']}   queries {len(chosen)}   Verilog runs {runs}")
    print(f"\n{'setting':17s}{'older value':>12s}{'value bytes':>13s}{'all bytes':>11s}{'cycles per':>12s}"
          f"{'cycles':>8s}{'worst omitted':>15s}{'output error %':>17s}")
    print(f"{'':17s}{'skipped':>12s}{'saved':>13s}{'saved':>11s}{'query':>12s}{'saved':>8s}"
          f"{'weight':>15s}{'median / 95th':>17s}")
    rows = []
    for s, (name, eps, first) in enumerate(SETTINGS):
        t = total[s]
        row = dict(setting=name, eps=eps, read_first=first,
                   older_skipped=100 * t["skipped"] / t["older"],
                   value_bytes_saved=pct(t["value_beats"], base["value_beats"]),
                   all_bytes_saved=pct(t["key_beats"] + t["value_beats"], base["key_beats"] + base["value_beats"]),
                   cycles_per_query=t["cycles"] / len(chosen), cycles_saved=pct(t["cycles"], base["cycles"]),
                   worst_omitted=100 * worst[s], violations=int(t["violations"]),
                   error_median=float(np.median(err[s])), error_p95=float(np.percentile(err[s], 95)))
        rows.append(row)
        print(f"{name:17s}{row['older_skipped']:11.1f}%{row['value_bytes_saved']:12.1f}%"
              f"{row['all_bytes_saved']:10.1f}%{row['cycles_per_query']:12.0f}{row['cycles_saved']:7.1f}%"
              f"{row['worst_omitted']:14.3f}%{row['error_median']:9.2f} / {row['error_p95']:5.2f}")
    violations = sum(r["violations"] for r in rows)
    print(f"\nVerilog differs from the golden model in {len(bad)} of {runs} runs")
    for line in bad[:5]:
        print("   ", line)
    print(f"Runs where the skipped attention weight exceeded the limit: {violations}")

    ref = os.path.join(HERE, "golden_results.json")
    if args.every == 1 and os.path.exists(ref):
        g = json.load(open(ref))
        if g.get("model") == str(DATA["model"]) and g.get("samples") == len(chosen):
            old = g["skip_percent"][1] + g["skip_percent"][3]
            new = [r["older_skipped"] for r in rows[1:]]
            gap = max(abs(a - b) for a, b in zip(old, new))
            print(f"Largest difference from the skip rates golden_real.py reported: {gap:.2f} points")

    verdict = "PASS" if not bad and not violations else "FAIL"
    print(f"\nREAL DATA ON THE VERILOG: {verdict}")
    json.dump({"model": str(DATA["model"]), "text": str(DATA["text"]), "queries": len(chosen),
               "runs": runs, "mismatches": len(bad), "rows": rows, "verdict": verdict},
              open(args.out, "w"), indent=1)
    print("saved", args.out)
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
