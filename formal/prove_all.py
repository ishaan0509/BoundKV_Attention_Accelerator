#!/usr/bin/env python3
"""Run every formal proof and cover.  Usage:  python3 prove_all.py [solver]
solver: yices (default), z3, boolector or bitwuzla"""
import os, shutil, subprocess, sys, time

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
solver = sys.argv[1] if len(sys.argv) > 1 else "yices"
if not shutil.which("sby"):
    sys.exit("FAIL: 'sby' not found. Add OSS CAD Suite to PATH first.")
if subprocess.run([sys.executable, "check_table.py"]).returncode:
    sys.exit("FAIL: table check")

jobs = [("exp_weight", "prove"), ("exp_weight", "cover"),
        ("block_mass", "prove"), ("block_mass", "cover"),
        ("budget_gate", "core"), ("budget_gate", "range"), ("budget_gate", "contrib"),
        ("budget_gate", "guarantee"), ("budget_gate", "cover")]
os.makedirs("work", exist_ok=True)
failed = []
for design, task in jobs:
    text = open(f"{design}.sby").read().replace("smtbmc yices", f"smtbmc {solver}")
    text = text.replace("\n../rtl/", f"\n{here}/../rtl/").replace("\nexp_ref.v", f"\n{here}/exp_ref.v")
    text = text.replace(f"\n{design}_formal.vh", f"\n{here}/{design}_formal.vh")
    cfg = f"work/{design}.sby"
    open(cfg, "w").write(text)
    start = time.time()
    r = subprocess.run(["sby", "-f", cfg, task], capture_output=True, text=True)
    done = [l for l in r.stdout.splitlines() if " DONE (" in l]
    verdict = done[-1].split("DONE ")[1] if done else "no result"
    print(f"{design:12s} {task:10s} {verdict:22s} {time.time() - start:6.1f} s", flush=True)
    if r.returncode or "PASS" not in verdict:
        failed.append(f"{design} {task}")
        print("\n".join(l for l in r.stdout.splitlines() if "rror" in l or "failed" in l)[:2000])
print()
if failed:
    sys.exit("FORMAL: FAIL in " + ", ".join(failed))
print("FORMAL: ALL PROOFS AND COVERS PASS")
