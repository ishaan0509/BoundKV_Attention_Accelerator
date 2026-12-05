#!/usr/bin/env python3
"""Plant one bug at a time in a COPY of the RTL and run the same proofs as prove_all.py.
A bug counts as caught only if a proof task reports a failing assertion.
  "from reset"  = the tool produced a real failing run starting at reset
  "induction"   = the proof no longer holds (the bug lies deeper than the short search)"""
import os, re, shutil, subprocess, sys, tempfile, time

here = os.path.dirname(os.path.abspath(__file__))
solver = sys.argv[1] if len(sys.argv) > 1 else "yices"
BUGS = [
 # design,       file,           what,                                  old, new
 ("exp_weight", "exp_weight.v", "upper table entry not raised",
  "rom_up + {12'd0, |x_up[5:0]}", "rom_up"),
 ("exp_weight", "exp_weight.v", "upper exponent rounded down",
  "x_lo + {{(XW-1){1'b0}}, |in_d[9:0]}", "x_lo"),
 ("block_mass", "block_mass.v", "upper term rounded down",
  "up_floor + {12'd0, up_lost}", "up_floor"),
 ("block_mass", "block_mass.v", "largest score compared as unsigned",
  "in_score > largest", "$unsigned(in_score) > $unsigned(largest)"),
 ("budget_gate", "budget_gate.v", "skipped mass rounded down on a raise",
  "s_floor + {{(MW-1){1'b0}}, s_lost}", "s_floor"),
 ("budget_gate", "budget_gate.v", "seen mass not lowered on a raise",
  "<= out_z >> rs;", "<= out_z;"),
 ("budget_gate", "budget_gate.v", "upper block mass rounded down",
  "p_up[MW-1:0] + {{(MW-1){1'b0}}, p_lost}", "p_up[MW-1:0]"),
 ("budget_gate", "budget_gate.v", "forced blocks may be skipped",
  "!forced && fits", "fits"),
 ("budget_gate", "budget_gate.v", "test forgets earlier skipped mass",
  "{s_next, 16'd0} <=", "{1'b0, e_up, 16'd0} <="),
 ("budget_gate", "budget_gate.v", "test looser by one unit",
  "<= {1'b0, prod};", "<= {1'b0, prod} + 1'b1;"),
 ("budget_gate", "budget_gate.v", "reference rounded down",
  None, None),
 ("budget_gate", "budget_gate.v", "limit re-read on every block",
  "if (in_first)\n                    eps <= eps_q;", "eps <= eps_q;"),
]
TASKS = {"exp_weight": ["prove"], "block_mass": ["prove"],
         "budget_gate": ["core", "range", "contrib", "guarantee"]}
missed = []
for design, fname, what, old, new in BUGS:
    tmp = tempfile.mkdtemp(prefix="bug_")
    shutil.copytree(os.path.join(here, "..", "rtl"), tmp + "/rtl")
    os.makedirs(tmp + "/formal")
    for f in os.listdir(here):
        if f.endswith((".v", ".vh", ".sby")):
            shutil.copy(os.path.join(here, f), tmp + "/formal")
    path = f"{tmp}/rtl/{fname}"
    src = open(path).read()
    if old is None:                       # drop the "+ 1 if any low bit" of need
        src, n = re.subn(r"(wire signed \[EW-1:0\] need = [^;]*?)\s*\+[^;]*;", r"\1;", src)
    else:
        n = src.count(old)
        src = src.replace(old, new)
    if n != 1:
        sys.exit(f"FAIL: could not plant '{what}' (found {n} places)")
    open(path, "w").write(src)
    cfg = f"{tmp}/formal/{design}.sby"
    text = open(cfg).read().replace("smtbmc yices", f"smtbmc {solver}")
    open(cfg, "w").write(text)
    start, verdict = time.time(), None
    for task in TASKS[design]:
        try:
            r = subprocess.run(["sby", "-f", f"{design}.sby", task], cwd=tmp + "/formal",
                               capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            continue
        if "Assert failed" in r.stdout:
            how = "from reset" if re.search(r"returned FAIL for basecase", r.stdout) else "induction"
            verdict = f"caught ({how}, task {task})"
            break
    print(f"{design:12s} {what:38s} {verdict or 'MISSED':36s} {time.time() - start:6.1f} s", flush=True)
    if verdict is None:
        missed.append(what)
    shutil.rmtree(tmp, ignore_errors=True)
print()
if missed:
    sys.exit("PLANTED BUGS: missed " + "; ".join(missed))
print(f"PLANTED BUGS: all {len(BUGS)} caught")
