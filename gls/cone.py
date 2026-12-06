#!/usr/bin/env python3
"""Print the logic that drives a net in a gate-level netlist.
usage: cone.py netlist.nl.v "net name substring" [depth]      e.g.  cone.py boundkv_axi.nl.v "bm_lo[17]" 5"""
import re, sys
text = open(sys.argv[1], errors="replace").read()
key, depth = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4
OUT = {"X", "Y", "Q", "Q_N", "COUT", "SUM", "HI", "LO", "GCLK"}
cells, drv = [], {}
for m in re.finditer(r"\b(sky130_fd_sc_hd__\w+)\s+(\S+)\s*\((.*?)\)\s*;", text, re.S):
    typ, name, body = m.groups()
    pins = {p: n.strip() for p, n in re.findall(r"\.(\w+)\s*\(([^)]*)\)", body)}
    cells.append((typ, name, pins))
    for p, n in pins.items():
        if p in OUT: drv[n] = (typ, name, pins)
print(len(cells), "cells")
norm = lambda x: re.sub(r"\s+", "", x)
cands = [n for n in drv if norm(key) in norm(n)]
if not cands:
    print("no net containing", key); sys.exit(1)
net = sorted(cands, key=len)[0]
print("net:", net)
seen = set()
def show(n, d, ind):
    if n not in drv: print(ind + n + "   [port / constant / no driver]"); return
    typ, name, pins = drv[n]
    short = typ.replace("sky130_fd_sc_hd__", "")
    ins = {p: v for p, v in pins.items() if p not in OUT}
    auto = bool(re.fullmatch(r"_\d+_", n))
    print(f"{ind}{n if not auto else '(wire)'} <= {short}   inputs: " + ", ".join(f"{p}={v if not re.fullmatch(r'_\d+_', v) else '(wire)'}" for p, v in ins.items()))
    if short.startswith(("dfxtp", "dfrtp", "edfxtp", "sdf")) and d < depth - 0:
        pass
    if d >= depth or n in seen: return
    seen.add(n)
    for p, v in ins.items():
        if p == "CLK": continue
        show(v, d + 1, ind + "   ")
show(net, 0, "")
