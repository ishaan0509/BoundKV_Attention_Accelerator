#!/usr/bin/env python3
"""Exact check, integers only, that rtl/exp_rom.v holds floor(2**(f/64) * 4096).

    t <= 2**(f/64) * 4096   exactly when   t**64 <= 2**(f + 12*64)
"""
import os, re, sys

rom = open(os.path.join(os.path.dirname(__file__), "..", "rtl", "exp_rom.v")).read()
table = {int(f): int(v) for f, v in re.findall(r"6'd(\d+)\s*:\s*value\s*=\s*13'd(\d+)", rom)}
for v in re.findall(r"default\s*:\s*value\s*=\s*13'd(\d+)", rom):
    table.setdefault(63, int(v))                 # the generator writes entry 63 as the default
if sorted(table) != list(range(64)) or len(re.findall(r"value\s*=", rom)) != 64:
    sys.exit(f"FAIL: expected 64 table entries, found {len(table)}")
for f, lo in table.items():
    limit = 1 << (f + 12 * 64)
    if not (lo ** 64 <= limit < (lo + 1) ** 64):
        sys.exit(f"FAIL: entry {f} = {lo} is not the floor")
    up = lo + (f != 0)
    if not ((up - 1) ** 64 < limit <= up ** 64):
        sys.exit(f"FAIL: entry {f}: {up} is not the ceiling")
    if not (lo <= up <= 8191):
        sys.exit(f"FAIL: entry {f} out of range")
if table[0] != 4096:
    sys.exit("FAIL: entry 0 must be exactly 1.0")
print("TABLE PROOF: all 64 entries are the exact floor, and floor+1 (except f=0) the exact ceiling")
