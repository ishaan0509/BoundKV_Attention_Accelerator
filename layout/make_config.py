#!/usr/bin/env python3
"""Writes ../config_chip.json, the LibreLane settings for the whole accelerator.
Extra settings you added for the first block (../config.json) are carried over."""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = ["dot_product", "score_scale", "exp_rom", "exp_weight", "block_mass",
       "budget_gate", "value_acc", "divider", "boundkv_top", "boundkv_axi"]
missing = [n for n in RTL if not os.path.exists(os.path.join(ROOT, "rtl", n + ".v"))]
if missing:
    sys.exit("missing RTL files: " + ", ".join(missing))

carried = {}
first = os.path.join(ROOT, "config.json")
if os.path.exists(first):
    with open(first) as f:
        carried = json.load(f)
    for key in ("DESIGN_NAME", "VERILOG_FILES", "CLOCK_PORT", "CLOCK_PERIOD", "DIE_AREA",
                "CORE_AREA", "FP_SIZING", "FP_CORE_UTIL", "PL_TARGET_DENSITY_PCT"):
        carried.pop(key, None)

config = {
    "DESIGN_NAME": "boundkv_axi",
    "VERILOG_FILES": [f"dir::rtl/{n}.v" for n in RTL],
    "CLOCK_PORT": "clk",
    "CLOCK_PERIOD": 25,                 # ns. First measurement; we tighten or fix after it
    "FP_CORE_UTIL": 40,                 # leave room for wiring
    "PL_TARGET_DENSITY_PCT": 45,
}
config.update(carried)
with open(os.path.join(ROOT, "config_chip.json"), "w") as f:
    json.dump(config, f, indent=2)
    f.write("\n")
print(json.dumps(config, indent=2))
print("\ncarried over from config.json:", ", ".join(carried) if carried else "nothing")
print("wrote config_chip.json")
