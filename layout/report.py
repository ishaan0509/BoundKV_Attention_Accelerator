#!/usr/bin/env python3
"""Short summary of the newest LibreLane run of the whole accelerator."""
import glob, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def newest_run():
    runs = []
    for run in glob.glob(os.path.join(ROOT, "runs", "*")):
        resolved = os.path.join(run, "resolved.json")
        if os.path.exists(resolved):
            with open(resolved) as f:
                if json.load(f).get("DESIGN_NAME") == "boundkv_axi":
                    runs.append(run)
    if not runs:
        sys.exit("no run of boundkv_axi found under runs/")
    return max(runs, key=os.path.getmtime)


def metrics(run):
    final = os.path.join(run, "final", "metrics.json")
    if os.path.exists(final):
        with open(final) as f:
            return json.load(f), "final"
    steps = []
    for path in glob.glob(os.path.join(run, "*", "state_out.json")):
        number = re.match(r"(\d+)-", os.path.basename(os.path.dirname(path)))
        if number:
            steps.append((int(number.group(1)), path))
    if not steps:
        sys.exit(f"{run}: no results yet")
    path = max(steps)[1]
    with open(path) as f:
        return json.load(f).get("metrics", {}), "UNFINISHED, last step " + os.path.basename(os.path.dirname(path))


ROWS = [("die area (um2)", "design__die__area"),
        ("standard cell area (um2)", "design__instance__area__stdcell"),
        ("standard cells", "design__instance__count__stdcell"),
        ("utilisation", "design__instance__utilization"),
        ("wire length (um)", "route__wirelength"),
        ("worst setup slack, all corners (ns)", "timing__setup__ws"),
        ("  typical corner", "timing__setup__ws__corner:nom_tt_025C_1v80"),
        ("  slow corner", "timing__setup__ws__corner:nom_ss_100C_1v60"),
        ("setup violations", "timing__setup_vio__count"),
        ("worst hold slack (ns)", "timing__hold__ws"),
        ("hold violations", "timing__hold_vio__count"),
        ("max slew violations", "design__max_slew_violation__count"),
        ("max capacitance violations", "design__max_cap_violation__count"),
        ("routing DRC errors", "route__drc_errors"),
        ("Magic DRC errors", "magic__drc_error__count"),
        ("KLayout DRC errors", "klayout__drc_error__count"),
        ("LVS errors", "design__lvs_error__count"),
        ("antenna violating nets", "antenna__violating__nets"),
        ("total power estimate (W)", "power__total")]

run = newest_run()
data, state = metrics(run)
with open(os.path.join(run, "resolved.json")) as f:
    period = json.load(f).get("CLOCK_PERIOD")
print(f"run: {os.path.basename(run)}   results: {state}   clock period: {period} ns\n")
for label, key in ROWS:
    value = data.get(key, "n/a")
    print(f"{label:40s}{value:.4g}" if isinstance(value, float) else f"{label:40s}{value}")
for corner in ("nom_tt_025C_1v80", "nom_ss_100C_1v60"):
    ws = data.get(f"timing__setup__ws__corner:{corner}")
    if isinstance(ws, (int, float)) and period:
        print(f"estimated shortest period, {corner}: {float(period) - ws:.1f} ns "
              f"({1000 / (float(period) - ws):.0f} MHz)")
