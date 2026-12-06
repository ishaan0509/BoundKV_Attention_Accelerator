#!/usr/bin/env python3
"""Lays out the accelerator's blocks one at a time, then tries the whole chip once more
without the step that ran out of memory. Run inside the LibreLane shell, from ~/boundkv:

    python3 layout/blocks.py

Every job has a time limit; a job that fails does not stop the others. The summary is
rewritten after each job in layout/blocks_results.txt.
"""
import glob, json, os, re, shutil, signal, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = ["exp_rom", "exp_weight"]
NODLY = ["sky130_fd_sc_hd__clkdlybuf4s*"]
# name, source files (None = whole chip), core utilisation (%), time limit (min), clock (ns),
# extra settings, memory limit (GB of RAM + swap used by OpenROAD)
JOBS = [("divider", ["divider"], 25, 60, 25, {}, 14),
        ("score_scale", ["score_scale"], 30, 60, 25, {}, 14),
        ("block_mass", EXP + ["block_mass"], 35, 60, 25, {}, 14),
        ("budget_gate", EXP + ["budget_gate"], 35, 90, 25, {}, 14),
        ("value_acc", ["value_acc"], 35, 150, 25, {}, 14),
        ("chip_no_repair", None, 35, 150, 25, {"RUN_POST_GPL_DESIGN_REPAIR": False}, 14),
        # relaxed clock: timing repair has little to fix, so the flow should reach the end
        ("chip_60", None, 35, 300, 60, {}, 14),
        ("value_acc_60", ["value_acc"], 35, 240, 60, {}, 14),
        # whole chip, 60 ns, with the step that ran out of memory switched off
        ("chip_60_norepair", None, 35, 360, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False}, 14),
        # test: the repair step used clkdlybuf4s25_1 (a slow delay cell) as its fanout buffer.
        # Ban that cell family for the resizer and compare with the plain run at the same clock.
        ("divider_60", ["divider"], 25, 60, 60, {}, 14),
        ("divider_60_nodly", ["divider"], 25, 60, 60, {"EXTRA_EXCLUDED_CELLS": NODLY}, 14),
        # same conditions as the chip run (post-placement repair off), then the ban, then bigger margins
        ("div_c0", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False}, 14),
        ("div_c1", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "EXTRA_EXCLUDED_CELLS": NODLY}, 14),
        ("div_c2", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "EXTRA_EXCLUDED_CELLS": NODLY,
                                             "GRT_DESIGN_REPAIR_MAX_SLEW_PCT": 30, "GRT_DESIGN_REPAIR_MAX_CAP_PCT": 30}, 14),
        ("div_c3", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "EXTRA_EXCLUDED_CELLS": NODLY,
                                             "GRT_DESIGN_REPAIR_MAX_SLEW_PCT": 50, "GRT_DESIGN_REPAIR_MAX_CAP_PCT": 50}, 14),
        # div_c0..c3 turned out to be a null test: both repair steps were off, so the ban and the margins
        # had nothing to act on (all four gave identical numbers). div_g* switch the repair after
        # global routing ON (placement repair stays off, as on the chip). div_c1 is their baseline.
        ("div_g1", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "RUN_POST_GRT_DESIGN_REPAIR": True,
                                             "EXTRA_EXCLUDED_CELLS": NODLY}, 14),
        ("div_g2", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "RUN_POST_GRT_DESIGN_REPAIR": True,
                                             "EXTRA_EXCLUDED_CELLS": NODLY,
                                             "GRT_DESIGN_REPAIR_MAX_SLEW_PCT": 30, "GRT_DESIGN_REPAIR_MAX_CAP_PCT": 30}, 14),
        ("div_g3", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "RUN_POST_GRT_DESIGN_REPAIR": True,
                                             "EXTRA_EXCLUDED_CELLS": NODLY,
                                             "GRT_DESIGN_REPAIR_MAX_SLEW_PCT": 50, "GRT_DESIGN_REPAIR_MAX_CAP_PCT": 50}, 14),
        ("div_g4", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "RUN_POST_GRT_DESIGN_REPAIR": True,
                                             "EXTRA_EXCLUDED_CELLS": NODLY,
                                             "GRT_DESIGN_REPAIR_MAX_SLEW_PCT": 70, "GRT_DESIGN_REPAIR_MAX_CAP_PCT": 70}, 14),
        ("div_g5", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "RUN_POST_GRT_DESIGN_REPAIR": True,
                                             "EXTRA_EXCLUDED_CELLS": NODLY,
                                             "GRT_DESIGN_REPAIR_MAX_SLEW_PCT": 90, "GRT_DESIGN_REPAIR_MAX_CAP_PCT": 90}, 14),
        # same switches on the biggest block run so far: does the repair after routing fit in memory
        # and what does it cost in area? (compare with value_acc_60 in the earlier results files)
        ("va_g70", ["value_acc"], 35, 240, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "RUN_POST_GRT_DESIGN_REPAIR": True,
                                                "EXTRA_EXCLUDED_CELLS": NODLY,
                                                "GRT_DESIGN_REPAIR_MAX_SLEW_PCT": 70, "GRT_DESIGN_REPAIR_MAX_CAP_PCT": 70}, 14),
        ("va_g50", ["value_acc"], 35, 240, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "RUN_POST_GRT_DESIGN_REPAIR": True,
                                                "EXTRA_EXCLUDED_CELLS": NODLY,
                                                "GRT_DESIGN_REPAIR_MAX_SLEW_PCT": 50, "GRT_DESIGN_REPAIR_MAX_CAP_PCT": 50}, 14),
        # repair run AT the slow corner (instead of a big margin at the typical corner)
        ("div_s1", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "RUN_POST_GRT_DESIGN_REPAIR": True,
                                             "EXTRA_EXCLUDED_CELLS": NODLY, "DEFAULT_CORNER": "nom_ss_100C_1v60"}, 14),
        ("div_s2", ["divider"], 25, 60, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False, "RUN_POST_GRT_DESIGN_REPAIR": True,
                                             "EXTRA_EXCLUDED_CELLS": NODLY, "DEFAULT_CORNER": "nom_ss_100C_1v60",
                                             "GRT_DESIGN_REPAIR_MAX_SLEW_PCT": 30, "GRT_DESIGN_REPAIR_MAX_CAP_PCT": 30}, 14),
        ("value_acc_60_nodly", ["value_acc"], 35, 240, 60, {"EXTRA_EXCLUDED_CELLS": NODLY}, 14)]
DEFAULT = ["div_s1", "div_s2"]
ROWS = [("cells", "design__instance__count__stdcell"),
        ("cell area um2", "design__instance__area__stdcell"),
        ("die area um2", "design__die__area"),
        ("setup slack typ ns", "timing__setup__ws__corner:nom_tt_025C_1v80"),
        ("setup slack slow ns", "timing__setup__ws__corner:nom_ss_100C_1v60"),
        ("hold slack ns", "timing__hold__ws"),
        ("slew violations", "design__max_slew_violation__count"),
        ("  at typical corner", "design__max_slew_violation__count__corner:nom_tt_025C_1v80"),
        ("  at slowest corner", "design__max_slew_violation__count__corner:max_ss_100C_1v60"),
        ("cap violations", "design__max_cap_violation__count"),
        ("route DRC", "route__drc_errors"),
        ("Magic DRC", "magic__drc_error__count"),
        ("LVS errors", "design__lvs_error__count"),
        ("power W", "power__total")]


def write_config(name, files, util, clock, extra):
    if files is None:                                   # whole chip
        with open(os.path.join(ROOT, "config_chip.json")) as f:
            config = json.load(f)
    else:
        config = {"DESIGN_NAME": files[-1], "VERILOG_FILES": [f"dir::rtl/{n}.v" for n in files],
                  "CLOCK_PORT": "clk"}
    config.update({"CLOCK_PERIOD": clock, "FP_CORE_UTIL": util, "PL_TARGET_DENSITY_PCT": util + 10})
    config.update(extra)
    path = os.path.join(ROOT, f"config_block_{name}.json")
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    return path


def openroad_gb():
    """Memory (RAM + swap) used by OpenROAD right now."""
    total = 0
    for d in glob.glob("/proc/[0-9]*"):
        try:
            with open(d + "/cmdline", "rb") as f:
                if b"openroad" not in f.read():
                    continue
            with open(d + "/status") as f:
                total += sum(int(x) for x in re.findall(r"^Vm(?:RSS|Swap):\s+(\d+)", f.read(), re.M))
        except OSError:
            pass
    return total / 1024 ** 2


def results(tag):
    run = os.path.join(ROOT, "runs", tag)
    final = os.path.join(run, "final", "metrics.json")
    if os.path.exists(final):
        with open(final) as f:
            return json.load(f), "final"
    steps = [(int(m.group(1)), p) for p in glob.glob(os.path.join(run, "*", "state_out.json"))
             if (m := re.match(r"(\d+)-", os.path.basename(os.path.dirname(p))))]
    if not steps:
        return {}, "none"
    path = max(steps)[1]
    with open(path) as f:
        return json.load(f).get("metrics", {}), os.path.basename(os.path.dirname(path))


def cell_counts(tag, design):
    """Counts of the delay-type cells in the final netlist, by instance-name class."""
    path = os.path.join(ROOT, "runs", tag, "final", "nl", design + ".nl.v")
    out = {}
    if not os.path.exists(path):
        return out
    pat = re.compile(r"^\s*sky130_fd_sc_hd__(\w+)\s+(\S+)\s*\(")
    with open(path, errors="replace") as f:
        for line in f:
            m = pat.match(line)
            if m and m.group(1).startswith(("clkdlybuf", "dlygate", "dlymetal")):
                key = f"{m.group(1)} named {re.sub(r'[0-9]+', '', m.group(2).lstrip(chr(92)))[:10]}"
                out[key] = out.get(key, 0) + 1
    return out


def violator_types(tag, design):
    """Which cell types have max-slew violations in the slowest corner (final timing report)."""
    net = os.path.join(ROOT, "runs", tag, "final", "nl", design + ".nl.v")
    reps = glob.glob(os.path.join(ROOT, "runs", tag, "*stapostpnr", "max_ss_100C_1v60", "checks.rpt"))
    if not (os.path.exists(net) and reps):
        return ""
    inst, pat = {}, re.compile(r"^\s*sky130_fd_sc_hd__(\w+)\s+(\S+)\s*\(")
    with open(net, errors="replace") as f:
        for line in f:
            m = pat.match(line)
            if m:
                inst[m.group(2)] = m.group(1)
    row = re.compile(r"^(\S+)\s+(?:\((\S+)\)\s+)?([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+\(VIOLATED\)")
    count, section = {}, None
    with open(reps[0], errors="replace") as f:
        for line in f:
            t = line.strip().lower()
            if t in ("max slew", "max capacitance", "max fanout"):
                section = t
                continue
            m = row.match(line.strip())
            if m and section == "max slew":
                ct = inst.get(m.group(1).rsplit("/", 1)[0], "unknown")
                count[ct] = count.get(ct, 0) + 1
    top = sorted(count.items(), key=lambda kv: -kv[1])[:6]
    return "   slew violators by cell: " + ", ".join(f"{k} {v}" for k, v in top)


def run_job(name, files, util, minutes, clock, extra, mem_gb):
    tag = "block_" + name
    command = ["librelane", "--run-tag", tag, "--overwrite", write_config(name, files, util, clock, extra)]
    log = os.path.join(ROOT, "layout", f"log_{name}.txt")
    start, peak, status = time.time(), 0.0, None
    with open(log, "w") as out:
        p = subprocess.Popen(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            while p.poll() is None:
                peak = max(peak, openroad_gb())
                if peak > mem_gb:
                    status = f"STOPPED: OpenROAD used more than {mem_gb} GB (RAM + swap)"
                elif time.time() - start > 60 * minutes:
                    status = f"STOPPED: time limit {minutes} min"
                elif os.path.isdir("/mnt/c") and shutil.disk_usage("/mnt/c").free < 3e9:
                    status = "STOPPED: less than 3 GB free on C:"
                if status:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                    break
                time.sleep(10)
        finally:
            if p.poll() is None:                        # Ctrl+C
                os.killpg(p.pid, signal.SIGKILL)
    data, last = results(tag)
    if status is None:
        if last == "final":
            status = "finished" if p.returncode == 0 else "finished with errors (see log)"
        else:
            status = f"FAILED (exit {p.returncode})"
    lines = [f"== {name}: {status}",
             f"   time {(time.time() - start) / 60:.0f} min, peak OpenROAD memory {peak:.1f} GB, "
             f"results from: {last}"]
    for label, key in ROWS:
        if key in data:
            v = data[key]
            lines.append(f"   {label:22s}{v:.4g}" if isinstance(v, float) else f"   {label:22s}{v}")
    design = files[-1] if files else "boundkv_axi"
    vt = violator_types(tag, design)
    if vt:
        lines.append(vt)
    for key, n in sorted(cell_counts(tag, design).items()):
        lines.append(f"   cells {key:34s}{n}")
    if extra:
        try:
            with open(os.path.join(ROOT, "runs", tag, "resolved.json")) as f:
                resolved = json.load(f)
            for k, v in extra.items():
                if k not in resolved:
                    lines.append(f"   WARNING: {k} is not a setting of this LibreLane version")
                elif resolved[k] != v:
                    lines.append(f"   WARNING: {k} was set to {v} but the run used {resolved[k]}")
        except OSError:
            lines.append("   (resolved.json not found: cannot confirm the settings were used)")
    return "\n".join(lines)


def main():
    if not shutil.which("librelane"):
        sys.exit("librelane not found: start the LibreLane shell first")
    wanted = sys.argv[1:] or DEFAULT
    summary = os.path.join(ROOT, "layout", "results_" + "_".join(wanted) + ".txt")
    done = []
    for job in JOBS:
        if job[0] not in wanted:
            continue
        print(f"{time.strftime('%H:%M')}  running {job[0]} (clock {job[4]} ns, limit {job[3]} min) ...", flush=True)
        done.append(run_job(*job))
        with open(summary, "w") as f:
            f.write("\n\n".join(done) + "\n")
        print(done[-1], flush=True)
    print(f"\nall jobs done, summary in {summary}")


if __name__ == "__main__":
    main()
