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
        ("chip_60_norepair", None, 35, 360, 60, {"RUN_POST_GPL_DESIGN_REPAIR": False}, 14)]
DEFAULT = ["chip_60_norepair"]
ROWS = [("cells", "design__instance__count__stdcell"),
        ("cell area um2", "design__instance__area__stdcell"),
        ("die area um2", "design__die__area"),
        ("setup slack typ ns", "timing__setup__ws__corner:nom_tt_025C_1v80"),
        ("setup slack slow ns", "timing__setup__ws__corner:nom_ss_100C_1v60"),
        ("hold slack ns", "timing__hold__ws"),
        ("slew violations", "design__max_slew_violation__count"),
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
