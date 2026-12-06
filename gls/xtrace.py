#!/usr/bin/env python3
"""Named chip signals that were known (0/1) and later became X, and named signals X at the end.  usage: xtrace.py x.vcd"""
import sys, re
unk = re.compile(r"[xXzZ]")
names, depth, scope = {}, {}, []
state = {}            # id -> [ever_known, first_x_time_after_known, last_value]
t = 0
def upd(i, v):
    s = state[i]
    if not unk.search(v): s[0] = True
    elif s[0] and s[1] is None: s[1] = t
    s[2] = v
for line in open(sys.argv[1], errors="replace"):
    line = line.strip()
    if line.startswith("$dumpoff"): break          # the simulator writes X for everything here
    if line.startswith("$scope"): scope.append(line.split()[2])
    elif line.startswith("$upscope"): scope.pop()
    elif line.startswith("$var"):
        p = line.split()
        if len(scope) == 2 and p[3] not in names and not re.fullmatch(r"_\d+_", p[4]) and not p[4].startswith("$abc"):      # only signals directly inside the chip
            names[p[3]] = p[4] + ("" if len(p) <= 6 else " " + " ".join(p[5:-1])); state[p[3]] = [False, None, "x"]
    elif line.startswith("#"): t = int(line[1:])
    elif line and line[0] in "01xXzZ" and line[1:] in names: upd(line[1:], line[0])
    elif line and line[0] in "bB":
        v, i = line.split()
        if i in names: upd(i, v[1:])
known_then_x = sorted([(s[1], names[i]) for i, s in state.items() if s[1] is not None])
now_x = [names[i] for i, s in state.items() if unk.search(s[2])]
never = [names[i] for i, s in state.items() if unk.search(s[2]) and not s[0]]
print(f"{len(names)} named chip signals")
print(f"{len(known_then_x)} became X after having been known (first 25, by time):")
for tt, n in known_then_x[:25]: print(f"   t={tt/1000:9.3f} ns   {n}")
print(f"{len(now_x)} are X at the end of the window, {len(never)} of them never had a known value")
print("   X at end, but known earlier:", [n for n in now_x if n not in never][:25])

# ---- second pass: what was already X just before the first known->X change?  (the inputs of that logic)
if known_then_x:
    T = known_then_x[0][0]
    cur, nm, sc, t = {}, {}, [], 0
    for line in open(sys.argv[1], errors="replace"):
        line = line.strip()
        if line.startswith("$dumpoff"): break
        if line.startswith("$scope"): sc.append(line.split()[2])
        elif line.startswith("$upscope"): sc.pop()
        elif line.startswith("$var"):
            p = line.split()
            if len(sc) == 2 and p[3] not in nm: nm[p[3]] = p[4] + ("" if len(p) <= 6 else " " + " ".join(p[5:-1]))
        elif line.startswith("#"):
            t = int(line[1:])
            if t >= T: break
        elif line and line[0] in "01xXzZ" and line[1:] in nm: cur[line[1:]] = line[0]
        elif line and line[0] in "bB":
            v, i = line.split()
            if i in nm: cur[i] = v[1:]
    pat = re.compile(r"u_gate|u_exp|\.g_|exp|bm_|\.lo|\.up|first|forced|rise|need|largest|eps|shift")
    sus = [(nm[i], v) for i, v in cur.items() if unk.search(v) and pat.search(nm[i]) and not re.fullmatch(r"_\d+_", nm[i])]
    print(f"\nJust before t={T/1000:.3f} ns these related named signals were already X ({len(sus)}):")
    for n, v in sorted(sus)[:45]: print("   ", n, v if len(v) < 40 else v[:36] + "...")

# ---- optional: --watch "regex"  prints every value change of matching named signals (first 70 changes)
if "--watch" in sys.argv:
    pat = re.compile(sys.argv[sys.argv.index("--watch") + 1])
    nm, sc, t, shown, last = {}, [], 0, 0, {}
    print("\nValue changes of signals matching", pat.pattern)
    for line in open(sys.argv[1], errors="replace"):
        line = line.strip()
        if line.startswith("$dumpoff"): break
        if line.startswith("$scope"): sc.append(line.split()[2])
        elif line.startswith("$upscope"): sc.pop()
        elif line.startswith("$var"):
            p = line.split()
            if len(sc) == 2 and p[3] not in nm:
                n = p[4] + ("" if len(p) <= 6 else " " + " ".join(p[5:-1]))
                if pat.search(n): nm[p[3]] = n
        elif line.startswith("#"): t = int(line[1:])
        else:
            if line and line[0] in "01xXzZ": i, v = line[1:], line[0]
            elif line and line[0] in "bB" and " " in line: v, i = line.split(); v = v[1:]
            else: continue
            if i in nm and last.get(i) != v and shown < 70:
                last[i] = v; shown += 1
                print(f"   t={t/1000:9.3f} ns  {nm[i]:36s} {v}")
