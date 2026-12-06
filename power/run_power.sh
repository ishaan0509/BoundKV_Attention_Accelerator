#!/bin/bash
# Power of the laid-out chip on real queries.  Run in the LibreLane shell, from ~/boundkv.
# First, in your normal terminal:   python3 power/make_images.py
#
#   bash power/run_power.sh test             one short run: checks the file size and that OpenROAD can read the activity
#   bash power/run_power.sh all              every chosen query at limits 0, 1% and 5%   (IDS="0 3" to pick queries)
#
# Writes power/out/results.csv.  The (huge) activity files are deleted after each run unless KEEP=1.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-$HOME/boundkv}"
RUN="${RUN:-$ROOT/runs/block_chip_60_norepair}"
FINAL="$RUN/final"
NL="$FINAL/nl/boundkv_axi.nl.v"
LIB="${CELLS:-$(ls -d $HOME/.ciel/ciel/sky130/versions/*/sky130A/libs.ref/sky130_fd_sc_hd/verilog | head -1)}"
STDLIB="${STDLIB:-$(ls $HOME/.ciel/ciel/sky130/versions/*/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib 2>/dev/null | head -1)}"
OUT="$HERE/out"
MODE="${1:-test}"
mkdir -p "$OUT"
[ -f "$OUT/queries.txt" ] || { echo "run first (normal terminal):  python3 power/make_images.py"; exit 1; }

if [ -n "$RTL_DRYRUN" ]; then
  echo "(dry run on the RTL, not the layout)"
  iverilog -g2012 -o "$OUT/power.vvp" $ROOT/rtl/*.v "$HERE/power_tb.v"
else
  for f in "$NL" "$STDLIB" "$FINAL/sdc/boundkv_axi.sdc" "$FINAL/spef/nom/boundkv_axi.nom.spef" "$FINAL/odb/boundkv_axi.odb"; do
    [ -f "$f" ] || { echo "missing file: $f"; exit 1; }
  done
  # every flip-flop starts at 0, as in the gate-level check (otherwise unknown values spread)
  sed -E "s/reg[[:space:]]+Q[[:space:]]*;/reg Q; initial Q = 1'b0;/" "$LIB/primitives.v" > "$OUT/primitives_init0.v"
  [ "$(grep -c "initial Q = 1'b0" "$OUT/primitives_init0.v")" -gt 0 ] || { echo "no sequential primitive found to initialise"; exit 1; }
  echo "compiling the gate-level simulation ..."
  iverilog -g2012 -DFUNCTIONAL -DUNIT_DELAY=#0 -o "$OUT/power.vvp" \
      "$OUT/primitives_init0.v" "$LIB/sky130_fd_sc_hd.v" "$NL" "$HERE/power_tb.v"
fi

one() {   # one id tokens m ps eps_q maxcyc
  local id=$1 n=$2 m=$3 ps=$4 eps=$5 maxcyc=$6
  local tag="q${id}_e${eps}" vcd="$OUT/run_q${id}_e${eps}.vcd"
  local t0=$(date +%s)
  vvp "$OUT/power.vvp" +IMG="$OUT/img_${id}.hex" +N=$n +M=$m +PS=$ps +EPS=$eps +VCD="$vcd" +MAXCYC=$maxcyc \
      > "$OUT/sim_$tag.txt" 2>&1
  # the simulator writes "unknown" for every net when recording stops: cut the file just before that block
  local L; L=$(grep -n -m1 '^\$dumpoff' "$vcd" | cut -d: -f1)
  if [ -n "$L" ]; then head -n $((L - 1)) "$vcd" > "$vcd.cut" && mv "$vcd.cut" "$vcd"; fi
  local res; res=$(grep -E "RESULT|STOPPED" "$OUT/sim_$tag.txt" | tail -1)
  local sz; sz=$(du -m "$vcd" | cut -f1)
  echo "  simulation $(( $(date +%s) - t0 )) s, activity file ${sz} MB: $res"
  [ -n "$SKIP_POWER" ] && { [ -n "$KEEP" ] || rm -f "$vcd"; return; }
  t0=$(date +%s)
  FINAL="$FINAL" STDLIB="$STDLIB" VCD="$vcd" SCOPE="power_tb/dut" openroad -no_splash -exit "$HERE/report_power.tcl" \
      > "$OUT/power_$tag.txt" 2>&1 || { echo "  OpenROAD failed, see $OUT/power_$tag.txt"; return; }
  local dflt vcdp
  dflt=$(awk '/=== DEFAULT ACTIVITY ===/{f=1} f&&/^Total/{print $5; exit}' "$OUT/power_$tag.txt")
  vcdp=$(awk '/=== WITH VCD ===/{f=1} f&&/^Total/{print $2,$3,$4,$5; exit}' "$OUT/power_$tag.txt")
  local cyc skip win
  cyc=$(echo "$res" | grep -o 'cycles=[0-9]*' | cut -d= -f2)
  skip=$(echo "$res" | grep -o 'skipped=[0-9]*' | cut -d= -f2)
  win=$(echo "$res" | grep -o 'window_ns=[0-9]*' | cut -d= -f2)
  local ptot; ptot=$(echo "$vcdp" | awk '{print $4}')
  local e; e=$(awk -v p="$ptot" -v w="$win" 'BEGIN{printf "%.3f", p*w*1e-3}')
  echo "  OpenROAD $(( $(date +%s) - t0 )) s: total power ${ptot} W with the real activity (default-activity guess ${dflt} W), energy over the run ${e} uJ"
  grep -i -E "annotat" "$OUT/power_$tag.txt" | head -3 | sed 's/^/    /'
  [ -f "$OUT/results.csv" ] || echo "id,tokens,eps_q,cycles,skipped,window_ns,internal_W,switching_W,leakage_W,total_W,default_total_W,energy_uJ" > "$OUT/results.csv"
  echo "$id,$n,$eps,$cyc,$skip,$win,$(echo $vcdp | tr ' ' ','),$dflt,$e" >> "$OUT/results.csv"
  [ -n "$KEEP" ] || rm -f "$vcd"
}

if [ "$MODE" = test ]; then
  read id n m ps e0 e1 e5 < <(sed -n 1p "$OUT/queries.txt")
  echo "== test: query $id ($n tokens), limit $e1, first 300 cycles only"
  one $id $n $m $ps $e1 300
  echo "A full run records about $(( 8000 / 300 )) times that much activity."
else
  rm -f "$OUT/results.csv"
  while read id n m ps e0 e1 e5; do
    if [ -n "$IDS" ] && ! echo " $IDS " | grep -q " $id "; then continue; fi
    for eps in $e0 $e1 $e5; do
      echo "== query $id ($n tokens), limit $eps"
      one $id $n $m $ps $eps 0
    done
  done < "$OUT/queries.txt"
  echo; cat "$OUT/results.csv"
fi
