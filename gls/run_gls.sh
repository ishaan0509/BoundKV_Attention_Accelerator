#!/bin/bash
# Gate-level check of the laid-out chip against the RTL.
#   ./run_gls.sh            both runs, then compare   (N=4 queries)
#   N=2 ./run_gls.sh        fewer queries (faster)
# Needs: iverilog (in the OSS CAD Suite).  Run it from the boundkv folder.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-$HOME/boundkv}"
NL="${NETLIST:-$ROOT/runs/block_chip_60_norepair/final/nl/boundkv_axi.nl.v}"
LIB="${CELLS:-$(ls -d $HOME/.ciel/ciel/sky130/versions/*/sky130A/libs.ref/sky130_fd_sc_hd/verilog | head -1)}"
N="${N:-4}"
OUT="$HERE/out"; mkdir -p "$OUT"

for f in "$NL" "$LIB/primitives.v" "$LIB/sky130_fd_sc_hd.v"; do
  [ -f "$f" ] || { echo "missing file: $f"; exit 1; }
done

echo "== 1/3 RTL run ($N queries)"
iverilog -g2012 -o "$OUT/rtl.vvp" $ROOT/rtl/*.v "$HERE/gls_tb.v"
( time vvp "$OUT/rtl.vvp" +N=$N > "$OUT/rtl.txt" ) 2>&1 | grep real
tail -1 "$OUT/rtl.txt"

echo "== 2/3 gate-level run of the layout netlist ($N queries)"
iverilog -g2012 -DFUNCTIONAL -DUNIT_DELAY=#0 -o "$OUT/gate.vvp" \
    "$LIB/primitives.v" "$LIB/sky130_fd_sc_hd.v" "$NL" "$HERE/gls_tb.v"
( time timeout 900 vvp "$OUT/gate.vvp" +N=$N > "$OUT/gate.txt" ) 2>&1 | grep real
tail -1 "$OUT/gate.txt"

echo "== 3/3 compare"
if diff -q "$OUT/rtl.txt" "$OUT/gate.txt" > /dev/null && ! grep -q -E "FAIL|WARNING" "$OUT/gate.txt"; then
  echo "SAME: layout netlist matches the RTL on $N random queries (results, cycles, beats, skips)"
else
  echo "DIFFERENT - first differences:"; diff "$OUT/rtl.txt" "$OUT/gate.txt" | head -20
fi
