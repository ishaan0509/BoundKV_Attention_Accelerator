#!/bin/bash
# Gate-level test with every flip-flop given a start value (first all 0, then all 1).
# If the netlist is right for both power-up states, both runs match the RTL exactly.
#   bash gls/init_gls.sh                     pre-layout netlist (06-yosys-synthesis)
#   bash gls/init_gls.sh final               the final laid-out netlist
#   N=4 bash gls/init_gls.sh final           more queries
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-$HOME/boundkv}"
RUN="${RUN:-$ROOT/runs/block_chip_60_norepair}"
STAGE="${1:-06-yosys-synthesis}"
N="${N:-2}"
if [ "$STAGE" = final ]; then NL="$RUN/final/nl/boundkv_axi.nl.v"; else NL="$RUN/$STAGE/boundkv_axi.nl.v"; fi
LIB="${CELLS:-$(ls -d $HOME/.ciel/ciel/sky130/versions/*/sky130A/libs.ref/sky130_fd_sc_hd/verilog | head -1)}"
OUT="$HERE/out"; mkdir -p "$OUT"
[ -f "$NL" ] || { echo "missing $NL"; exit 1; }

iverilog -g2012 -o "$OUT/rtl.vvp" $ROOT/rtl/*.v "$HERE/gls_tb.v" || exit 1
vvp "$OUT/rtl.vvp" +N=$N | grep -v -E "finish|VCD info" > "$OUT/rtl_init.txt"
echo "netlist: $STAGE   queries: $N"
for V in 0 1; do
  sed -E "s/reg[[:space:]]+Q[[:space:]]*;/reg Q; initial Q = 1'b$V;/" "$LIB/primitives.v" > "$OUT/primitives_init$V.v"
  K=$(grep -c "initial Q = 1'b$V" "$OUT/primitives_init$V.v")
  [ "$K" -gt 0 ] || echo "  warning: no sequential primitive found to initialise"
  if ! iverilog -g2012 -DFUNCTIONAL -DUNIT_DELAY=#0 $IFLAGS -o "$OUT/init$V.vvp" "$OUT/primitives_init$V.v" "$LIB/sky130_fd_sc_hd.v" "$NL" "$HERE/gls_tb.v" 2> "$OUT/init$V.err"; then
    echo "  start value $V: COMPILE ERROR: $(head -1 $OUT/init$V.err)"; continue; fi
  timeout 900 vvp "$OUT/init$V.vvp" +N=$N | grep -v -E "finish|VCD info" > "$OUT/init$V.txt"
  if diff -q "$OUT/rtl_init.txt" "$OUT/init$V.txt" > /dev/null; then
    echo "  all flip-flops start at $V: SAME as RTL ($K flop types initialised)"
  else
    echo "  all flip-flops start at $V: DIFFERENT"; diff "$OUT/rtl_init.txt" "$OUT/init$V.txt" | head -6 | cut -c1-140
  fi
done
