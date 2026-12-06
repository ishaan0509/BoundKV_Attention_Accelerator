#!/bin/bash
# Run the gate-level test on the netlist of several flow stages and report which ones give X.
#   bash gls/stages.sh              (default stages)
#   STAGES="06-yosys-synthesis 34-openroad-cts" bash gls/stages.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-$HOME/boundkv}"
RUN="${RUN:-$ROOT/runs/block_chip_60_norepair}"
LIB="${CELLS:-$(ls -d $HOME/.ciel/ciel/sky130/versions/*/sky130A/libs.ref/sky130_fd_sc_hd/verilog | head -1)}"
LIBFILES="${LIBFILES:-$LIB/primitives.v $LIB/sky130_fd_sc_hd.v}"
STAGES="${STAGES:-06-yosys-synthesis 13-openroad-floorplan 28-openroad-globalplacement 34-openroad-cts 36-openroad-resizertimingpostcts 44-openroad-detailedrouting final}"
OUT="$HERE/out"; mkdir -p "$OUT"
iverilog -g2012 -o "$OUT/rtl.vvp" $ROOT/rtl/*.v "$HERE/gls_tb.v" && vvp "$OUT/rtl.vvp" +N=1 > "$OUT/rtl1.txt"
printf "%-40s %s\n" "stage" "result (1 query)"
for s in $STAGES; do
  if [ "$s" = final ]; then NL="$RUN/final/nl/boundkv_axi.nl.v"; else NL="$RUN/$s/boundkv_axi.nl.v"; fi
  [ -f "$NL" ] || { printf "%-40s %s\n" "$s" "no netlist"; continue; }
  if ! iverilog -g2012 -DFUNCTIONAL -DUNIT_DELAY=#0 $IFLAGS -o "$OUT/st.vvp" $LIBFILES "$NL" "$HERE/gls_tb.v" 2> "$OUT/st.err"; then
    printf "%-40s %s\n" "$s" "COMPILE ERROR: $(head -1 $OUT/st.err)"; continue; fi
  timeout 300 vvp "$OUT/st.vvp" +N=1 > "$OUT/st_$s.txt" 2>&1
  if diff -q "$OUT/rtl1.txt" "$OUT/st_$s.txt" > /dev/null; then r="same as RTL"
  else r="DIFFERENT: $(sed -n 1p $OUT/st_$s.txt | cut -c1-90)"; fi
  printf "%-40s %s\n" "$s" "$r"
done
