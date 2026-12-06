#!/bin/bash
# Where does X come from?  Runs one query on a netlist, records 3 us of waveform, lists the first known->X changes.
#   bash gls/xtrace.sh [netlist]      default: the pre-layout netlist (06-yosys-synthesis)
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-$HOME/boundkv}"
RUN="${RUN:-$ROOT/runs/block_chip_60_norepair}"
NL="${1:-$RUN/06-yosys-synthesis/boundkv_axi.nl.v}"
LIB="${CELLS:-$(ls -d $HOME/.ciel/ciel/sky130/versions/*/sky130A/libs.ref/sky130_fd_sc_hd/verilog | head -1)}"
LIBFILES="${LIBFILES:-$LIB/primitives.v $LIB/sky130_fd_sc_hd.v}"
OUT="$HERE/out"; mkdir -p "$OUT"; cd "$OUT"
iverilog -g2012 -DFUNCTIONAL -DUNIT_DELAY=#0 $IFLAGS -o xt.vvp $LIBFILES "$NL" "$HERE/gls_tb.v" || exit 1
timeout 600 vvp xt.vvp +N=1 +VCD > xt.txt 2>&1
head -3 xt.txt | cut -c1-100
ls -l x.vcd | awk '{print "waveform file:", $5/1e6, "MB"}'
python3 "$HERE/xtrace.py" x.vcd
