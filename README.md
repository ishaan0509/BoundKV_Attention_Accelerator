# BoundKV, block 1: streaming int8 dot product

Run each command from this folder.

Simulation (OSS CAD Suite terminal):

    verilator --lint-only -Wall rtl/dot_product.v
    make -C tb
    make -C tb SIM=verilator

RTL to GDSII (LibreLane shell):

    librelane config.json
    librelane config.json --last-run --flow OpenInKLayout

Results are in runs/RUN_<date>/final/ (GDS files and metrics.csv).
