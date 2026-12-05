# Usage:  make            (Icarus Verilog)
#         make SIM=verilator
SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(CURDIR)/../rtl/dot_product.v
COCOTB_TOPLEVEL = dot_product
COCOTB_TEST_MODULES = test_dot_product
SIM_BUILD = sim_build_$(SIM)

COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps
include $(shell cocotb-config --makefiles)/Makefile.sim
