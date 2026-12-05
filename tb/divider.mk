# Usage:  make -f divider.mk                  (Icarus Verilog)
#         make -f divider.mk SIM=verilator
SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(CURDIR)/../rtl/divider.v
COCOTB_TOPLEVEL = divider
COCOTB_TEST_MODULES = test_divider
COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps
SIM_BUILD = sim_build_divider_$(SIM)
export PYTHONPATH := $(CURDIR)/../model:$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim
