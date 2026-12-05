# Usage:  make -f budget_gate.mk                  (Icarus Verilog)
#         make -f budget_gate.mk SIM=verilator
SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(CURDIR)/../rtl/exp_rom.v $(CURDIR)/../rtl/exp_weight.v $(CURDIR)/../rtl/budget_gate.v
COCOTB_TOPLEVEL = budget_gate
COCOTB_TEST_MODULES = test_budget_gate
COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps
SIM_BUILD = sim_build_gate_$(SIM)
export PYTHONPATH := $(CURDIR)/../model:$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim
