# Usage:  make -f value_acc.mk                  (Icarus Verilog)
#         make -f value_acc.mk SIM=verilator
SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(CURDIR)/../rtl/value_acc.v
COCOTB_TOPLEVEL = value_acc
COCOTB_TEST_MODULES = test_value_acc
COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps
SIM_BUILD = sim_build_value_acc_$(SIM)
export PYTHONPATH := $(CURDIR)/../model:$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim
