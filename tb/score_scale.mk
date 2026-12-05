SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(CURDIR)/../rtl/score_scale.v
COCOTB_TOPLEVEL = score_scale
COCOTB_TEST_MODULES = test_score_scale
COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps
SIM_BUILD = sim_build_sc_$(SIM)
export PYTHONPATH := $(CURDIR)/../model:$(PYTHONPATH)
include $(shell cocotb-config --makefiles)/Makefile.sim
