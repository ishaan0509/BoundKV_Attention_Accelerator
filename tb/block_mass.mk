# Usage:  make -f block_mass.mk                  (Icarus Verilog)
#         make -f block_mass.mk SIM=verilator
SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(CURDIR)/../rtl/exp_rom.v $(CURDIR)/../rtl/exp_weight.v $(CURDIR)/../rtl/block_mass.v
COCOTB_TOPLEVEL = block_mass
COCOTB_TEST_MODULES = test_block_mass
COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps
SIM_BUILD = sim_build_mass_$(SIM)
export PYTHONPATH := $(CURDIR)/../model:$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim
