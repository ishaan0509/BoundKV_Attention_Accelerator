SIM ?= icarus
TOPLEVEL_LANG = verilog
RTL = $(CURDIR)/../rtl
VERILOG_SOURCES = $(RTL)/dot_product.v $(RTL)/score_scale.v $(RTL)/exp_rom.v $(RTL)/exp_weight.v \
                  $(RTL)/block_mass.v $(RTL)/budget_gate.v $(RTL)/value_acc.v $(RTL)/divider.v \
                  $(RTL)/boundkv_top.v $(RTL)/boundkv_axi.v
COCOTB_TOPLEVEL = boundkv_axi
COCOTB_TEST_MODULES = test_boundkv_axi
COCOTB_HDL_TIMEUNIT = 1ns
COCOTB_HDL_TIMEPRECISION = 1ps
SIM_BUILD = sim_build_axi_$(SIM)
export PYTHONPATH := $(CURDIR)/../model:$(PYTHONPATH)
include $(shell cocotb-config --makefiles)/Makefile.sim
