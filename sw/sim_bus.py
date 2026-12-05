"""The simulated chip as a bus for boundkv_driver: builds sim_device.cpp with Verilator
and talks to it over a pipe."""
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OBJ = os.path.join(HERE, "obj_sim")
RTL = ["dot_product", "score_scale", "exp_rom", "exp_weight", "block_mass",
       "budget_gate", "value_acc", "divider", "boundkv_top", "boundkv_axi"]


def build():
    cmd = ["verilator", "--cc", "--exe", "--build", "-j", "0", "-O3", "--timescale", "1ns/1ps",
           "--top-module", "boundkv_axi", "--Mdir", OBJ, "-o", "sim_device", "-CFLAGS", "-O2"]
    cmd += [os.path.join(ROOT, "rtl", f"{n}.v") for n in RTL] + [os.path.join(HERE, "sim_device.cpp")]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        sys.exit('verilator not found. Run:  export PATH="$PATH:$HOME/oss-cad-suite/bin"')
    if done.returncode:
        sys.exit(done.stdout[-3000:] + done.stderr[-3000:])
    return os.path.join(OBJ, "sim_device")


class BusError(RuntimeError):
    pass


class SimBus:
    def __init__(self, binary=None):
        self.proc = subprocess.Popen([binary or build()], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def _call(self, message, reply):
        self.proc.stdin.write(message)
        self.proc.stdin.flush()
        data = self.proc.stdout.read(struct.calcsize(reply))
        if len(data) != struct.calcsize(reply):
            raise BusError("the simulator stopped")
        return struct.unpack(reply, data)

    def write32(self, offset, value):
        resp, = self._call(b"W" + struct.pack("<II", offset, value & 0xFFFFFFFF), "<B")
        if resp:
            raise BusError(f"write to {offset:#x} refused")

    def read32(self, offset):
        value, resp = self._call(b"R" + struct.pack("<I", offset), "<IB")
        if resp:
            raise BusError(f"read of {offset:#x} refused")
        return value

    def write_mem(self, address, data):
        self._call(b"M" + struct.pack("<II", address, len(data)) + data, "<B")

    def wait_irq(self, max_cycles):
        irq, _ = self._call(b"I" + struct.pack("<I", max_cycles), "<BI")
        return bool(irq)

    def memory_timing(self, latency=0, gap_percent=0, seed=1):
        """latency: extra cycles before the first beat of every burst;
        gap_percent: chance of an idle cycle."""
        self._call(b"L" + struct.pack("<III", latency, gap_percent, seed), "<B")

    def violations(self):
        return self._call(b"V", "<I")[0]

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.write(b"Q")
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
