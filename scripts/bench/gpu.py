"""GPU state record and NVML energy counter. Anything NVML cannot give is returned as None with a reason (NA), never guessed."""
from __future__ import annotations

import subprocess
import time

import torch


def _nvml():
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml
    except Exception:
        return None


def gpu_state(index: int = 0) -> dict:
    out: dict = {"torch": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        return out
    p = torch.cuda.get_device_properties(index)
    out.update(name=p.name, total_memory=p.total_memory, capability=f"{p.major}.{p.minor}", sm_count=p.multi_processor_count)
    nv = _nvml()
    if nv is None:
        out["nvml"] = "NA: pynvml not importable"
    else:
        h = nv.nvmlDeviceGetHandleByIndex(index)
        out["nvml"] = "ok"
        for key, fn in (("power_limit_w", lambda: nv.nvmlDeviceGetPowerManagementLimit(h) / 1000),
                        ("sm_clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                        ("max_sm_clock_mhz", lambda: nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM)),
                        ("mem_clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)),
                        ("power_now_w", lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000),
                        ("driver", lambda: nv.nvmlSystemGetDriverVersion())):
            try:
                out[key] = fn()
            except Exception as e:  # noqa: BLE001 - any NVML failure becomes an explicit NA
                out[key] = f"NA: {type(e).__name__}"
    try:
        out["nvidia_smi_topo"] = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=20).stdout
    except Exception as e:  # noqa: BLE001
        out["nvidia_smi_topo"] = f"NA: {type(e).__name__}"
    return out


class EnergyMeter:
    """Total-energy counter delta (millijoules) over a region. `idle_power_w` is subtracted per cell."""

    def __init__(self, index: int = 0, idle_power_w: float = 0.0):
        self.nv = _nvml()
        self.index = index
        self.idle = idle_power_w
        self.h = self.nv.nvmlDeviceGetHandleByIndex(index) if self.nv else None
        self.available = False
        if self.h is not None:
            try:
                self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
                self.available = True
            except Exception:
                self.available = False

    def start(self):
        self.t0 = time.perf_counter()
        self.e0 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)

    def stop(self) -> float:
        e1 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
        dt = time.perf_counter() - self.t0
        return (e1 - self.e0) / 1000.0 - self.idle * dt          # joules, idle baseline subtracted

    def measure_idle(self, seconds: float = 10.0) -> float:
        """Idle board power in watts from the energy counter, with nothing running on this card."""
        e0 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
        t0 = time.perf_counter()
        time.sleep(seconds)
        e1 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
        self.idle = (e1 - e0) / 1000.0 / (time.perf_counter() - t0)
        return self.idle
