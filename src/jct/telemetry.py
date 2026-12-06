"""Device-level GPU power, thermal stability, and energy telemetry utilities."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class PowerSample:
    """Single timestamped GPU telemetry reading."""

    t_sec: float
    watts: float
    gpu_util_pct: float = 0.0
    mem_used_mb: float = 0.0
    temp_c: float = 0.0
    sm_clock_mhz: float = 0.0
    mem_clock_mhz: float = 0.0
    pstate: int = -1


@dataclass(frozen=True)
class EnergySummary:
    """Integrated device-level energy and confounder summary for one block."""

    duration_sec: float
    gross_joules: float
    mean_watts: float
    peak_watts: float
    mean_gpu_util_pct: float
    peak_mem_mb: float
    mean_temp_c: float
    max_temp_c: float
    mean_sm_clock_mhz: float
    pstates_observed: tuple[int, ...]
    sample_count: int


@dataclass(frozen=True)
class StabilityCheck:
    """Pre-block thermal & idle-power stability verdict."""

    is_stable: bool
    temp_slope_c_per_s: float
    idle_power_rel_spread: float
    mean_idle_watts: float
    window_sec: float


def integrate_joules(samples: list[PowerSample]) -> EnergySummary:
    """Integrate GPU board Watts over time (trapezoidal rule) into gross Joules."""
    if not samples:
        return EnergySummary(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, (), 0)
    if len(samples) == 1:
        s = samples[0]
        return EnergySummary(
            0.0,
            0.0,
            s.watts,
            s.watts,
            s.gpu_util_pct,
            s.mem_used_mb,
            s.temp_c,
            s.temp_c,
            s.sm_clock_mhz,
            (s.pstate,),
            1,
        )

    ordered = sorted(samples, key=lambda x: x.t_sec)
    joules = 0.0
    for a, b in zip(ordered, ordered[1:], strict=False):
        dt = max(0.0, b.t_sec - a.t_sec)
        joules += 0.5 * (a.watts + b.watts) * dt

    duration = max(0.0, ordered[-1].t_sec - ordered[0].t_sec)
    mean_watts = (joules / duration) if duration > 0 else ordered[0].watts
    n = len(ordered)
    pstates = tuple(sorted({s.pstate for s in ordered}))
    return EnergySummary(
        duration_sec=round(duration, 4),
        gross_joules=round(joules, 3),
        mean_watts=round(mean_watts, 2),
        peak_watts=round(max(s.watts for s in ordered), 2),
        mean_gpu_util_pct=round(sum(s.gpu_util_pct for s in ordered) / n, 1),
        peak_mem_mb=round(max(s.mem_used_mb for s in ordered), 1),
        mean_temp_c=round(sum(s.temp_c for s in ordered) / n, 2),
        max_temp_c=round(max(s.temp_c for s in ordered), 2),
        mean_sm_clock_mhz=round(sum(s.sm_clock_mhz for s in ordered) / n, 1),
        pstates_observed=pstates,
        sample_count=n,
    )


def compute_incremental_joules(
    gross_joules: float,
    idle_watts: float,
    duration_sec: float,
) -> float:
    """Compute incremental GPU board energy above measured pre-block idle baseline."""
    return round(gross_joules - (idle_watts * duration_sec), 3)


def evaluate_stability(
    samples: list[PowerSample],
    *,
    max_slope_c_per_s: float = 0.1,
    max_idle_rel_spread: float = 0.05,
) -> StabilityCheck:
    """Check |dT/dt| <= 0.1 C/s and idle power spread <= 5% over observation window."""
    if len(samples) < 2:
        w = samples[0].watts if samples else 0.0
        return StabilityCheck(False, 0.0, 1.0, w, 0.0)

    ordered = sorted(samples, key=lambda x: x.t_sec)
    window = ordered[-1].t_sec - ordered[0].t_sec
    if window <= 0:
        return StabilityCheck(False, 0.0, 1.0, ordered[0].watts, 0.0)

    slope = abs(ordered[-1].temp_c - ordered[0].temp_c) / window
    watts_vals = [s.watts for s in ordered]
    mean_w = sum(watts_vals) / len(watts_vals)
    rel_spread = ((max(watts_vals) - min(watts_vals)) / mean_w) if mean_w > 0 else 1.0
    ok = (slope <= max_slope_c_per_s) and (rel_spread <= max_idle_rel_spread)
    return StabilityCheck(
        is_stable=ok,
        temp_slope_c_per_s=round(slope, 4),
        idle_power_rel_spread=round(rel_spread, 4),
        mean_idle_watts=round(mean_w, 2),
        window_sec=round(window, 2),
    )


class GpuPowerMonitor:
    """Background context manager polling NVIDIA NVML (or a custom reader in tests)."""

    def __init__(
        self,
        *,
        interval_sec: float = 0.10,
        gpu_index: int = 0,
        reader: Callable[[], tuple[float, float, float, float, float, float, int]] | None = None,
    ) -> None:
        self.interval_sec = interval_sec
        self.gpu_index = gpu_index
        self._reader = reader
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self.samples: list[PowerSample] = []
        self.summary: EnergySummary | None = None

    def _nvml_reader(
        self,
    ) -> Callable[[], tuple[float, float, float, float, float, float, int]]:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)

        def read() -> tuple[float, float, float, float, float, float, int]:
            watts = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            util = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            mem_mb = pynvml.nvmlDeviceGetMemoryInfo(handle).used / (1024 * 1024)
            temp_c = float(
                pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            )
            sm_clk = float(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
            mem_clk = float(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM))
            pstate = int(pynvml.nvmlDeviceGetPerformanceState(handle))
            return watts, util, mem_mb, temp_c, sm_clk, mem_clk, pstate

        return read

    def _record(
        self, read_fn: Callable[[], tuple[float, float, float, float, float, float, int]]
    ) -> None:
        watts, util, mem_mb, temp_c, sm_clk, mem_clk, pstate = read_fn()
        self.samples.append(
            PowerSample(
                t_sec=time.perf_counter() - self._t0,
                watts=watts,
                gpu_util_pct=util,
                mem_used_mb=mem_mb,
                temp_c=temp_c,
                sm_clock_mhz=sm_clk,
                mem_clock_mhz=mem_clk,
                pstate=pstate,
            )
        )

    def _poll_loop(
        self, read_fn: Callable[[], tuple[float, float, float, float, float, float, int]]
    ) -> None:
        while not self._stop.is_set():
            self._record(read_fn)
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> GpuPowerMonitor:
        read_fn = self._reader if self._reader is not None else self._nvml_reader()
        self.samples = []
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._record(read_fn)
        self._thread = threading.Thread(target=self._poll_loop, args=(read_fn,), daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        read_fn = self._reader if self._reader is not None else self._nvml_reader()
        self._record(read_fn)
        self.summary = integrate_joules(self.samples)
