from __future__ import annotations

import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:
    import torch

    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False


def _cuda_available() -> bool:
    return _HAS_TORCH and torch.cuda.is_available()


PIPELINE_BUCKETS = ("env", "inference", "transfer", "learn", "allreduce")


class StageTimer:

    def __init__(self, cuda_sync: Optional[bool] = None):
        self._totals: Dict[str, float] = defaultdict(float)
        self._counts: Dict[str, int] = defaultdict(int)
        self.cuda_sync = _cuda_available() if cuda_sync is None else cuda_sync

    def _sync(self) -> None:
        if self.cuda_sync and _cuda_available():
            torch.cuda.synchronize()

    @contextmanager
    def __call__(self, bucket: str):
        if bucket not in PIPELINE_BUCKETS:
            raise KeyError(f"unknown bucket {bucket!r}; expected one of {PIPELINE_BUCKETS}")
        self._sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self._totals[bucket] += time.perf_counter() - t0
            self._counts[bucket] += 1

    def totals(self) -> Dict[str, float]:
        return {b: self._totals.get(b, 0.0) for b in PIPELINE_BUCKETS}

    def fractions(self) -> Dict[str, float]:
        total = sum(self._totals.values())
        if total <= 0:
            return {b: 0.0 for b in PIPELINE_BUCKETS}
        return {b: self._totals.get(b, 0.0) / total for b in PIPELINE_BUCKETS}

    def mean_ms(self, bucket: str) -> float:
        n = self._counts.get(bucket, 0)
        return 1000.0 * self._totals.get(bucket, 0.0) / n if n else 0.0

    def reset(self) -> None:
        self._totals.clear()
        self._counts.clear()


class GPUMonitor:

    def __init__(self, interval: float = 1.0, device_indices: Optional[List[int]] = None):
        self.interval = interval
        self._samples: Dict[int, List[float]] = defaultdict(list)
        self._mem: Dict[int, List[float]] = defaultdict(list)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._nvml = None
        self._handles: Dict[int, object] = {}
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            n = pynvml.nvmlDeviceGetCount()
            idxs = device_indices if device_indices is not None else range(n)
            for i in idxs:
                self._handles[i] = pynvml.nvmlDeviceGetHandleByIndex(i)
        except Exception:
            self._nvml = None

    @property
    def available(self) -> bool:
        return self._nvml is not None and len(self._handles) > 0

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            for i, h in self._handles.items():
                try:
                    u = self._nvml.nvmlDeviceGetUtilizationRates(h)
                    m = self._nvml.nvmlDeviceGetMemoryInfo(h)
                    self._samples[i].append(float(u.gpu))
                    self._mem[i].append(m.used / m.total * 100.0)
                except Exception:
                    pass

    def start(self) -> "GPUMonitor":
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.interval)

    def summary(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        all_util: List[float] = []
        for i, s in self._samples.items():
            if s:
                out[f"gpu{i}/util_pct"] = sum(s) / len(s)
                all_util.extend(s)
            m = self._mem.get(i, [])
            if m:
                out[f"gpu{i}/mem_pct"] = sum(m) / len(m)
        if all_util:
            out["gpu/util_pct_mean"] = sum(all_util) / len(all_util)
        return out


@dataclass
class Throughput:

    frameskip: int = 4
    _t0: float = field(default_factory=time.perf_counter)
    env_steps: int = 0
    samples: int = 0

    def add_env_steps(self, n: int) -> None:
        self.env_steps += n

    def add_samples(self, n: int) -> None:
        self.samples += n

    @property
    def elapsed(self) -> float:
        return max(time.perf_counter() - self._t0, 1e-9)

    @property
    def sps(self) -> float:
        return self.samples / self.elapsed

    @property
    def env_fps(self) -> float:
        return self.env_steps * self.frameskip / self.elapsed

    def snapshot(self) -> Dict[str, float]:
        elapsed = self.elapsed
        return {
            "throughput/sps": self.samples / elapsed,
            "throughput/env_fps": self.env_steps * self.frameskip / elapsed,
            "throughput/env_steps": self.env_steps,
            "throughput/samples": self.samples,
            "throughput/elapsed_s": elapsed,
        }


def scaling_efficiency(sps_n: float, sps_1: float, n: int) -> float:
    if sps_1 <= 0 or n <= 0:
        return float("nan")
    return (sps_n / sps_1) / n
