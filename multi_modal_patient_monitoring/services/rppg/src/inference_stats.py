"""Rolling inference-latency statistics for this service, served on GET /inference-stats.

The same file is copied into ai-ecg, 3d-pose-estimation and rppg (separate build contexts).
"""

import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Dict, List


def execution_devices(compiled_model, fallback: str) -> str:
    """Device(s) OpenVINO actually runs on, e.g. "GPU.0" (differs from the request with AUTO)."""
    try:
        devices = compiled_model.get_property("EXECUTION_DEVICES")
        return ",".join(devices) if devices else fallback
    except Exception:
        return fallback


def _percentile(sorted_vals: List[float], pct: float) -> float:
    idx = round(pct / 100.0 * (len(sorted_vals) - 1))
    return sorted_vals[min(len(sorted_vals) - 1, max(0, idx))]


class InferenceStats:
    def __init__(self, window_s: float = 60.0, warmup: int = 3, max_samples: int = 5000):
        self.workload = ""
        self.model = ""
        self.device = ""
        self.batch_size = 1
        self._window_s = window_s
        self._warmup = warmup
        self._seen = 0
        # (monotonic_s, utc_second_iso, ms)
        self._samples: deque = deque(maxlen=max_samples)
        self._lock = threading.Lock()

    def configure(self, workload: str, model: str, device: str, batch_size: int = 1) -> None:
        with self._lock:
            self.workload = workload
            self.model = model
            self.device = device
            self.batch_size = max(1, int(batch_size))

    def record(self, ms: float) -> None:
        now = time.monotonic()
        second = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
        with self._lock:
            self._seen += 1
            # First inferences on GPU/NPU include compilation and cache warm-up.
            if self._seen <= self._warmup:
                return
            self._samples.append((now, second, ms))

    def snapshot(self) -> Dict[str, Any]:
        cutoff = time.monotonic() - self._window_s
        with self._lock:
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()
            samples = list(self._samples)
            out: Dict[str, Any] = {
                "workload": self.workload,
                "model": self.model,
                "device": self.device,
                "batch_size": self.batch_size,
                "unit": "ms",
                "window_s": self._window_s,
            }

        if not samples:
            out.update(status="idle", count=0, samples=[])
            return out

        values = sorted(s[2] for s in samples)
        span = samples[-1][0] - samples[0][0]
        per_second: Dict[str, List[float]] = {}
        for _, second, ms in samples:
            bucket = per_second.setdefault(second, [0.0, 0])
            bucket[0] += ms
            bucket[1] += 1

        out.update(
            status="active",
            count=len(values),
            last=round(samples[-1][2], 2),
            avg=round(sum(values) / len(values), 2),
            p50=round(_percentile(values, 50), 2),
            p95=round(_percentile(values, 95), 2),
            p99=round(_percentile(values, 99), 2),
            throughput_per_s=round((len(values) - 1) / span, 2) if span > 0 else 0.0,
            samples=[[ts, round(total / n, 2)] for ts, (total, n) in per_second.items()],
        )
        if self.batch_size > 1:
            out["per_frame_avg"] = round(out["avg"] / self.batch_size, 2)
            out["per_frame_p95"] = round(out["p95"] / self.batch_size, 2)
        return out


STATS = InferenceStats()
