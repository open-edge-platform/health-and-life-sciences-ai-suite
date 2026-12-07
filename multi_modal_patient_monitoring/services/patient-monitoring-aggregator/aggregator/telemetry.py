"""Per-model inference latency for the platform sizing view."""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict

import requests

INFERENCE_STATS_TIMEOUT_SECONDS = float(os.getenv("INFERENCE_STATS_TIMEOUT_SECONDS", "2"))

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="telemetry")


def _fetch_stats(url: str) -> dict:
    try:
        resp = requests.get(url, timeout=INFERENCE_STATS_TIMEOUT_SECONDS)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        return {"status": "unavailable", "error": type(exc).__name__}


def collect_inference(urls: Dict[str, str]) -> Dict[str, dict]:
    """Fetch GET /inference-stats from every model service in parallel; failures are reported per model."""
    futures = {name: _executor.submit(_fetch_stats, url) for name, url in urls.items()}
    return {name: fut.result() for name, fut in futures.items()}
