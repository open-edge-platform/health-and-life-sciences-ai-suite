# Real-Time Platform Sizing and Resource Telemetry

Status: **Implemented** (additive; existing vitals, metrics and control flows are unchanged).

## 1. Goal

Add a live dashboard that shows **CPU, iGPU, NPU and memory bandwidth** next to the
**inference latency of each model** (AI-ECG, 3D pose, rPPG). With both on one screen,
a viewer can see how much load each model puts on the platform and how many
patient rooms one platform can handle.

## 2. Starting point (before this change)

| Item | Where it comes from today | Shown in UI | Gap |
|---|---|---|---|
| CPU utilization | metrics-collector (`sar`) → `GET :9000/metrics` → aggregator `/metrics` | Yes | None |
| iGPU utilization | metrics-collector (`qmassa`) | Yes | None |
| NPU utilization | metrics-collector (`npu_usage.csv`) | Yes | None |
| Memory used | metrics-collector (`free -s 1`) | Yes | None |
| Power | metrics-collector (Intel PCM `pcm.csv`, `Proc Energy`) | Yes | None |
| **Memory bandwidth** | **Already collected.** `pcm 1 ... -csv=pcm.csv` runs on every platform. The columns `Socket 0 / READ` and `Socket 0 / WRITE` hold GB per 1 s sample, i.e. GB/s. Verified on Arrow Lake: READ 5.11, WRITE 0.78 | No | `metrics_parser.py` does not parse these columns |
| AI-ECG latency | `embedding_engine.predict()` times the infer call and returns `inference_ms` from `/predict_stream_next` | No | `aggregator/ai_ecg_client.py` `poll_next()` drops the field |
| 3D pose latency | `src/app.py` times `inference.process_frame()` with `perf_counter`, keeps a `deque(maxlen=30)` | No | Only printed to logs. The timing includes pre/post-processing and drawing |
| rPPG latency | Nothing | No | `self.inference.infer(diff_batch, app_batch)` is not timed |

Notes:

- The separate `pcm-memory` tool only starts on Xeon (`collect_platform.sh` checks
  `lscpu | grep -i xeon`). That does not matter here: the general `pcm` output
  already has per-socket DRAM READ/WRITE on client CPUs.
- On Core Ultra, the CPU, iGPU and NPU all share system DRAM. The PCM READ/WRITE
  number is therefore the **total** memory traffic of all three engines.

## 3. Design

```mermaid
flowchart LR
  subgraph Model services
    ECG["ai-ecg :8000<br/>GET /inference-stats"]
    POSE["3dpose-estimation :8083<br/>GET /inference-stats"]
    RPPG["rppg :8084<br/>GET /inference-stats"]
  end
  COL["metrics-collector :9000<br/>GET /metrics (+ mem_bandwidth)"]
  AGG["patient-monitoring-aggregator :8001<br/>GET /metrics (proxy, unchanged)<br/>GET /platform-telemetry (new)"]
  UI["UI<br/>MetricsPoller → metricsSlice<br/>Resource Utilization accordion"]

  ECG --> AGG
  POSE --> AGG
  RPPG --> AGG
  COL --> AGG
  AGG --> UI
```

### 3.1 Why "pull" and not "push"

Each model service already runs a small FastAPI server on the host network:

| Service | Port | Existing endpoints |
|---|---|---|
| ai-ecg | 8000 | `/health`, `/predict_stream_next`, ... |
| 3dpose-estimation | 8083 (`CONTROL_PORT`) | `/start`, `/stop`, `/status` |
| rppg | 8084 (`RPPG_CONTROL_PORT`) | `/start`, `/stop`, `/status` |

The design adds one read-only endpoint, `GET /inference-stats`, to each of these servers,
and the aggregator polls them. This works the same in `openice` and `sdc` modes.

Pushing latency inside the data stream was rejected for these reasons:

- **rPPG in SDC mode** sends vitals to sdc-gateway (`:50061`), not to the aggregator. The
  latency would have to pass through the SDC medical-device model, and it is not patient data.
- **3D pose** uses `pose.proto` `PoseFrame`, which has no metadata field. The proto would
  have to change in two places (service and aggregator).
- Mixing telemetry with clinical data makes the vitals path harder to reason about.

### 3.2 Model services: measure and keep a rolling window

Each service has an identical `inference_stats.py` (the services are separate build
contexts). It provides a module-level `STATS` object:

1. Only the OpenVINO infer call is timed, with `time.perf_counter()`.
2. The first 3 samples are skipped (warm-up / first-inference compile on GPU/NPU).
3. Samples go into a thread-safe, bounded `deque`. The control server runs in another
   thread of the same process and reads the same object.
4. `GET /inference-stats` drops samples older than 60 s and returns summary numbers plus
   per-second averages.

| Service | Timed call | Endpoint | Notes |
|---|---|---|---|
| ai-ecg | `self.compiled([input_tensor])` in `inference/embedding_engine.py` | `:8000/inference-stats` (in `app.py`) | `time.time()` replaced by `perf_counter()`. About 1 sample/s |
| 3d-pose | `self.compiled_model(input_tensor)` in `src/inference.py` `process_frame()` | `:8083/inference-stats` (in `controller_start_stop.py`) | The existing outer timer and log line are unchanged |
| rppg | `self.compiled_model(input_data)` in `src/inference_engine.py` `infer()` | `:8084/inference-stats` (in `controller_start_stop.py`) | One sample per batch. `per_frame_avg` / `per_frame_p95` = batch value / `batch_size` |

The device comes from the compiled model,
`compiled_model.get_property("EXECUTION_DEVICES")` (for example `GPU.0`), so it shows the
real device even with `AUTO`.

Example response (`curl localhost:8084/inference-stats`):

```json
{
  "workload": "rppg",
  "model": "mtts_can",
  "device": "GPU.0",
  "batch_size": 10,
  "unit": "ms",
  "window_s": 60.0,
  "status": "active",
  "count": 58,
  "last": 12.4,
  "avg": 12.9,
  "p50": 12.6,
  "p95": 15.1,
  "p99": 17.8,
  "throughput_per_s": 0.97,
  "samples": [["2026-12-07T09:46:01", 12.7], ["2026-12-07T09:46:02", 12.4]],
  "per_frame_avg": 1.29,
  "per_frame_p95": 1.51
}
```

`status` is `idle` (with `count: 0`) when the workload is stopped or no inference ran in the
last 60 s. Timestamps are UTC without a zone suffix, the same format the metrics-collector
uses, so all charts share one time axis.

### 3.3 Aggregator: `GET /platform-telemetry`

New module `aggregator/telemetry.py`, exposed in `aggregator/server.py`:

- Calls the three `/inference-stats` endpoints in parallel (timeout
  `INFERENCE_STATS_TIMEOUT_SECONDS`, default 2 s). URLs reuse `POSE_3D_CONTROL_URL` and
  `RPPG_CONTROL_URL`; AI-ECG uses `AI_ECG_STATS_URL` (default
  `http://localhost:8000/inference-stats`).
- A service that is down returns `{"status": "unavailable"}` for that model only.

```json
{
  "inference": {
    "ai-ecg":  { "status": "active", "device": "GPU.0", "last": 6.1, "p95": 7.4, "samples": [] },
    "3d-pose": { "status": "active", "device": "GPU.0", "last": 14.2, "p95": 16.9, "samples": [] },
    "rppg":    { "status": "idle", "device": "GPU.0", "count": 0, "samples": [] }
  }
}
```

The existing `/metrics`, `/platform-info`, `/memory` and `/workload-devices` proxies are unchanged.

### 3.4 Memory bandwidth: from the metrics-collector (`intel/retail-benchmark`)

The collector's live-metrics API (upstream `performance-tools/live-metrics`) adds a
`mem_bandwidth` series to `GET /metrics`. The aggregator's existing `/metrics` proxy passes it
through, so MMPM has no parser and no extra mount of its own.

`build_mem_bandwidth_series()` in `live-metrics/metrics_parser.py`:

- Reads `pcm.csv`, which the collector already writes with `pcm 1` on every CPU.
- Uses both header rows. Row 1 has `Socket N`, row 2 has `READ` / `WRITE`. Values are summed
  over sockets.
- Reads only the last 64 KB of the file, because `pcm.csv` grows for as long as the collector runs.
- Skips the row PCM is still writing.
- Returns the last 60 rows as `[[timestamp_iso, read_gbps, write_gbps], ...]`, using PCM's own
  Date/Time. With `pcm 1` the values are GB/s.
- Returns `[]` when the file or the columns are missing.

```json
"mem_bandwidth": [["2026-12-07T15:27:18.391", 2.98, 1.64], ["2026-12-07T15:27:19.393", 5.39, 3.28]]
```

**Image requirement:** bandwidth needs a `retail-benchmark` image that includes this
live-metrics change. On older images, `/metrics` has no `mem_bandwidth` key, and the UI simply
hides the Memory Bandwidth chart. Everything else still works.

PCM writes `pcm.csv` in chunks, so the newest bandwidth point can be about 20 s behind
"now".

### 3.5 UI

- `services/api.ts`: `getPlatformTelemetry()` plus `InferenceStats` / `PlatformTelemetry` types.
  `getResourceMetrics()` has an optional `mem_bandwidth` field.
- `metricsSlice`: `resources.mem_bandwidth` (from `/metrics`), plus new `telemetry` state and a
  `setTelemetry` action. `clearMetrics` also resets it.
- `MetricsPoller`: fetches `/api/platform-telemetry` on the same 3 s interval as `/api/metrics`.
  It uses a separate `try`, so a telemetry failure never blocks the resource charts.
- `ResourceUtilizationAccordion` gets two new cards next to CPU, Memory, GPU and NPU:
  - **Memory Bandwidth**: read and write lines in GB/s. Hidden when `/metrics` has no
    `mem_bandwidth`.
  - **Inference Latency**: one line per model, labeled `model · device` (for example
    `3D Pose · GPU.0`). Below it, a table with device, last, p50, p95 and infer/s, or the
    status (`idle` / `unavailable`).

Possible follow-up, a **sizing view** that shows each model's budget and headroom:

| Model | Target rate | Budget | p95 | Headroom |
|---|---|---|---|---|
| 3D pose | 20 FPS | 50 ms | 16.9 ms | about 3x |
| rPPG | 1 batch/s | 1000 ms | 44.3 ms | about 22x |
| AI-ECG | 1 file/s | 1000 ms | 7.4 ms | about 135x |

The numbers above are examples only. Headroom = budget / p95. It gives a rough answer to
"how many more rooms fit", but real scaling must be measured, because the models compete for
the same iGPU and DRAM.

## 4. Decisions taken

| Topic | Options | Chosen |
|---|---|---|
| What "latency" means | Infer-only, or end-to-end (frame in → result out) | Infer-only (the OpenVINO call) |
| Percentiles | Average only, or p50/p95/p99 | All are returned. The UI shows p50 and p95, because the average hides spikes |
| Window | Number of samples, or time | 60 s, to match the collector `window=60` |
| rPPG unit | Per batch, or per frame | Per batch in the chart. `per_frame_*` is in the API |
| Timestamps | Epoch ms, or ISO | ISO strings in UTC without a zone suffix, to match the collector series |
| Memory bandwidth source | Change the collector image, or read `pcm.csv` in the aggregator | Collector `/metrics` (`mem_bandwidth`), so all `retail-benchmark` users get it and MMPM needs no file mount |

## 5. Caveats

- **Contention is the signal.** All three models can share the iGPU and DRAM, so
  latency rises as rooms are added. Do not smooth this away.
- **Warm-up.** The first inference on GPU/NPU includes compilation. Exclude it.
- **Async inference.** If a service moves to `AsyncInferQueue`, the meaning of
  "latency" changes (queue wait + execution). Record the request start and end times.
- **Overhead.** Appending to a `deque` costs very little. Compute percentiles in the
  endpoint, not in the inference loop.
- **Bandwidth limits.** PCM needs privileged access (the collector already runs
  `privileged`). DRAM counters on a new CPU depend on the PCM version. Check on each
  target SKU.
- **Clock alignment.** All services use the host clock (host network, same machine),
  so ISO timestamps line up. Cross-machine setups would need NTP.

## 6. Files changed

| Component | Files |
|---|---|
| ai-ecg | `backend/inference_stats.py` (new), `backend/inference/embedding_engine.py`, `backend/app.py` |
| 3d-pose-estimation | `src/inference_stats.py` (new), `src/inference.py`, `src/controller_start_stop.py` |
| rppg | `src/inference_stats.py` (new), `src/inference_engine.py`, `src/controller_start_stop.py` |
| aggregator | `aggregator/telemetry.py` (new), `aggregator/server.py` |
| ui | `services/api.ts`, `redux/slices/metricsSlice.ts`, `components/common/MetricsPoller.tsx`, `components/RightPanel/ResourceUtilizationAccordion.tsx`, `assets/css/ResourceUtilizationAccordion.css` |
| compose | `docker-compose.yaml`: comment only |
| metrics-collector (`performance-tools`) | `live-metrics/metrics_parser.py` (`build_mem_bandwidth_series()`, `mem_bandwidth` in `/metrics`), `live-metrics/metrics_api.py`, `live-metrics/README.md` |

## 7. How to verify

```bash
curl -s localhost:8000/inference-stats | jq '{device, status, p50, p95}'   # ai-ecg
curl -s localhost:8083/inference-stats | jq '{device, status, p50, p95}'   # 3d-pose
curl -s localhost:8084/inference-stats | jq '{device, status, p50, p95}'   # rppg
curl -s localhost:8001/platform-telemetry | jq '.inference | map_values(.status)'
curl -s localhost:8001/metrics | jq '.mem_bandwidth[-1]'
```

1. Bandwidth: run a memory-heavy load (for example `stress-ng --stream 4`). READ/WRITE
   in the UI should rise and match `pcm` output on the host.
2. Latency: switch `POSE_3D_DEVICE` between `CPU` and `GPU` in `configs/device.env`. The
   panel should show the new device label and a different p95.
3. Contention: add rooms one at a time. Latency p95 and iGPU utilization should rise together.
4. Failure: stop one model service. Its entry should show `unavailable`, and the other
   charts should keep updating.
