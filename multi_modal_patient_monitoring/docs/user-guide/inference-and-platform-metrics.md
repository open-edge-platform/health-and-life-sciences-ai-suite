# Real-Time Platform Sizing and Resource Telemetry

**Windows preview:** The privileged Linux collector described below is disabled.
The Windows proxy returns configured device names and empty telemetry series,
not Windows hardware measurements. To check actual execution devices and model
timings, use the [Windows inference snapshots](./get-started/windows.md#5-verify-the-running-application)
in `metrics/inference_*.json`. The `avg` field is model inference time in milliseconds,
not end-to-end video or dashboard latency.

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
    ECG["ai-ecg<br/>instrument(model)"]
    POSE["3dpose-estimation<br/>instrument(model)"]
    RPPG["rppg<br/>instrument(model)"]
  end
  DIR[("./metrics<br/>inference_*.json")]
  COL["metrics-collector :9000<br/>GET /metrics<br/>(+ mem_bandwidth, + inference)"]
  AGG["patient-monitoring-aggregator :8001<br/>GET /metrics (proxy, unchanged)"]
  UI["UI<br/>MetricsPoller → metricsSlice<br/>Resource Utilization accordion"]

  ECG -. snapshot every 1 s .-> DIR
  POSE -.-> DIR
  RPPG -.-> DIR
  DIR -. read .-> COL
  COL --> AGG
  AGG --> UI
```

Both new signals come from the metrics-collector's existing `GET /metrics`. MMPM has no
telemetry code of its own: no extra endpoints, no parser, no aggregator fan-out.

### 3.1 Where the latency code lives

Per-model latency is measured by `inference-metrics`, a small library in the upstream
`performance-tools` repository (the same repository that builds the metrics-collector image).
Any service that runs a model in-process can use it, not only MMPM.

Earlier versions of this design were dropped:

- **A copy of the timing code in each service plus `GET /inference-stats`, polled by the
  aggregator.** It worked, but meant three identical files, manual timing around every infer
  call, and one model per service.
- **Pushing latency inside the vitals stream.** rPPG in SDC mode sends vitals to sdc-gateway,
  not to the aggregator; `pose.proto` has no metadata field; and telemetry should not be mixed
  with clinical data.

### 3.2 Model services: wrap the compiled model

Each service changes one line, where it compiles the model:

```python
from inference_metrics import instrument

self.compiled_model = instrument(core.compile_model(model, device), workload="rppg",
                                 model="mtts_can", batch_size=10)
```

`instrument()` returns a proxy for the compiled model:

1. Every call to the model is timed with `time.perf_counter()`. Only the OpenVINO call is
   timed, not pre- or post-processing.
2. All other attributes (`.inputs`, `.output(0)`, ...) pass through, so the rest of the service
   code is unchanged.
3. The device comes from the compiled model (`EXECUTION_DEVICES`, for example `GPU.0`), so it
   shows the real device even with `AUTO` or after a fallback to CPU.
4. The first 3 calls are skipped (warm-up / first-inference compile on GPU/NPU). Samples of the
   last 60 s are kept per `(workload, model)`.
5. A background thread rewrites `inference_<workload>__<model>.json` in
   `INFERENCE_METRICS_DIR` once per second (atomic replace). If the directory is not writable it
   logs one warning and inference continues.

| Service | Where | `workload` | Notes |
|---|---|---|---|
| ai-ecg | `inference/embedding_engine.py` | `ai-ecg` | About 1 sample/s. `time.time()` for the existing `inference_ms` field was also changed to `perf_counter()` |
| 3d-pose | `src/inference.py` | `3d-pose` | The existing outer timer and log line are unchanged |
| rppg | `src/inference_engine.py` | `rppg` | One sample per batch. `per_frame_avg` / `per_frame_p95` = batch value / `batch_size` |

Wiring, for each of the three services:

- `docker-compose.yaml`: `INFERENCE_METRICS_DIR=/metrics` and the volume `./metrics:/metrics`.
  This is the same host folder the collector mounts as its results directory.
- `Dockerfile`: the library is installed with pip straight from the `performance-tools`
  repository, after the GPU/NPU driver layers:

  ```dockerfile
  ARG INFERENCE_METRICS_SOURCE=git+https://github.com/intel-retail/performance-tools.git@main#subdirectory=inference-metrics
  RUN apt-get update && apt-get install -y --no-install-recommends git \
      && rm -rf /var/lib/apt/lists/* \
      && pip install --no-cache-dir "${INFERENCE_METRICS_SOURCE}"
  ```

  No setting is needed for a normal build. To build against a fork or a branch (for example
  before the library is merged to `main`), set `INFERENCE_METRICS_SOURCE` in the environment;
  compose passes it through as a build argument:

  ```bash
  export INFERENCE_METRICS_SOURCE="git+https://github.com/<user>/performance-tools.git@<branch>#subdirectory=inference-metrics"
  ```

### 3.3 Metrics collector: `inference` in `GET /metrics`

`build_inference_stats()` in `live-metrics/metrics_parser.py` reads every `inference_*.json` in
the results directory and returns them as a list under `inference`:

```json
"inference": [
  {
    "workload": "rppg", "model": "mtts_can", "device": "GPU.0", "batch_size": 10,
    "unit": "ms", "window_s": 60.0, "status": "active", "count": 35,
    "last": 3.67, "avg": 4.4, "p50": 4.2, "p95": 8.06, "p99": 9.2, "throughput_per_s": 0.72,
    "samples": [["2026-12-08T12:55:50+00:00", 3.9], ["2026-12-08T12:55:51+00:00", 3.67]],
    "per_frame_avg": 0.44, "per_frame_p95": 0.81
  }
]
```

| `status` | Meaning |
|---|---|
| `active` | Inference ran in the last 60 s |
| `idle` | The service is up, but the workload is stopped (`count: 0`) |
| `unavailable` | The snapshot was not refreshed for 15 s, so the service is down. No numbers are returned |

`samples` are per-second averages with UTC timestamps. The aggregator's `/metrics` proxy passes
the list through unchanged, as do `/platform-info`, `/memory` and `/workload-devices`.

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

**Image requirement:** bandwidth and inference latency need a `retail-benchmark` image that
includes these live-metrics changes. On older images, `/metrics` has no `mem_bandwidth` or
`inference` key, and the UI simply hides those two cards. Everything else still works.

PCM writes `pcm.csv` in 8 KB blocks, about 35 rows at a time. The newest bandwidth point can
therefore be up to about 35 s behind "now", and the first points appear about 35 s after the
metrics collector starts. Until then the card shows *Waiting for data...*.

### 3.5 UI

- `services/api.ts`: `getResourceMetrics()` has optional `mem_bandwidth` and `inference` fields,
  and there is an `InferenceStats` type.
- `metricsSlice`: `resources.mem_bandwidth` and `resources.inference`, both filled from `/metrics`.
- `MetricsPoller`: unchanged. It still makes one `/api/metrics` call every 3 s.
- `ResourceUtilizationAccordion` gets two new cards next to CPU, Memory, GPU and NPU:
  - **Memory Bandwidth**: read and write lines in GB/s. Hidden when `/metrics` has no
    `mem_bandwidth`.
  - **Inference Latency**: a table with one row per model and the columns device, rooms, p50,
    p95 and infer/s, or the status (`idle` / `unavailable`). In SDC mode every patient room
    runs its own copy of each model and publishes it as `<workload>-<room-id>`; the row then
    shows the number of rooms running the model, the average p50, the highest p95 and the
    total inferences per second. Hidden when `/metrics` has no `inference` entries.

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
| Timestamps | Epoch ms, or ISO | ISO strings in UTC. Latency samples carry `+00:00`; the collector's own series have no zone suffix and the UI reads them as UTC |
| Memory bandwidth source | Change the collector image, or read `pcm.csv` in the aggregator | Collector `/metrics` (`mem_bandwidth`), so all `retail-benchmark` users get it and MMPM needs no file mount |
| Latency code location | A copy per service, a shared folder in MMPM, or `performance-tools` | `performance-tools` (`inference-metrics`), so any application can reuse it |
| Latency transport | Services expose HTTP and are polled, or snapshot files in the collector's results folder | Snapshot files. Services need no web server, and the collector keeps reading only its results folder |

## 5. Caveats

- **Contention is the signal.** All three models can share the iGPU and DRAM, so
  latency rises as rooms are added. Do not smooth this away.
- **Warm-up.** The first inference on GPU/NPU includes compilation. Exclude it.
- **Async inference.** `instrument()` times direct calls to the compiled model. Requests made
  through `create_infer_request()` or `AsyncInferQueue` are not timed, and "latency" would then
  mean queue wait + execution.
- **Overhead.** Recording a sample is one `deque` append. Percentiles are computed once per
  second in the publisher thread, not in the inference loop.
- **One process per model name.** Two processes must not publish the same `(workload, model)`;
  they would overwrite each other's snapshot. The per-room workers therefore publish as
  `<workload>-<room-id>`, and their snapshot is deleted when the worker stops.
- **Build order.** MMPM source builds need `inference-metrics` to exist in `performance-tools`
  (`main` by default, or the repository and branch given in `INFERENCE_METRICS_SOURCE`).
- **Bandwidth limits.** PCM needs privileged access (the collector already runs
  `privileged`). DRAM counters on a new CPU depend on the PCM version. Check on each
  target SKU.
- **Clock alignment.** All services use the host clock (host network, same machine),
  so ISO timestamps line up. Cross-machine setups would need NTP.

## 6. Files changed

| Component | Files |
|---|---|
| ai-ecg | `backend/inference/embedding_engine.py`, `backend/Dockerfile` |
| 3d-pose-estimation | `src/inference.py`, `Dockerfile` |
| rppg | `src/inference_engine.py`, `Dockerfile` |
| aggregator | None |
| ui | `services/api.ts`, `redux/slices/metricsSlice.ts`, `components/RightPanel/ResourceUtilizationAccordion.tsx`, `assets/css/ResourceUtilizationAccordion.css`, `components/common/Body.tsx` |
| compose | `docker-compose.yaml`: for the three model services, `INFERENCE_METRICS_DIR`, the `./metrics` volume and the optional `INFERENCE_METRICS_SOURCE` build argument |
| `performance-tools` | `inference-metrics/` (new library), `live-metrics/metrics_parser.py` (`build_mem_bandwidth_series()`, `build_inference_stats()`), `live-metrics/metrics_api.py`, `live-metrics/README.md` |

## 7. How to verify

```bash
curl -s localhost:8001/metrics | jq '.inference[] | {workload, model, device, status, p50, p95}'
curl -s localhost:8001/metrics | jq '.mem_bandwidth[-1]'
ls metrics/inference_*.json
```

1. Bandwidth: run a memory-heavy load (for example `stress-ng --stream 4`). READ/WRITE
   in the UI should rise and match `pcm` output on the host.
2. Latency: switch `POSE_3D_DEVICE` between `CPU` and `GPU` in `configs/device.env`. The
   panel should show the new device label and a different p95.
3. Contention: in SDC mode, add rooms one at a time. Latency p95 and iGPU utilization should
   rise together, and the **Rooms** column should count up.
4. Failure: stop one model service. Its entry should show `unavailable`, and the other
   charts should keep updating.
