# How It Works

This section describes the overall architecture of the Multi‑modal Patient Monitoring application and explains the functions of each service.

## High‑level Architecture

At a high level, the system is composed of several microservices that work together to ingest
patient signals and video, run AI models on Intel hardware (CPU, GPU, and NPU), aggregate
results, and expose them to a UI for clinicians.

The main services in this deployment are:

- [Patient Monitoring Assets](#patient-monitoring-assets-service)
- [Patient Monitoring Aggregator](#patient-monitoring-aggregator-service)
- [rPPG (Remote Photoplethysmography)](#rppg-service)
- [Metrics Collector](#metrics-collector-service)
- [UI](#ui-service)
- [SDC Bedside-Device Source](#sdc-bedside-device-source)

The following sections describe each service in more detail.

### Windows deployment

The [Windows preview](./get-started/windows.md) uses the same Linux images on
Docker Desktop with WSL 2. The Windows launch sequence is:

1. `start_win.bat` calls `scripts/windows/mmpm.ps1 run` and forwards the options.
2. PowerShell checks Docker and model paths, chooses OpenICE or SDC and sets
  the control URLs and gRPC ports for that source.
3. Compose merges `docker-compose.yaml`, `docker-compose.windows.yaml` and the
  device settings generated in memory. The launcher checks accelerator access
  in the selected images before starting the application.
4. The backend services share the aggregator's private network namespace. They
  can keep using `localhost` to talk to each other without exposing those ports
  to Windows. The UI's Nginx proxy forwards `/api/` to port `8001` and
  `/pose-stream/` to port `8085` on that network. Only `127.0.0.1:3000` is
  published on Windows.
5. Compose runs the containers in the background. After the assets job succeeds,
  the model services can load their converted files. Press **Start** in the
  browser to stream the simulated workloads. Closing PowerShell does not stop
  Docker. Use `stop_win.bat` to remove the stack.

### Patient Monitoring Assets Service

The **patient-monitoring-assets** service is responsible for preparing all AI assets required
by the workload:

- Reads manually staged source models from the shared `models/downloads` folder and converts
  or quantizes them into runtime artifacts (for example, OpenVINO IR format).
- Downloads reference video assets and places them in shared volumes (for example, the `videos`
  volume consumed by rPPG).
- Writes models into a shared `models` volume, making them available to downstream services
  without embedding them directly in each container.

This service typically runs to completion at startup and then exits once all artifacts are
prepared.

### Patient Monitoring Aggregator Service

The **patient-monitoring-aggregator** service is the central gRPC endpoint for vital signs:

- Exposes gRPC APIs that accept waveform and numeric vitals from producer services such as
  rPPG.
- Maintains per‑patient (or per‑device) state, including time‑series histories of vitals.
- Computes or stores aggregated metrics that can be consumed by the UI or other downstream
  components.

In the default configuration, the aggregator listens on a gRPC port (for example, 50051) and
is reachable by all AI producer services over the host network.

### RPPG Service

The rPPG service performs remote photoplethysmography on patient video streams to estimate heart rate (HR) and respiratory rate (RR):

- **Video ingestion:** Reads frames from the shared `videos` volume (for example, `sample.mp4`)
  using `VideoHandler`, with optional looping and frame‑rate adaptation.
- **Preprocessing:** Crops a region of interest (ROI) on the face and resizes frames to the
  model input size using `Preprocessor`. Frames are accumulated into batches.
- **AI inference:** Runs the MTTS‑CAN OpenVINO model using the `InferenceEngine`, targeting
  Intel GPU or NPU (`RPPG_DEVICE`) with automatic fallback to CPU when needed.
- **Post‑processing:** Converts raw model output into pulse and respiration waveforms and
  derives numeric HR and RR estimates using `SignalPostprocessor`.
- **Streaming to aggregator:** Packages results into waveform and numeric vitals and streams
  them to the patient‑monitoring‑aggregator via the `RPPGGRPCClient`.

The rPPG service also exposes a small HTTP control API to start/stop streaming, allowing dynamic control during demos or testing.

### Metrics Collector Service (Linux only)

The **metrics-collector** service gathers hardware and system metrics from the host to provide
observability of AI workloads:

- Runs in a privileged container with access to host devices (for example, `/dev/dri`,
  `/dev/accel/accel0`) and system paths under `/sys` and `/proc`.
- Collects GPU, NPU, CPU, memory, and power statistics from telemetry tools and kernel
  interfaces.
- Writes raw logs (for example, qmassa JSON and NPU CSV) into a shared metrics directory, and
  can expose summarized metrics via its own API.

These metrics are useful for validating that AI workloads are correctly utilizing Intel
accelerators, and for performance benchmarking.

### UI Service

The **ui** service provides a web‑based dashboard for clinicians or developers:

- Connects to the patient‑monitoring‑aggregator to retrieve current and historical vitals.
- Visualizes waveforms (e.g., pulse and respiration) and numeric vitals (e.g., HR, RR) in real
  time.
- May also integrate system‑level metrics from the metrics‑collector to show hardware utilization alongside clinical signals.

The UI is typically exposed on a configurable HTTP port (for example, 3000) and accessed via a standard web browser.

### SDC Bedside-Device Source

Set `DEVICE_SOURCE=sdc` to replace the OpenICE/DDS bedside-device path with IEEE 11073 SDC.
The SDC services are optional; the default source remains OpenICE.

The `sdc-gateway` service contains the bedside-device simulator and publishes each simulated
room as an SDC provider using the `sdc11073` library. Each provider has its own device model
(MDIB), standard metric codes and units, and a location such as `MMPM/ICU/room-01`. WS-Discovery
announces providers on UDP multicast port `3702`; consumers retrieve the MDIB and subscribe to
metric and waveform reports over HTTP. SDC TLS can be enabled by configuring `SDC_SSL_DIR`.

Each simulated room publishes numeric vitals about once per second and waveforms in 200 ms
chunks. The simulator generates ECG lead II at 250 Hz, pleth at 100 Hz, arterial pressure at
120 Hz, and CO2 at 20 Hz. These are sample waveforms generated by the simulator, not recordings.

The `sdc-bridge` service discovers providers in the configured facility, subscribes to their
reports, maps the SDC codes to the existing MMPM vital names, and forwards updates to the
patient-monitoring aggregator over gRPC. The UI displays all discovered rooms on the Central
station page. `room-01` is the primary room. With the default per-room AI setting,
each additional AI room starts extra inference workers and increases resource use.

## Data and Control Flows

Putting the pieces together:

1. **Assets initialization** – patient-monitoring-assets populates the shared `models` and
   `videos` volumes.
2. **RPPG inference** – the rPPG service reads video frames, preprocesses them, and runs the model on Intel hardware (CPU/GPU/NPU) via OpenVINO.
3. **Vitals aggregation** – rPPG streams vitals directly to the aggregator in OpenICE
  mode or through the gateway and bridge in SDC mode.
4. **Monitoring and observability** – the models write inference snapshots on both
  platforms. The Linux metrics collector also records host utilization.
5. **Visualization** – the UI queries the aggregator (and optionally metrics endpoints) to
   present vitals and system status to end‑users.

This modular architecture allows each component to be developed, deployed, and scaled independently while sharing common assets and infrastructure.

Bedside-device data can come from OpenICE (default) or from IEEE 11073 SDC. In SDC mode, the
Central station shows all discovered simulated rooms.
