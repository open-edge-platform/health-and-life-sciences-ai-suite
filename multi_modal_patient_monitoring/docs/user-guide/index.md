# Multi-Modal Patient Monitoring

<!--hide_directive
::::{container} component_header_row
<div class="component_card_widget">
  <a class="icon_github" href="https://github.com/open-edge-platform/health-and-life-sciences-ai-suite/tree/main/multi_modal_patient_monitoring">
     GitHub
  </a>
  <a class="icon_document" href="https://github.com/open-edge-platform/health-and-life-sciences-ai-suite/blob/main/multi_modal_patient_monitoring/README.md">
     Readme
  </a>
</div>
hide_directive-->

> [!NOTE]
> This application is for **reference and evaluation purposes only**. It is
> **not intended for direct use in clinical or diagnostic environments** and is not
> validated for such a purpose.

<!--hide_directive :::: hide_directive-->

The Multi-Modal Patient Monitoring application is a reference solution that demonstrates how
multiple AI pipelines can run simultaneously on a single Intel® platform, providing
workflows that mimic a consolidated patient monitoring application.

It combines several representative AI workloads and services:

- **rPPG (Remote Photoplethysmography):** Contactless heart and respiratory rate estimation
  from facial video.
- **3D-Pose Estimation:** 3D human pose detection from video.
- **AI-ECG:** ECG rhythm classification from simulated ECG waveforms.
- **MDPNP (Medical Device Plug-and-Play):** Getting metrics of three simulated devices such
  as ECG, BP and CO2.
- **Patient Monitoring Aggregator:** Central service that collects and aggregates vitals from
  all AI workloads.
- **Metrics Collector (Linux only):** Gathers hardware and system telemetry (CPU, GPU, NPU, power) from
  the host.
- **UI:** Web-based dashboard for visualizing waveforms, numeric vitals, and system status.

Together, these components illustrate how vision- and signal-based AI workloads can be
orchestrated, monitored, and visualized in a clinical-style scenario.

## Supporting Resources

- [Run on Windows 11](./get-started/windows.md) – Set up Docker Desktop and WSL 2, stage models,
  launch from PowerShell, verify inference and troubleshoot the Windows preview.
- [Get Started on Linux](./get-started.md) – Build and run the application using `make` and Docker.
- [System Requirements](./get-started/system-requirements.md) – Hardware, software, and network requirements, plus an overview of the AI models used by each workload.
- [How It Works](./how-it-works.md) – High-level architecture, service responsibilities, and
  data/control flows.
- [Inference and Platform Metrics](./inference-and-platform-metrics.md) – Per-model inference
  latency and CPU, GPU, NPU, and memory bandwidth telemetry for platform sizing.
- [Release Notes](./release-notes.md) – Version history and known issues.



<!--hide_directive
:::{toctree}
:hidden:

Get Started <get-started.md>
How It Works <how-it-works.md>
Simulate Patient Rooms <sdc-simulator-overview.md>
Use SDC as Device Source <sdc-device-source.md>
Inference and Platform Metrics <inference-and-platform-metrics.md>
Release Notes <release-notes.md>

:::
hide_directive-->
