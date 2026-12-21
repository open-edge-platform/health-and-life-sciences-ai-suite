# Multi-Modal Patient Monitoring

> [!NOTE]
> This application is for **reference and evaluation purposes only**. It is
> **not intended for direct use in clinical or diagnostic environments** and is not
> validated for such a purpose.


The Multi-Modal Patient Monitoring application is a reference solution that demonstrates how
**multiple AI pipelines can run simultaneously on a single Intel‑powered edge device**,
providing workflows that mimic a consolidated patient monitoring application.

You can view four key patient monitoring workloads side‑by‑side through a GUI dashboard.
Each workload displays:

- MDPnP OpenICE device integration (running mock vital signs and device data)
- 3D pose estimation (OpenVINO webcam demo)
- Mock AI‑ECG analysis data
- Remote PPG (rPPG) for mock contactless vital sign estimation

Outputs from these workloads are consolidated into a 2×2 layout, showing each stream in its own quadrant while sharing a single Intel Core Ultra CPU + iGPU + NPU platform. This helps validate BOM reduction and deployment simplification by consolidating multi‑modal AI on one edge system.

The solution is intended to:

- Showcase multi‑modal AI capabilities of Intel Core Ultra
- Run Linux containers on Ubuntu 24.04 or on Windows 11 through Docker Desktop and WSL 2 (preview)
- Be startable with a **single command** from a clean system (end‑to‑end setup and launch targeted in ≤ 30 minutes)

Secure provisioning (for example, Polaris Peak integration) is not part of the initial implementation, but the architecture is intended to be extensible for future security integrations.

## Get Started

- [Windows 11 setup and troubleshooting](./docs/user-guide/get-started/windows.md): PowerShell, Docker Desktop, WSL 2 and model downloads.
- [Ubuntu setup](./docs/user-guide/get-started.md): Docker Engine, Make and Bash.
- [System requirements](./docs/user-guide/get-started/system-requirements.md): Hardware, software and network requirements.

Both platforms require [three manually staged source models](./docs/user-guide/get-started.md#4-stage-models-manually)
under `models/downloads`, even when using prebuilt images.

### Windows 11 Docker Preview

After [preparing Windows and staging the models](./docs/user-guide/get-started/windows.md),
start Docker Desktop in Linux container mode. From this directory in PowerShell,
choose **one** command:

```powershell
# First run: obtain published images
.\start_win.bat

# Subsequent runs: use images already in Docker Desktop
.\start_win.bat -UseLocalImages

# No compatible GPU: run all three models on CPU
.\start_win.bat -PoseDevice CPU -RppgDevice CPU -EcgDevice CPU
```

Open <http://localhost:3000> and press **Start** to stream simulated data.
Run `.\stop_win.bat` to shut down the stack or before [switching to SDC](./docs/user-guide/get-started/windows.md#switch-between-openice-and-sdc).

OpenICE is the default. AI-ECG, rPPG and 3D pose default to GPU, and MDPnP uses CPU.
See [device selection](./docs/user-guide/get-started/windows.md#change-inference-devices)
for per-model overrides and NPU limitations. Windows host telemetry is unavailable.

## How It Works

At a high level, the system is composed of several microservices that work together to ingest patient signals and video, run AI models on Intel hardware (CPU, GPU, and NPU), aggregate results, and expose them to a UI for clinicians.

![MMPM end-to-end HLD](./docs/user-guide/_assets/hld-sdc-e2e-flow.png)

[Editable SVG](./docs/user-guide/_assets/hld-sdc-e2e-flow.svg)

For details, see [How it Works](./docs/user-guide/how-it-works.md).

## Learn More

For detailed information about system requirements, architecture, and how the application works, see the:

- [Full Documentation](./docs/user-guide/index.md)
- [Release Notes](./docs/user-guide/release-notes.md)

## Disclaimer

Intel is committed to respecting human rights and avoiding complicity in human rights abuses. See [Intel's Global Human Rights Principles](https://www.intel.com/content/www/us/en/policy/policy-human-rights.html). Intel's products and software are intended only to be used in applications that do not cause or contribute to a violation of an internationally recognized human right.  
