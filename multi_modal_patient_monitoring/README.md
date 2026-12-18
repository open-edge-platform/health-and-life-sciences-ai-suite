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
- Run on Ubuntu 24.04 with containerized workloads
- Be startable with a **single command** from a clean system (end‑to‑end setup and launch targeted in ≤ 30 minutes)

Secure provisioning (for example, Polaris Peak integration) is not part of the initial implementation, but the architecture is intended to be extensible for future security integrations.

## Get Started

To see the system requirements and other installations, see the following guides:

- [Get Started](./docs/user-guide/get-started.md): Follow step-by-step instructions to set up the application.
- [System Requirements](./docs/user-guide/get-started/system-requirements.md): Check the hardware and software requirements for deploying the application.

### Manual Model Staging (Required)

Before running `make run`, place source models in these exact paths:

- `models/downloads/rppg/`
- `models/downloads/3d-pose/`
- `models/downloads/ai-ecg/` (local Hugging Face model folder)

`make run` on Linux and `setup_win.bat` or `start_win.bat` on Windows validate these paths.

### Windows 11 CPU Preview

Use Docker Desktop with the WSL 2 backend, **Linux containers**, and Docker Compose
2.24.4 or newer. No Windows installation of Make, Java, or Gradle is needed. This
preview uses the existing Linux images. It does not install Docker, drivers, or models.

Review [model staging and licensing](./docs/user-guide/get-started.md#4-stage-models-manually).
Place `mtts_can.hdf5` under `models/downloads/rppg/` and `human-pose-estimation-3d.tar.gz`
under `models/downloads/3d-pose/`. With the Hugging Face CLI installed, run the following
from the project directory in PowerShell:

```powershell
hf download Edoardo-BS/hubert-ecg-small --local-dir models/downloads/ai-ecg/hubert-ecg-small
.\setup_win.bat
.\start_win.bat
```

Open <http://localhost:3000> and press **Start**. Check for simulated bedside
waveforms, ECG results, rPPG readings and moving pose video. Startup may take longer
on the first run while the assets container prepares models and downloads videos.

```powershell
.\stop_win.bat
.\start_win.bat --sdc -SdcExtraDevices "room,room"
```

Stop the stack before switching profiles. In SDC mode, verify that rooms appear
on the Central station and that adding and removing a room works. Use `-DeviceSource openice`
to override `DEVICE_SOURCE` in the environment or `configs/device.env`. Add `-Tag <tag>`
to select a different image tag, or `--build` to build locally. Local OpenICE builds
initialize the Git submodule automatically. Use a fresh checkout with LF line endings
for Linux shell scripts and `gradlew`.

If all images for your profile are already loaded into Docker Desktop, start with
`.\start_win.bat -UseLocalImages` or `.\start_win.bat --sdc -UseLocalImages` to skip
registry pulls. This option cannot be combined with `--build`. The assets service
still needs network access for any missing reference videos.

The PowerShell launcher also accepts `init-mdpnp`, `build-mdpnp`, `build-dds-bridge`,
`precheck-models`, `config`, `run`, and `down`. The two build commands compile inside
Docker builder stages, not into Windows host directories. To test both merged profiles
without models or a running Docker engine, run `.\scripts\windows\test-config.ps1`
with the Docker CLI and Compose plugin installed.

The Windows override shares the aggregator's private network namespace among backend
containers so their loopback connections still work. Only the local dashboard port is
published. The preview targets simulated devices; LAN discovery and Intel GPU/NPU
access are not validated. Windows host telemetry and dashboard inference charts are
unavailable in this mode. Empty charts are not measurements. Linux deployments
continue to use `make` and the original Compose file.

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
