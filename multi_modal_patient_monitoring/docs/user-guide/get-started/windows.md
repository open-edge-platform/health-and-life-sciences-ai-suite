# Run on Windows 11

This preview runs the same Linux container images as the Ubuntu deployment.
Docker Desktop uses WSL 2 to provide the Linux kernel. Run the commands below
in **Windows PowerShell**, not in a Linux shell. This demo uses simulated data
and sample recordings. It is not for clinical or diagnostic use.

## Already set up?

Start Docker Desktop and open PowerShell in the `multi_modal_patient_monitoring`
folder containing `start_win.bat`. If you have already downloaded the images
for the selected profile and staged the models, run:

```powershell
.\start_win.bat -UseLocalImages
```

Open <http://localhost:3000> and press **Start**. The command starts the
containers; the button starts the simulated streams. If this is a new PC or
checkout, follow the first-run steps below instead.

To pause the streams, press **Stop** in the dashboard. To shut down the stack:

```powershell
.\stop_win.bat
```

This removes the application containers and network, not your downloaded
images, models, videos or metrics. Closing the browser or terminal does not
stop the detached containers.

## 1. Prepare Windows

Use a Windows 11 x64 PC with virtualization enabled, an Intel CPU and enough
memory and disk space for Docker and the models. See [System Requirements](./system-requirements.md).
Install [Git for Windows](https://git-scm.com/download/win). The application
does not require Windows installations of Make, Bash, Java or Gradle.

1. If WSL is not installed, open **PowerShell as Administrator** and run
   `wsl --install --no-distribution`. Restart Windows if requested. Docker Desktop
   does not require a separate Ubuntu distribution.
2. Install [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/).
   Start Docker Desktop, use the **WSL 2 based engine** and select **Linux
   containers**. If the menu offers **Switch to Windows containers**, you are
   already in Linux container mode. Docker Desktop host networking is not needed.
3. Open a new, non-administrator PowerShell window. Check the installation:

```powershell
wsl --version
wsl --list --verbose
docker info --format '{{.OSType}}'
docker compose version --short
```

Expect WSL 2, `linux` from Docker and Compose **2.24.4 or newer**. If the engine
is not responding, wait for Docker Desktop to finish starting before continuing.

## 2. Open the project

If you already have the project, open its `multi_modal_patient_monitoring`
folder in VS Code and select **Terminal > New Terminal**. Otherwise, from a
writable parent directory, clone the repository:

```powershell
git clone --filter=blob:none --sparse https://github.com/open-edge-platform/health-and-life-sciences-ai-suite.git
Set-Location .\health-and-life-sciences-ai-suite
git sparse-checkout set multi_modal_patient_monitoring
Set-Location .\multi_modal_patient_monitoring
```

Check that you are in the right folder and that your checkout includes the
Windows launcher. If the scripts are missing, use the branch or release that
contains the Windows changes.

```powershell
Get-Item .\setup_win.bat, .\start_win.bat, .\stop_win.bat, .\scripts\windows\mmpm.ps1
```

Run the remaining commands from this folder. If you use a corporate proxy,
configure **Docker Desktop > Settings > Proxies** for registry access before
the first pull. For model and video downloads, use your organization's proxy
settings in PowerShell (`HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY`); include
`localhost,127.0.0.1` in the proxy exceptions.

## 3. Stage the three source models

Review the [third-party model terms](../get-started.md#4-stage-models-manually)
before downloading. Prebuilt images do **not** include the source models.
Skip downloads for files you already have. Create the destination folders:

```powershell
New-Item -ItemType Directory -Force -Path .\models\downloads\rppg, .\models\downloads\3d-pose, .\models\downloads\ai-ecg
```

1. Download [MTTS-CAN](https://github.com/xliucs/MTTS-CAN/raw/main/mtts_can.hdf5)
   into `models\downloads\rppg` as `mtts_can.hdf5`.
2. Download [Human Pose Estimation 3D](https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/human-pose-estimation-3d-0001/human-pose-estimation-3d.tar.gz)
   into `models\downloads\3d-pose`. Keep the original `.tar.gz` archive intact.
3. Download the complete [HuBERT-ECG Small](https://huggingface.co/Edoardo-BS/hubert-ecg-small)
   repository, including its weights, configuration and Python model file.
   With the Hugging Face CLI installed, run:

```powershell
hf download Edoardo-BS/hubert-ecg-small --local-dir .\models\downloads\ai-ecg\hubert-ecg-small
```

If `hf` is not installed, use this alternative with Python 3.12 and the Windows
Python launcher. This isolated environment is only for downloading the model:

```powershell
py -3.12 -m venv .\venv
.\venv\Scripts\python.exe -m pip install --upgrade huggingface_hub
.\venv\Scripts\hf.exe download Edoardo-BS/hubert-ecg-small --local-dir .\models\downloads\ai-ecg\hubert-ecg-small
```

The resulting layout should include:

```text
models/downloads/
  rppg/mtts_can.hdf5
  3d-pose/human-pose-estimation-3d.tar.gz
  ai-ecg/hubert-ecg-small/
    config.json
    hubert_ecg.py
    model.safetensors
```

Check the paths without downloading images or starting containers:

```powershell
.\scripts\windows\mmpm.ps1 precheck-models
```

This checks two files and the ECG directory, not the integrity of the weights.
The assets container performs conversion at startup and downloads missing
reference videos. Leave the source files in place for subsequent launches.

## 4. Choose one startup command

The default profile is **OpenICE**. AI-ECG, rPPG and 3D pose default to
**GPU**; MDPnP uses CPU. For the first run with supported Intel graphics and
registry access, use:

```powershell
.\start_win.bat
```

This runs the checks, obtains images, probes the requested accelerators, and
starts the services. You do not have to run `setup` separately. On a PC without
a compatible GPU, use this command **instead**:

```powershell
.\start_win.bat -EcgDevice CPU -RppgDevice CPU -PoseDevice CPU
```

Choose the image source for your situation:

| Situation | Command |
|---|---|
| Pull published images, default tag `latest` | `.\start_win.bat` |
| Use already loaded images without pulling or building | `.\start_win.bat -UseLocalImages` |
| Build the images from this checkout | `.\start_win.bat -Build` |
| Check prerequisites with existing GPU images, without starting the application | `.\setup_win.bat` |

`setup` does not install software, stage models, pull images or build them.
With GPU selected, it needs the corresponding images locally. `-UseLocalImages`
does not guarantee offline startup if videos are missing. Do not combine it
with `-Build`. Local OpenICE builds initialize the MDPnP Git submodule and may
need internet access for base images and dependencies. Use `-Tag` with the
same published tag on setup and startup if you are not using `latest`.

## 5. Verify the running application

When the launcher prints the URL, open <http://localhost:3000>. Wait for the
services to initialize, then press **Start**. In OpenICE mode check for all four:

- rPPG heart and respiratory rates after the first video batches.
- AI-ECG rhythm results and leads from the sample ECG files.
- MD PnP simulated bedside waveforms and numeric vitals.
- A moving 3D pose video feed.

To check from PowerShell:

```powershell
docker ps -a --format 'table {{.Names}}\t{{.Status}}'
Invoke-RestMethod http://localhost:3000/api/health
(Invoke-RestMethod http://localhost:3000/api/workload-devices).devices
```

Expect seven running application containers and `patient-monitoring-assets`
in `Exited (0)` state. That job is **supposed to finish**. The health response
checks the aggregator and reports `device_source`; it does not prove inference.
The dashboard's **Workload Devices** lists configured targets. To verify actual
OpenVINO execution after pressing **Start**, check for fresh samples:

```powershell
Get-ChildItem .\metrics\inference_*.json | ForEach-Object {
    $snapshot = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
    [PSCustomObject]@{
        Workload = $snapshot.workload
        Device = $snapshot.device
        Status = $snapshot.status
        Samples = $snapshot.count
        AgeSeconds = [math]::Round(((Get-Date) - $_.LastWriteTime).TotalSeconds)
    }
} | Format-Table -AutoSize
```

Look for `3d-pose`, `ai-ecg` and `rppg` with `active` status, nonzero samples
and a recent update (under 15 seconds). `GPU.0` means the first GPU. Ignore
old files from previous runs. The Linux host collector is disabled on Windows;
the dashboard's utilization, power and latency charts are not Windows telemetry.
Do not interpret missing or zero values as measured usage.

## Change inference devices

Pass `-EcgDevice`, `-RppgDevice` and `-PoseDevice` on each launch. Unspecified
targets revert to GPU. The Windows launcher sets these separately from the
Linux device values in `configs/device.env`. For example, to keep pose on GPU
but run ECG and rPPG on CPU using cached images:

```powershell
.\start_win.bat -UseLocalImages -EcgDevice CPU -RppgDevice CPU
```

Refresh the dashboard and press **Start** after recreating services. Device
choices apply to OpenVINO inference, not every processing step. The OpenECG
rhythm classifier and supporting services still use CPU.

| Target | Windows Docker requirements |
|---|---|
| `CPU` | No GPU or NPU mappings. Explicitly set all three flags for CPU-only mode. |
| `GPU` | Compatible Intel graphics and drivers, `/dev/dxg`, `/dev/dri` and `/usr/lib/wsl` exposed by Docker's Linux VM. |
| `NPU` | Experimental. Requires `/dev/accel/accel0` in Docker and compatible drivers and model. Not available in the tested WSL 2 environment. |

The launcher probes the selected image before starting accelerated services.
A device visible in Windows Device Manager is not necessarily available inside
Docker. If a probe fails, choose CPU for that workload or correct the device
setup. A successful probe does not guarantee that a particular model compiles.

## Switch between OpenICE and SDC

Stop the current stack before switching. On the **first** SDC run, obtain the
two SDC images in addition to the common images:

```powershell
.\stop_win.bat
.\start_win.bat -DeviceSource sdc
```

Open or refresh the dashboard. Confirm **IEEE 11073 SDC**, press **Start**, then
use **Central station > Add patient room**. The first room is created
automatically. Wait for the new room's workers to initialize before checking
its readings. Remove the extra room with its close button. Additional rooms
increase compute and memory use.

For a later launch with both SDC images cached, start with two additional rooms:

```powershell
.\stop_win.bat
.\start_win.bat -Sdc -UseLocalImages -SdcExtraDevices "room,room"
```

To return to OpenICE with its images cached:

```powershell
.\stop_win.bat
.\start_win.bat -DeviceSource openice -UseLocalImages
```

The launcher checks `-DeviceSource` first, then the `DEVICE_SOURCE` environment
variable, then `configs/device.env`. If none is set, it uses OpenICE.
`-Sdc` is shorthand for SDC. Use one selector at a time. The Windows preview
targets the built-in simulators; physical device discovery on the LAN is not validated.

## PowerShell and batch commands

The batch files pass arguments to `scripts\windows\mmpm.ps1`. The script
requires an action. `run` performs startup in sequence; `down` is a separate
action. The browser does not open automatically.

| Batch shortcut | Direct PowerShell equivalent |
|---|---|
| `.\setup_win.bat` | `.\scripts\windows\mmpm.ps1 setup` |
| `.\start_win.bat -UseLocalImages` | `.\scripts\windows\mmpm.ps1 run -UseLocalImages` |
| `.\stop_win.bat` | `.\scripts\windows\mmpm.ps1 down` |

Other actions are `precheck-models`, `config` (print the merged configuration),
`init-mdpnp` (initialize the submodule), `build-mdpnp` and `build-dds-bridge`
(compile the Java components inside Docker builder stages). For a configuration
test without starting containers or loading models, run:

```powershell
.\scripts\windows\test-config.ps1
```

## Troubleshooting

| Symptom | What to check |
|---|---|
| `wsl --install` returns `403 Forbidden` | Use Microsoft's [WSL installation instructions](https://learn.microsoft.com/windows/wsl/install) and the approved x64 MSI from [Microsoft WSL releases](https://github.com/microsoft/WSL/releases/latest). Enable Virtual Machine Platform and restart Windows. Ask IT if software downloads are restricted. |
| `docker` not found or engine unavailable | Start Docker Desktop, reopen PowerShell and repeat `docker info --format '{{.OSType}}'`. The answer must be `linux`. |
| PowerShell script execution blocked | Run the BAT shortcut for setup, start or stop. If your machine's policy blocks the script, contact your administrator. |
| Missing model inputs | Check the folder tree in step 3. Do not extract the pose archive or nest the ECG repository inside another `hubert-ecg-small` folder. |
| `No such image` or `setup` fails on a fresh machine | Run `docker image ls`. Use the registry startup command first, or load the correct tagged images with `docker load -i .\images.tar` if you have an approved Docker image archive. |
| Credential helper errors or registry timeout | Run from a signed-in Windows desktop session. Check Docker Desktop sign-in and proxy settings. Test `docker pull intel/hl-ai-patient-monitoring-aggregator:latest`. Use `-UseLocalImages` only when all required images are present. |
| GPU/NPU device not found or model fails to compile | Retry with all three device flags set to `CPU`. Check the failing workload logs below. |
| Local build reports `^M` or a bad interpreter | Use a checkout with LF line endings for shell scripts and `gradlew`, including the MDPnP submodule. The project includes Git attributes for new checkouts. |
| Port 3000 is in use | Check `docker ps` and `Get-NetTCPConnection -LocalPort 3000`. Stop the previous demo if it owns the port. |
| Browser or `Invoke-RestMethod` cannot connect | Run `docker ps -a`. If there are no application containers, start the stack first. If `ui` exited, inspect `docker logs ui`. With `ui` running, try <http://127.0.0.1:3000/api/health> and check the local proxy exceptions. |
| Dashboard is empty or shows the wrong profile | Refresh the page, check `/api/health`, then press **Start**. Verify the source badge and recent model snapshots. |

To inspect failures, run the relevant commands below. `Exited (1)` for the
assets job is a failure. Check video download access, free disk space, model
files and write permissions for `models`, `videos` and `metrics` before retrying.

```powershell
docker logs --tail 50 patient-monitoring-assets
docker logs --tail 50 patient-monitoring-aggregator
docker logs --tail 50 ai-ecg
docker logs --tail 50 rppg
docker logs --tail 50 3dpose-estimation
docker logs --tail 50 ui
```

Only `127.0.0.1:3000` is published. Use the dashboard's `/api/` and
`/pose-stream/` paths rather than connecting to Linux host ports directly.