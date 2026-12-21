[CmdletBinding()]
param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateSet('setup', 'init-mdpnp', 'build-mdpnp', 'build-dds-bridge', 'precheck-models', 'config', 'run', 'down')]
    [string]$Action,
    [ValidateSet('openice', 'sdc')]
    [string]$DeviceSource,
    [string]$SdcExtraDevices = $env:SDC_EXTRA_DEVICES,
    [string]$Tag = $env:TAG,
    [ValidateSet('CPU', 'GPU', 'NPU')]
    [string]$PoseDevice = 'GPU',
    [ValidateSet('CPU', 'GPU', 'NPU')]
    [string]$RppgDevice = 'GPU',
    [ValidateSet('CPU', 'GPU', 'NPU')]
    [string]$EcgDevice = 'GPU',
    [Alias('-build')]
    [switch]$Build,
    [switch]$UseLocalImages,
    [Alias('-sdc')]
    [switch]$Sdc
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$mdpnp = 'services/mdpnp/mdpnp'

function Confirm-Models {
    $required = @{
        'models/downloads/rppg/mtts_can.hdf5' = 'Leaf'
        'models/downloads/3d-pose/human-pose-estimation-3d.tar.gz' = 'Leaf'
        'models/downloads/ai-ecg/hubert-ecg-small' = 'Container'
    }
    $missing = foreach ($path in $required.Keys) {
        if (-not (Test-Path -LiteralPath $path -PathType $required[$path])) { $path }
    }
    if ($missing) { throw "Missing model inputs: $($missing -join ', '). See docs/user-guide/get-started.md." }
    Write-Host 'All three model inputs are present.'
}

function Initialize-Mdpnp {
    git -c core.autocrlf=false submodule update --init -- $mdpnp
    if ($LASTEXITCODE -ne 0) { throw 'Failed to initialize the MDPnP submodule.' }
}

function Invoke-Docker {
    & docker @args
    if ($LASTEXITCODE -ne 0) { throw "Docker command failed (exit $LASTEXITCODE)." }
}

function Invoke-Stack {
    $override | & docker @compose -f - @args
    if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed (exit $LASTEXITCODE)." }
}

function New-DeviceOverride {
    $devices = @{
        POSE_3D_DEVICE = $PoseDevice.ToUpperInvariant()
        RPPG_DEVICE = $RppgDevice.ToUpperInvariant()
        ECG_DEVICE = $EcgDevice.ToUpperInvariant()
        MDPNP_DEVICE = 'CPU'
    }
    $services = @{ ui = @{ environment = $devices } }
    foreach ($name in $workloads.Keys) {
        $key = $workloads[$name]
        $service = @{ environment = @{ $key = $devices[$key] } }
        switch ($devices[$key]) {
            'GPU' {
                $service.devices = @('/dev/dxg:/dev/dxg', '/dev/dri:/dev/dri')
                $service.volumes = @('/usr/lib/wsl:/usr/lib/wsl:ro')
            }
            'NPU' {
                $service.devices = @('/dev/accel/accel0:/dev/accel/accel0')
                $service.environment.ZE_ENABLE_ALT_DRIVERS = 'libze_intel_npu.so'
            }
        }
        $services[$name] = $service
    }
    return $services
}

function Confirm-Accelerators {
    param($Images)
    foreach ($name in $workloads.Keys) {
        $service = $allocation[$name]
        $target = $service.environment[$workloads[$name]]
        if ($target -eq 'CPU') { continue }
        $probe = @('run', '--rm', '--network', 'none', '--pull', 'never', '--entrypoint', 'python')
        foreach ($device in $service.devices) { $probe += @('--device', $device) }
        foreach ($volume in $service.volumes) { $probe += @('--volume', $volume) }
        foreach ($key in $service.environment.Keys) { $probe += @('--env', "$key=$($service.environment[$key])") }
        $probe += @($Images.$name.image, '-c', "import openvino as ov; core = ov.Core(); print(core.get_property('$target', 'FULL_DEVICE_NAME'))")
        Write-Host "Checking $name on $target in Docker..."
        & docker @probe
        if ($LASTEXITCODE -ne 0) {
            throw "$name cannot use $target in Docker. Check the local image and device mappings ($($service.devices -join ', ')), or select CPU."
        }
    }
}

function Confirm-Docker {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw 'Install Docker Desktop with the WSL 2 backend and reopen your terminal.'
    }
    $composeVersion = Invoke-Docker compose version --short
    if ($composeVersion -notmatch '^v?(\d+\.\d+\.\d+)' -or [version]$Matches[1] -lt [version]'2.24.4') {
        throw 'Docker Compose 2.24.4 or newer is required.'
    }
    if ($Action -ne 'config' -and (Invoke-Docker info --format '{{.OSType}}') -ne 'linux') {
        throw 'Switch Docker Desktop to Linux containers.'
    }
}

$savedEnvironment = @{}
Push-Location -LiteralPath $root
try {
    if ($Build -and $UseLocalImages) { throw 'Choose either -Build or -UseLocalImages.' }
    if ($Action -eq 'precheck-models') { Confirm-Models; return }
    if ($Action -eq 'init-mdpnp') { Initialize-Mdpnp; return }
    Confirm-Docker
    if ($Action -in 'build-mdpnp', 'build-dds-bridge') {
        if ($Action -eq 'build-mdpnp') { Initialize-Mdpnp }
        $service = $Action.Substring('build-'.Length)
        Invoke-Docker build --target builder --build-arg HTTP_PROXY --build-arg HTTPS_PROXY --build-arg NO_PROXY "./services/$service"
        return
    }

    if ($Sdc) { $DeviceSource = 'sdc' }
    if (-not $DeviceSource -and $env:DEVICE_SOURCE) { $DeviceSource = $env:DEVICE_SOURCE }
    if (-not $DeviceSource) {
        $setting = Select-String -Path configs/device.env -Pattern '^\s*DEVICE_SOURCE\s*=\s*([^\s#]+)'
        $DeviceSource = if ($setting) { $setting.Matches[0].Groups[1].Value } else { 'openice' }
    }
    if ($DeviceSource -notin 'openice', 'sdc') { throw 'DEVICE_SOURCE must be openice or sdc.' }
    $DeviceSource = $DeviceSource.ToLowerInvariant()
    if (-not $Tag) { $Tag = 'latest' }
    $compose = @('compose', '--env-file', 'configs/device.env', '-f', 'docker-compose.yaml', '-f', 'docker-compose.windows.yaml')
    if ($Action -eq 'setup' -or $Action -eq 'run') {
        Confirm-Models
        if ($Build -and $DeviceSource -eq 'openice') { Initialize-Mdpnp }
    }

    $isSdc = $DeviceSource -eq 'sdc'
    $settings = @{
        TAG = $Tag
        DEVICE_SOURCE = $DeviceSource
        SDC_EXTRA_DEVICES = $SdcExtraDevices
        COMPOSE_PROFILES = $DeviceSource
        DEVICE_CONTROL_URL = if ($isSdc) { 'http://localhost:8092' } else { 'http://localhost:8082' }
        AGGREGATOR_AI_ECG_URL = if ($isSdc) { 'http://localhost:8092/predict_stream_next' } else { 'http://localhost:8000/predict_stream_next' }
        RPPG_AGGREGATOR_PORT = if ($isSdc) { '50061' } else { '50051' }
    }
    foreach ($key in $settings.Keys) {
        $savedEnvironment[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $settings[$key])
    }
    if ($Action -eq 'down') {
        Invoke-Docker @compose --profile openice --profile sdc down
        return
    }
    $workloads = @{ '3dpose-estimation' = 'POSE_3D_DEVICE'; rppg = 'RPPG_DEVICE'; 'ai-ecg' = 'ECG_DEVICE' }
    $allocation = New-DeviceOverride
    $override = @{ services = $allocation } | ConvertTo-Json -Depth 6 -Compress
    if ($Action -eq 'config') { Invoke-Stack config --format json; return }
    $config = Invoke-Stack config --format json | Out-String | ConvertFrom-Json
    $accelerated = $PoseDevice -ne 'CPU' -or $RppgDevice -ne 'CPU' -or $EcgDevice -ne 'CPU'
    if ($accelerated) {
        if ($Action -eq 'run' -and $Build) { Invoke-Stack build }
        elseif ($Action -eq 'run' -and !$UseLocalImages) { Invoke-Stack pull }
        Confirm-Accelerators $config.services
    }
    Write-Host "Windows $DeviceSource devices: 3D pose=$PoseDevice, rPPG=$RppgDevice, AI-ECG=$EcgDevice"
    if ($Action -eq 'setup') { Write-Host 'Windows preflight passed.'; return }

    if ($accelerated -or $UseLocalImages) { Invoke-Stack up --no-build --pull never -d }
    elseif ($Build) { Invoke-Stack up --build -d }
    else { Invoke-Stack up --no-build -d }
    Write-Host 'Dashboard: http://localhost:3000'
} finally {
    foreach ($key in $savedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($key, $savedEnvironment[$key])
    }
    Pop-Location
}