[CmdletBinding()]
param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateSet('setup', 'init-mdpnp', 'build-mdpnp', 'build-dds-bridge', 'precheck-models', 'config', 'run', 'down')]
    [string]$Action,
    [ValidateSet('openice', 'sdc')]
    [string]$DeviceSource,
    [string]$SdcExtraDevices = $env:SDC_EXTRA_DEVICES,
    [string]$Tag = $env:TAG,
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
    if ($Action -eq 'config') { Invoke-Docker @compose config --format json; return }
    Invoke-Docker @compose config --quiet
    if ($Action -eq 'setup') { Write-Host "Windows CPU preflight passed ($DeviceSource)."; return }

    Write-Host "Starting $DeviceSource with CPU inference on Windows."
    if ($Build) { Invoke-Docker @compose up --build -d }
    elseif ($UseLocalImages) { Invoke-Docker @compose up --no-build --pull never -d }
    else { Invoke-Docker @compose up --no-build -d }
    Write-Host 'Dashboard: http://localhost:3000'
} finally {
    foreach ($key in $savedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($key, $savedEnvironment[$key])
    }
    Pop-Location
}