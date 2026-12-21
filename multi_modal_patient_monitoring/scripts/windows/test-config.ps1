$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'mmpm.ps1'
$originalPort = $env:RPPG_AGGREGATOR_PORT
$workloads = @{ '3dpose-estimation' = 'POSE_3D_DEVICE'; rppg = 'RPPG_DEVICE'; 'ai-ecg' = 'ECG_DEVICE' }

foreach ($source in 'openice', 'sdc', 'openice') {
    $config = & $launcher config -DeviceSource $source -SdcExtraDevices 'room,room' -Tag test | Out-String | ConvertFrom-Json
    $services = $config.services
    $aggregator = $services.'patient-monitoring-aggregator'
    if ('default' -notin $aggregator.networks.PSObject.Properties.Name -or
        'default' -notin $services.ui.networks.PSObject.Properties.Name -or $services.'metrics-collector') {
        throw 'Expected private Compose networking without the Linux host collector.'
    }
    if ($services.ui.ports.Count -ne 1 -or $services.ui.ports[0].host_ip -ne '127.0.0.1' -or
        $services.ui.ports[0].published -ne '3000' -or $services.ui.image -notlike '*:test') {
        throw 'Expected a tagged UI published only on localhost:3000.'
    }
    $isSdc = $source -eq 'sdc'
    $pair = if ($isSdc) { 'sdc-gateway', 'sdc-bridge' } else { 'mdpnp', 'dds-bridge' }
    foreach ($name in $pair) {
        $service = $services.$name
        if ($service.network_mode -ne 'service:patient-monitoring-aggregator' -or $service.devices -or $service.group_add) {
            throw "Invalid Windows network or device mappings for $name."
        }
    }
    foreach ($name in $workloads.Keys) {
        $service = $services.$name
        $key = $workloads[$name]
        if ($service.network_mode -ne 'service:patient-monitoring-aggregator' -or $service.group_add -or
            $service.environment.$key -ne 'GPU' -or $services.ui.environment.$key -ne 'GPU' -or
            '/dev/dxg' -notin $service.devices.target -or '/dev/dri' -notin $service.devices.target -or
            '/usr/lib/wsl' -notin $service.volumes.target) {
            throw "Expected GPU by default for $name in $source."
        }
    }
    $port = if ($isSdc) { '50061' } else { '50051' }
    $controlPort = if ($isSdc) { '8092' } else { '8082' }
    $ecgPort = if ($isSdc) { '8092' } else { '8000' }
    if ($services.PSObject.Properties.Name.Count -ne 8 -or $aggregator.environment.DEVICE_SOURCE -ne $source -or
        $aggregator.environment.DDS_BRIDGE_CONTROL_URL -ne "http://localhost:$controlPort" -or
        $aggregator.environment.AI_ECG_URL -ne "http://localhost:$ecgPort/predict_stream_next" -or
        $services.rppg.environment.AGGREGATOR_PORT -ne $port -or $env:RPPG_AGGREGATOR_PORT -ne $originalPort -or
        ($isSdc -and $services.'sdc-gateway'.environment.SDC_EXTRA_DEVICES -ne 'room,room')) {
        throw "Incorrect $source profile or leaked environment settings."
    }
    Write-Host "Windows default GPU configuration passed: $source"
}

foreach ($source in 'openice', 'sdc') {
    $config = & $launcher config -DeviceSource $source -PoseDevice gpu -RppgDevice NPU -EcgDevice CPU | Out-String | ConvertFrom-Json
    $services = $config.services
    $pose = $services.'3dpose-estimation'
    $rppg = $services.rppg
    $labels = $services.ui.environment
    if ($pose.environment.POSE_3D_DEVICE -ne 'GPU' -or '/dev/dxg' -notin $pose.devices.target -or
        '/dev/dri' -notin $pose.devices.target -or '/usr/lib/wsl' -notin $pose.volumes.target -or
        $services.'ai-ecg'.devices -or $services.'ai-ecg'.environment.ECG_DEVICE -ne 'CPU') {
        throw "Incorrect GPU/CPU isolation for $source."
    }
    if ($rppg.environment.RPPG_DEVICE -ne 'NPU' -or $rppg.devices.Count -ne 1 -or
        $rppg.devices[0].target -ne '/dev/accel/accel0' -or $rppg.environment.RPPG_FALLBACK_DEVICE -ne '' -or
        $rppg.environment.ZE_ENABLE_ALT_DRIVERS -ne 'libze_intel_npu.so') {
        throw "Incorrect NPU configuration for $source."
    }
    if ($labels.POSE_3D_DEVICE -cne 'GPU' -or $labels.RPPG_DEVICE -cne 'NPU' -or
        $labels.ECG_DEVICE -cne 'CPU' -or $labels.MDPNP_DEVICE -cne 'CPU') {
        throw "UI device labels do not match $source assignments."
    }
    Write-Host "Windows mixed device configuration passed: $source"
}

$reset = & $launcher config -DeviceSource openice -PoseDevice CPU -RppgDevice CPU -EcgDevice CPU | Out-String | ConvertFrom-Json
foreach ($name in $workloads.Keys) {
    $service = $reset.services.$name
    $key = $workloads[$name]
    if ($service.devices -or '/usr/lib/wsl' -in $service.volumes.target -or
        $service.environment.$key -ne 'CPU' -or $reset.services.ui.environment.$key -ne 'CPU') {
        throw "Accelerated assignments leaked into the CPU override for $name."
    }
}