$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'mmpm.ps1'
$originalPort = $env:RPPG_AGGREGATOR_PORT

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
    foreach ($name in ($pair + @('rppg', 'ai-ecg', '3dpose-estimation'))) {
        $service = $services.$name
        if ($service.network_mode -ne 'service:patient-monitoring-aggregator' -or $service.devices -or $service.group_add) {
            throw "Invalid Windows network or device mappings for $name."
        }
    }
    if ($services.rppg.environment.RPPG_DEVICE -ne 'CPU' -or $services.'ai-ecg'.environment.ECG_DEVICE -ne 'CPU' -or
        $services.'3dpose-estimation'.environment.POSE_3D_DEVICE -ne 'CPU') {
        throw 'All Windows workloads must select CPU.'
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
    Write-Host "Windows CPU configuration passed: $source"
}