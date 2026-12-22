# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Launch the ovarian ultrasound web dashboard (Flask control plane + React UI).
#
# The model/use-case is chosen on the CLI (-UseCase); the browser shows device
# selection plus live hardware-utilization and pipeline KPIs, and Start runs that
# model. The segmentation video itself opens in a separate OpenCV pop-up
# window (not streamed to the browser). Inference reuses the same src/ pipeline
# as run.ps1, so there is a single code path for the CLI and the UI.
#
# Usage (from this folder, PowerShell):
#   .\run_webapp.ps1                     # default model (DS2Net)
#   .\run_webapp.ps1 -UseCase sam        # run the SAM model instead
#   .\run_webapp.ps1 -Venv C:\path\to\venv
#   .\run_webapp.ps1 -Port 8080 -NoBrowser
#
[CmdletBinding()]
param(
    [string]$Venv = "venv",
    [int]$Port = 8080,
    [string]$UseCase = "ds2net",
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# The model/use-case is chosen here on the CLI; the UI only displays it and the
# Start button runs it. Accept a friendly alias (ds2net / sam) or a full key.
switch -Regex ($UseCase) {
    '^(ds2net|ovarian_ds2net)$'         { $UseCase = "ovarian_ds2net" }
    '^(sam|ultrasam|ovarian_ultrasam)$' { $UseCase = "ovarian_ultrasam" }
}
$env:WEBAPP_USECASE = $UseCase

$py = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Error "virtual environment not found ($py). Run .\setup.ps1 first (or pass -Venv)."
}

# Build the React dashboard on first launch so the app is self-contained: the
# user runs this one command and the browser UI is served. The built bundle
# (webapp\ui\dist) is git-ignored, so later launches just reuse it.
$uiDir   = Join-Path $PSScriptRoot "webapp\ui"
$uiIndex = Join-Path $uiDir "dist\index.html"
if (-not (Test-Path $uiIndex)) {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        Write-Error ("The web UI is not built yet and Node.js/npm was not found on PATH. " +
            "Install Node.js 18+ (https://nodejs.org), then re-run .\run_webapp.ps1.")
    }
    Write-Host "[run_webapp] building the web UI (first run only; needs Node.js)..."
    Push-Location $uiDir
    try {
        if (-not (Test-Path (Join-Path $uiDir "node_modules"))) {
            Write-Host "[run_webapp] npm install"
            & npm install
            if ($LASTEXITCODE -ne 0) { throw "npm install failed (exit $LASTEXITCODE)" }
        }
        Write-Host "[run_webapp] npm run build"
        & npm run build
        if ($LASTEXITCODE -ne 0) { throw "npm run build failed (exit $LASTEXITCODE)" }
    }
    finally {
        Pop-Location
    }
}

$env:WEBAPP_PORT = "$Port"
$url = "http://127.0.0.1:$Port"

# The server opens the browser itself once it is actually listening. Opening it
# here (before OpenVINO and the models finish loading) leaves the user on a
# "can't reach this page" tab that never retries.
$env:WEBAPP_OPEN_BROWSER = if ($NoBrowser) { "0" } else { "1" }

Write-Host "[run_webapp] model=$UseCase  ->  $url"
Write-Host "[run_webapp] $py -m webapp.server"
Write-Host "[run_webapp] starting server (loading OpenVINO; can take up to a minute on first launch)..."
& $py -m webapp.server
