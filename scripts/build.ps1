# Configures and builds the renderer in release mode. xmake downloads and builds every library
# dependency on the first run. Requirements (see docs/BUILD.md): Visual Studio 2022 with the
# "Desktop development with C++" workload, and xmake.
$ErrorActionPreference = 'Stop'

if (-not (Get-Command xmake -ErrorAction SilentlyContinue)) {
    throw 'xmake was not found on PATH. Install it with: winget install xmake'
}

Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    xmake f -p windows -a x64 -m release -y
    if ($LASTEXITCODE -ne 0) { throw 'xmake configuration failed' }
    xmake build -y pvw
    if ($LASTEXITCODE -ne 0) { throw 'build failed' }
}
finally {
    Pop-Location
}
