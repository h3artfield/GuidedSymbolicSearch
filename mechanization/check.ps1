$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

Set-Location -Path $PSScriptRoot
$elanBin = Join-Path $HOME ".elan\\bin"
if (Test-Path $elanBin) {
    $env:Path = "$elanBin;$env:Path"
}
lake update
lake build
