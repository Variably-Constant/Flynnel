# Runs the wiki's PowerShell programs and PS> sessions against the module
# built from this tree, from the root of a checkout or an extract:
#
#   pwsh -NoProfile -File tools/Invoke-WikiExamples.ps1
#
# It builds the module with cargo pwrs, checks the build left a manifest,
# then runs pwrs/tests/Wiki.Tests.ps1 with PWRS_MODULE naming that build.
# The exit code is the number of failed tests, or 1 when the build or the
# Pester import fails. -Pester names a Pester module to import; without
# it, Pester 5 or later is imported by name.
param(
    [string] $Pester
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$manifestDir = Join-Path $root 'pwrs'
$module = Join-Path $manifestDir (Join-Path 'target' (Join-Path 'pwrs' 'Flynnel'))
$manifest = Join-Path $module 'Flynnel.psd1'

& cargo pwrs build --release --manifest-dir $manifestDir
if ($LASTEXITCODE -ne 0) {
    Write-Error "cargo pwrs build exited with $LASTEXITCODE" -ErrorAction Continue
    exit 1
}
if (-not (Test-Path -LiteralPath $manifest)) {
    Write-Error "the build left no module manifest at $manifest" -ErrorAction Continue
    exit 1
}

if ($Pester) {
    Import-Module $Pester
} else {
    Import-Module Pester -MinimumVersion 5.0
}

$env:PWRS_MODULE = $module
$result = Invoke-Pester -Path (Join-Path $root (Join-Path 'pwrs' (Join-Path 'tests' 'Wiki.Tests.ps1'))) -PassThru -Output Detailed
exit $result.FailedCount
