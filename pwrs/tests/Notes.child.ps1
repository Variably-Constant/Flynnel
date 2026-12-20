# Run by Notes.Tests.ps1 in a PowerShell of its own, started with
# FLYNNEL_SERVE_POLICY set to a value that is no policy, so the crate raises
# a note on the first read of the serve policy in this process, which
# Get-FlynnelServePolicy makes. -QuietFirst runs it once without -Verbose
# before the run that is read. Writes each verbose record as a line.
param(
    [Parameter(Mandatory)] [string] $ModulePath,
    [switch] $QuietFirst
)

$ErrorActionPreference = 'Stop'
Import-Module $ModulePath

if ($QuietFirst) {
    $quiet = @(Get-FlynnelServePolicy 4>&1 |
        Where-Object { $_ -is [System.Management.Automation.VerboseRecord] })
    'QUIET {0}' -f $quiet.Count
}
$heard = @(Get-FlynnelServePolicy -Verbose 4>&1 |
    Where-Object { $_ -is [System.Management.Automation.VerboseRecord] })
foreach ($record in $heard) {
    'VERBOSE {0}' -f $record.Message
}
'DONE'
