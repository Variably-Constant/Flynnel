# Shared by every suite: how the module is found and imported, and the
# helpers the assertions lean on.
#
# The runner sets PWRS_MODULE to the built module folder. A suite that
# fell back to an installed copy would test whatever was installed
# rather than what was just built, so an absent variable is a failure
# here and not a reason to go looking.

function Import-FlynnelModule {
    if (Get-Module -Name Flynnel) { return }
    $root = $env:PWRS_MODULE
    if (-not $root) {
        throw 'PWRS_MODULE is not set. The suites import the module the runner built; ' +
              'importing an installed copy would test something else.'
    }
    $manifest = Join-Path $root 'Flynnel.psd1'
    if (-not (Test-Path $manifest)) {
        throw "no manifest at $manifest"
    }
    Import-Module $manifest -Force -ErrorAction Stop
}

# A calibration directory of this run's own, created empty and named by
# FLYNNEL_CALIBRATION_DIR for the rest of the process, so a suite that
# asserts a cold size bucket races reads no placement an earlier run
# stored. The module reads the variable through the C runtime, which off
# Windows does not see an $env: assignment, so there setenv sets it too.
function Use-FlynnelFreshCalibrationDirectory {
    $dir = Join-Path ([System.IO.Path]::GetTempPath()) ('flynnel-suite-calibration-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $dir -ErrorAction Stop | Out-Null
    $env:FLYNNEL_CALIBRATION_DIR = $dir
    if (-not ($PSVersionTable.PSEdition -eq 'Desktop' -or $IsWindows)) {
        if (-not ('FlynnelSuiteNativeEnvironment' -as [type])) {
            Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class FlynnelSuiteNativeEnvironment {
    [DllImport("libc", EntryPoint = "setenv")]
    public static extern int SetEnv(string name, string value, int overwrite);
}
'@
        }
        if ([FlynnelSuiteNativeEnvironment]::SetEnv('FLYNNEL_CALIBRATION_DIR', $dir, 1) -ne 0) {
            throw "setenv could not set FLYNNEL_CALIBRATION_DIR to $dir"
        }
    }
    $dir
}

# Which host is running, so a result recorded from a suite says where it
# came from. PowerShell 7 and Windows PowerShell differ by a factor of
# three at this boundary, and a figure without its edition cannot be
# compared with one from the other.
function Get-FlynnelTestHost {
    [PSCustomObject]@{
        Edition       = $PSVersionTable.PSEdition
        Version       = $PSVersionTable.PSVersion.ToString()
        Platform      = if ($IsWindows -or $PSVersionTable.PSEdition -eq 'Desktop') { 'Windows' }
                        elseif ($IsLinux) { 'Linux' }
                        else { 'Other' }
        ProcessorCount = [Environment]::ProcessorCount
    }
}

# True when this host has more than one NUMA node, so a suite can say it
# SKIPPED a multi-node assertion rather than passing one it never made.
function Test-FlynnelMultiNode {
    (Get-FlynnelTopology).NodeCount -gt 1
}

# Capturing a warning takes -WarningVariable on its own.
#
# Adding -WarningAction SilentlyContinue captures nothing. The binding
# builds a warning's text only when the engine says the warning stream
# is on, so suppressing the stream suppresses the write itself and the
# variable stays empty. A script calling these cmdlets for real is
# unaffected; it is only a test trying to be quiet that loses the
# thing it came to read.

# Whether two values are equal: an array element by element at any depth,
# so an array of byte arrays compares its contents, and a null only to a
# null.
function Test-FlynnelSameValue {
    param($Left, $Right)
    if ($null -eq $Left -or $null -eq $Right) {
        return ($null -eq $Left) -and ($null -eq $Right)
    }
    if ($Left -is [Array] -or $Right -is [Array]) {
        $la = @($Left)
        $ra = @($Right)
        if ($la.Count -ne $ra.Count) {
            return $false
        }
        for ($i = 0; $i -lt $la.Count; $i++) {
            if (-not (Test-FlynnelSameValue -Left $la[$i] -Right $ra[$i])) {
                return $false
            }
        }
        return $true
    }
    $Left -eq $Right
}

# The properties on which two objects of one class disagree, one
# "Name: left <> right" line each, so an assertion that two ways of
# building a value agree names the field that did not. Values compare as
# Test-FlynnelSameValue compares them.
function Get-FlynnelPropertyDifference {
    param(
        [Parameter(Mandatory)]$Left,
        [Parameter(Mandatory)]$Right
    )
    if ($Left.GetType() -ne $Right.GetType()) {
        return "type: $($Left.GetType().FullName) <> $($Right.GetType().FullName)"
    }
    foreach ($property in $Left.PSObject.Properties) {
        $l = $property.Value
        $r = $Right.($property.Name)
        if (-not (Test-FlynnelSameValue -Left $l -Right $r)) {
            "$($property.Name): $(@($l) -join ',') <> $(@($r) -join ',')"
        }
    }
}

# Every property of a class the module exports, for the checks that a
# figure which can be unmeasured is nullable rather than a zero-valued
# primitive.
function Get-FlynnelTypeProperty {
    param([Parameter(Mandatory)][string]$TypeName)
    # The generated shell carries a build-identity suffix, so its
    # assembly is Flynnel.Shell.<hash> rather than Flynnel.Shell. An
    # exact match passed only while the build happened not to add one,
    # and then failed every type check in every suite at once with a
    # message naming nothing.
    $shell = [AppDomain]::CurrentDomain.GetAssemblies() |
        Where-Object { $_.GetName().Name -eq 'Flynnel.Shell' -or
                       $_.GetName().Name -like 'Flynnel.Shell.*' } |
        Select-Object -First 1
    if (-not $shell) {
        # Name what is loaded. A bare "not loaded" sends a reader
        # looking for a module that failed to import, when what
        # actually happened is that the assembly is there under a name
        # this did not expect.
        $loaded = @([AppDomain]::CurrentDomain.GetAssemblies() |
            ForEach-Object { $_.GetName().Name } |
            Where-Object { $_ -like '*Flynnel*' })
        $seen = if ($loaded) { $loaded -join ', ' } else { 'none' }
        throw "no Flynnel.Shell assembly is loaded; Flynnel assemblies present: $seen"
    }
    $type = $shell.GetExportedTypes() | Where-Object FullName -eq $TypeName
    if (-not $type) { throw "no exported type named $TypeName in $($shell.GetName().Name)" }
    $type.GetProperties()
}
