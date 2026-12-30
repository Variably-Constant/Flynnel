# The flynnel crate's notes get to a session on the verbose stream of the
# module's commands, and never on standard error.
#
# Each case runs in a PowerShell of its own with FLYNNEL_SERVE_POLICY set to
# a value that is no policy. The crate raises a note on the first read of
# the serve policy in a process, which Get-FlynnelServePolicy makes, so the
# note comes from the crate's own code at a known point rather than from
# anything this suite injects.

BeforeAll {
    . (Join-Path $PSScriptRoot 'Common.ps1')

    function Invoke-NotesChild {
        param([switch] $QuietFirst)
        $shell = [System.Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
        $manifest = Join-Path $env:PWRS_MODULE 'Flynnel.psd1'
        $child = Join-Path $PSScriptRoot 'Notes.child.ps1'
        $out = Join-Path ([System.IO.Path]::GetTempPath()) ('flynnel-notes-{0}-{1}.txt' -f $PID, [guid]::NewGuid().ToString('N'))
        $err = $out + '.err'
        $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $child, '-ModulePath', $manifest)
        if ($QuietFirst) { $arguments += '-QuietFirst' }
        $before = $env:FLYNNEL_SERVE_POLICY
        $env:FLYNNEL_SERVE_POLICY = 'not-a-policy'
        try {
            $p = Start-Process -FilePath $shell -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError $err -ArgumentList $arguments
        } finally {
            $env:FLYNNEL_SERVE_POLICY = $before
        }
        # Windows PowerShell reports a started process's exit code only
        # when its handle was taken while it ran.
        $null = $p.Handle
        $finished = $p.WaitForExit(120000)
        $result = [PSCustomObject]@{
            Finished = $finished
            ExitCode = $p.ExitCode
            Lines    = @(Get-Content $out -ErrorAction SilentlyContinue)
            Errors   = @(Get-Content $err -ErrorAction SilentlyContinue)
        }
        Remove-Item $out, $err -ErrorAction SilentlyContinue
        $result
    }
}

Describe 'the crate''s notes' {
    It 'go to the verbose stream of the command that raised them, and not standard error' {
        $r = Invoke-NotesChild
        $r.Finished | Should -BeTrue -Because "the child wrote: $($r.Lines) $($r.Errors)"
        $r.ExitCode | Should -Be 0 -Because ($r.Errors -join ' ')
        $r.Lines | Should -Contain 'DONE'
        $noted = @($r.Lines | Where-Object { $_ -match '^VERBOSE Flynnel noted: .*FLYNNEL_SERVE_POLICY' })
        $noted.Count | Should -Be 1 -Because ($r.Lines -join ' | ')
        @($r.Errors | Where-Object { $_ -match 'FLYNNEL_SERVE_POLICY' }).Count | Should -Be 0 -Because ($r.Errors -join ' | ')
    }

    It 'are taken by a command run without -Verbose and written by none after it' {
        $r = Invoke-NotesChild -QuietFirst
        $r.Finished | Should -BeTrue -Because "the child wrote: $($r.Lines) $($r.Errors)"
        $r.ExitCode | Should -Be 0 -Because ($r.Errors -join ' ')
        $r.Lines | Should -Contain 'DONE'
        $r.Lines | Should -Contain 'QUIET 0'
        @($r.Lines | Where-Object { $_ -match '^VERBOSE Flynnel noted: .*FLYNNEL_SERVE_POLICY' }).Count | Should -Be 0 -Because ($r.Lines -join ' | ')
        @($r.Errors | Where-Object { $_ -match 'FLYNNEL_SERVE_POLICY' }).Count | Should -Be 0 -Because ($r.Errors -join ' | ')
    }
}
