# Every PowerShell program Flynnel's wiki shows, run as a reader runs it.
#
# A powershell block that names a file (```powershell {filename="plan.ps1"})
# is a program. A page's PowerShell programs run in page order from one
# fresh folder, with the temporary directory pointed at it as well, a
# calibration table of their own in a folder under it and none of the
# suite's FLYNNEL_ variables, each
# as a process of the host running this suite, which imports the module
# this build produced by its name. Each runs to its end before the next
# starts unless it is marked alongside="true", and none runs longer than
# 60 seconds. A program marked for one operating system (os="linux") runs
# there only. A program passes when it exits successfully and prints what
# the Output block after it shows.
#
# A powershell block with no file name whose first line starts with "PS> "
# is a session. A page's sessions run in page order from one fresh folder
# that holds the page's PowerShell programs, each as one script of its
# prompt lines run by the host running this suite, with Install-Module
# Flynnel read as Import-Module Flynnel. A session passes when it exits
# successfully and prints the lines the block shows after its prompts.

BeforeDiscovery {
    . (Join-Path $PSScriptRoot 'Wiki.ps1')
    $pages = @(Get-FWWikiPages)
    $wikiPages = @(foreach ($found in $pages) {
            $programs = @($found.Programs | Where-Object Surface -CEQ 'PowerShell')
            if ($programs.Count -gt 0) { @{ Page = $found.Page; Programs = $programs } }
        })
    $sessionPages = @(foreach ($found in $pages) {
            $sessions = @($found.Sessions)
            if ($sessions.Count -gt 0) {
                @{
                    Page     = $found.Page
                    Sessions = $sessions
                    Programs = @($found.Programs | Where-Object Surface -CEQ 'PowerShell')
                }
            }
        })
}

BeforeAll {
    . (Join-Path $PSScriptRoot 'Wiki.ps1')
    $module = $env:PWRS_MODULE
    if (-not $module) { throw 'PWRS_MODULE is not set' }
    if ((Split-Path -Leaf $module) -cne 'Flynnel') { throw "PWRS_MODULE $module is not a folder named Flynnel, which Import-Module Flynnel finds" }
    $script:moduleRoot = Split-Path -Parent $module
    $script:exe = [System.Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
    $script:os = if ($IsLinux) { 'linux' } elseif ($IsMacOS) { 'macos' } elseif ($PSVersionTable.Platform -eq 'Unix') { 'freebsd' } else { 'windows' }
}

Describe 'The wiki''s PowerShell programs' {
    It 'finds PowerShell programs in the wiki' {
        @(Get-FWWikiPages | ForEach-Object { $_.Programs } | Where-Object Surface -CEQ 'PowerShell').Count | Should -BeGreaterThan 0
    }

    It 'runs every PowerShell program on <Page> and each prints what it shows' -ForEach $wikiPages {
        $folder = New-FWWikiFolder
        $failures = [System.Collections.Generic.List[string]]::new()
        try {
            $alongside = [System.Collections.Generic.List[object]]::new()
            foreach ($program in $Programs) {
                if ($null -ne $program.Os -and $program.Os -cne $script:os) {
                    Write-Host "for another operating system: $($program.Page):$($program.Line) ($($program.Os))"
                    continue
                }
                $started = Start-FWWikiProgram -Program $program -Folder $folder -Exe $script:exe -ModuleRoot $script:moduleRoot
                if ($program.Alongside) {
                    $alongside.Add($started)
                    continue
                }
                $failure = Test-FWWikiProgram -Started $started -DeadlineSeconds 60
                if ($null -ne $failure) { $failures.Add($failure) }
            }
            foreach ($started in $alongside) {
                $failure = Test-FWWikiProgram -Started $started -DeadlineSeconds 60
                if ($null -ne $failure) { $failures.Add($failure) }
            }
        } finally {
            Remove-FWWikiFolder $folder
        }
        $failures -join "`n`n" | Should -BeNullOrEmpty
    }
}

Describe 'The wiki''s PowerShell sessions' {
    It 'finds PowerShell sessions in the wiki' {
        @(Get-FWWikiPages | ForEach-Object { $_.Sessions }).Count | Should -BeGreaterThan 0
    }

    It 'runs every PowerShell session on <Page> and each prints what it shows' -ForEach $sessionPages {
        $folder = New-FWWikiFolder
        $failures = [System.Collections.Generic.List[string]]::new()
        try {
            foreach ($program in $Programs) {
                $file = Join-Path $folder $program.Filename
                $dir = Split-Path -Parent $file
                if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
                [System.IO.File]::WriteAllText($file, $program.Source, [System.Text.UTF8Encoding]::new($false))
            }
            foreach ($session in $Sessions) {
                $program = ConvertTo-FWWikiSessionProgram -Session $session
                $started = Start-FWWikiProgram -Program $program -Folder $folder -Exe $script:exe -ModuleRoot $script:moduleRoot
                $failure = Test-FWWikiProgram -Started $started -DeadlineSeconds 60
                if ($null -ne $failure) { $failures.Add($failure) }
            }
        } finally {
            Remove-FWWikiFolder $folder
        }
        $failures -join "`n`n" | Should -BeNullOrEmpty
    }
}
