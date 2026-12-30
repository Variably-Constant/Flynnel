# The pool family: that the arena reports a consistent shape, that
# every dial reads back what it took, and that a counter which has
# measured nothing reports it.

BeforeAll {
    . (Join-Path $PSScriptRoot 'Common.ps1')
    Import-FlynnelModule
    $script:pool = Start-FlynnelPool
}

Describe 'Start-FlynnelPool and Get-FlynnelPool' {
    It 'reports at least one primary worker' {
        $script:pool.PrimaryWorkers | Should -BeGreaterThan 0
    }

    It 'never has more primaries than workers' {
        $script:pool.PrimaryWorkers | Should -BeLessOrEqual $script:pool.TotalWorkers
    }

    It 'accounts for every worker as a primary or an extension' {
        ($script:pool.PrimaryWorkers + $script:pool.SmtExtensionWorkers) |
            Should -Be $script:pool.TotalWorkers
    }

    It 'agrees with the topology about the node count' {
        $script:pool.NodeCount | Should -BeGreaterThan 0
        $script:pool.IsSingleNode | Should -Be ($script:pool.NodeCount -eq 1)
    }

    It 'is safe to call twice and writes the same row' {
        (Start-FlynnelPool).TotalWorkers | Should -Be $script:pool.TotalWorkers
        (Get-FlynnelPool).TotalWorkers | Should -Be $script:pool.TotalWorkers
    }

    It 'writes nothing under WhatIf' {
        @(Start-FlynnelPool -WhatIf).Count | Should -Be 0
    }

    It 'says whether the burst ratio has anything behind it' {
        # The ratio starts at 0.5 with nothing pushed, which is not a
        # measurement of a half-burst workload. HasPushed is what
        # tells the two apart, and without it the starting value would
        # be quoted as a reading.
        $script:pool.BurstRatio | Should -BeGreaterOrEqual 0.0
        $script:pool.BurstRatio | Should -BeLessOrEqual 1.0
        $script:pool.HasPushed | Should -BeOfType [bool]
    }

    It 'says whether a foreground dispatch is running on the pool' {
        # The pool's own start-up calibration dispatches from a thread of
        # its own, so the column may read true at a pool's start.
        $script:pool.ForegroundWaiting | Should -BeOfType [bool]
        (Get-FlynnelPool).ForegroundWaiting | Should -BeOfType [bool]
    }

    It 'runs under its Fly alias' {
        (Get-FlyPool).TotalWorkers | Should -Be $script:pool.TotalWorkers
    }
}

Describe 'the types this family exports' {
    It 'shapes each type the way its cmdlet documents' {
        foreach ($type in 'Flynnel.WorkerStat', 'Flynnel.SpinState', 'Flynnel.SplitState') {
            @(Get-FlynnelTypeProperty -TypeName $type).Count |
                Should -BeGreaterThan 0 -Because "$type must have something"
        }
    }
}

Describe 'Get-FlynnelWorker' {
    It 'writes one row per worker, in one call' {
        @(Get-FlynnelWorker).Count | Should -Be $script:pool.TotalWorkers
    }

    It 'leaves the external slots out unless asked, and marks them when asked' {
        # The pool's statistics table runs past its workers into the
        # slots a foreign thread pushes through. Those rows are real
        # and they are not workers, and unmarked they read as a set of
        # permanently idle workers that do not exist.
        $workers = @(Get-FlynnelWorker)
        $all = @(Get-FlynnelWorker -IncludeExternalSlot)
        $all.Count | Should -BeGreaterOrEqual $workers.Count
        ($workers | Where-Object { -not $_.IsWorker }).Count | Should -Be 0
        if ($all.Count -gt $workers.Count) {
            ($all | Where-Object { -not $_.IsWorker }).Count |
                Should -Be ($all.Count - $workers.Count)
        }
    }

    It 'numbers them from zero without a gap' {
        $indices = @(Get-FlynnelWorker | ForEach-Object Index | Sort-Object)
        $indices | Should -Be @(0..($script:pool.TotalWorkers - 1))
    }

    It 'pages its rows with -First, -Skip and -IncludeTotalCount' {
        $all = @(Get-FlynnelWorker)
        @(Get-FlynnelWorker -First 1).Index | Should -Be $all[0].Index
        @(Get-FlynnelWorker -Skip $all.Count).Count | Should -Be 0
        $counted = @(Get-FlynnelWorker -IncludeTotalCount -First 0)
        $counted.Count | Should -Be 1
        $counted[0] | Should -Be $all.Count
        $counted[0].Accuracy | Should -Be 1
    }

    It 'never reports a negative or missing counter' {
        foreach ($w in Get-FlynnelWorker) {
            $w.LocalPops | Should -BeGreaterOrEqual 0
            $w.PeerStealHits | Should -BeGreaterOrEqual 0
            $w.PeerStealMisses | Should -BeGreaterOrEqual 0
            $w.TimesStolenFrom | Should -BeGreaterOrEqual 0
            $w.PushRefusals | Should -BeGreaterOrEqual 0
            $w.BurstRatio | Should -BeGreaterOrEqual 0.0
            $w.BurstRatio | Should -BeLessOrEqual 1.0
        }
    }
}

Describe 'the spin dials' {
    AfterAll {
        # Leave the session as it was found: these are process-wide
        # and a suite that changed one would change every later suite
        # in the same run.
        Set-FlynnelSpinAdaptive -On | Out-Null
    }

    It 'reads back the window it was set to' {
        $set = Set-FlynnelSpinWindow -Rounds 64
        $set.WindowRounds | Should -Be 64
        (Get-FlynnelSpinWindow).WindowRounds | Should -Be 64
    }

    It 'keeps the window and writes nothing under WhatIf' {
        # The adaptive controller moves the window, so it is turned off.
        Set-FlynnelSpinAdaptive -Off | Out-Null
        $null = Set-FlynnelSpinWindow -Rounds 64
        @(Set-FlynnelSpinWindow -Rounds 32 -WhatIf).Count | Should -Be 0
        (Get-FlynnelSpinWindow).WindowRounds | Should -Be 64
    }

    It 'keeps the controller as it was and writes nothing under WhatIf' {
        Set-FlynnelSpinAdaptive -Off | Out-Null
        @(Set-FlynnelSpinAdaptive -On -WhatIf).Count | Should -Be 0
        (Get-FlynnelSpinWindow).Adaptive | Should -BeFalse
    }

    It 'holds a pinned window while the controller is off' {
        Set-FlynnelSpinAdaptive -Off | Out-Null
        $null = Set-FlynnelSpinWindow -Rounds 8
        (Get-FlynnelSpinWindow).WindowRounds | Should -Be 8
    }

    It 'only ever adds to the idle-yield counter until it is reset' {
        $before = (Get-FlynnelSpinWindow).TotalIdleYields
        Start-Sleep -Milliseconds 50
        $after = (Get-FlynnelSpinWindow).TotalIdleYields
        $after | Should -BeGreaterOrEqual $before
    }

    It 'zeroes the counter on reset' {
        (Reset-FlynnelSpinStats).TotalIdleYields | Should -Be 0
    }

    It 'resets nothing and writes nothing under WhatIf' {
        @(Reset-FlynnelSpinStats -WhatIf).Count | Should -Be 0
    }

    It 'reads back the controller state it was just set to' {
        # A setter that writes a row without the field it changed gives
        # a caller nothing to check the write against, which is the
        # whole point of writing the row back.
        (Set-FlynnelSpinAdaptive -Off).Adaptive | Should -BeFalse
        (Get-FlynnelSpinWindow).Adaptive | Should -BeFalse
        (Set-FlynnelSpinAdaptive -On).Adaptive | Should -BeTrue
        (Get-FlynnelSpinWindow).Adaptive | Should -BeTrue
    }

    It 'counts the controller recomputing the spin window from process start, through a reset' {
        # Reset-FlynnelSpinStats zeroes the yield counter. The recompute
        # count is not that counter and must survive it, or a caller
        # cannot tell "the controller never recomputed the window" from
        # "someone reset the other dial".
        $before = (Get-FlynnelSpinWindow).AdaptDecisions
        $null = Reset-FlynnelSpinStats
        (Get-FlynnelSpinWindow).AdaptDecisions | Should -BeGreaterOrEqual $before
    }

    It 'reports the join parks and the timed yields, and nothing while their levers are off' {
        # A join waiter parks only under one of the two join-park levers,
        # and yields are timed only under the gated one. A column that
        # read non-zero with its lever off would be counting something
        # other than what it names.
        $s = Get-FlynnelSpinWindow
        @($s.YieldHistogram).Count | Should -Be 16
        $always = (Get-FlynnelLever -Name join_park).Value -eq 'true'
        $gated = (Get-FlynnelLever -Name join_park_oversubscribed).Value -eq 'true'
        if (-not $always -and -not $gated) {
            $s.JoinParks | Should -Be 0
        }
        if (-not $gated) {
            $s.LongYields | Should -Be 0
            (@($s.YieldHistogram) | Measure-Object -Sum).Sum | Should -Be 0
        }
    }

    It 'reports how waiting workers end their waits, the park and rescue counts from the last reset' {
        # ParkEvents and RescueEvents count from the last reset, as
        # TotalIdleYields does, and each recompute of the spin window restarts them, so
        # the controller is off here. SelfRescues, SleeplessBackoffs and
        # MonitorRounds count from process start and only grow, and a
        # monitor-wait round is counted only under the spin_monitor lever.
        $null = Set-FlynnelSpinAdaptive -Off
        $reset = Reset-FlynnelSpinStats
        $reset.ParkEvents | Should -Be 0
        $reset.RescueEvents | Should -Be 0
        $before = Get-FlynnelSpinWindow
        $null = Invoke-FlynnelMap -InputObject (1..4096) -Operation Square
        $after = Get-FlynnelSpinWindow
        foreach ($column in 'ParkEvents', 'RescueEvents', 'SelfRescues', 'SleeplessBackoffs', 'MonitorRounds') {
            $after.$column | Should -BeGreaterOrEqual $before.$column
        }
        if ((Get-FlynnelLever -Name spin_monitor).Value -ne 'true') {
            $after.MonitorRounds | Should -Be 0
        }
    }
}

Describe 'the split dials' {
    It 'reads back the multiplier it was set to, within the clamp' {
        $set = Set-FlynnelSplitMultiplier -Value 4
        $set.Multiplier | Should -Be 4
        (Get-FlynnelSplitMultiplier).Multiplier | Should -Be 4
    }

    It 'keeps the multiplier and writes nothing under WhatIf' {
        $null = Set-FlynnelSplitMultiplier -Value 4
        @(Set-FlynnelSplitMultiplier -Value 2 -WhatIf).Count | Should -Be 0
        (Get-FlynnelSplitMultiplier).Multiplier | Should -Be 4
    }

    It 'clamps out of range and reports it rather than accepting it' {
        $warnings = @()
        $set = Set-FlynnelSplitMultiplier -Value 99 -WarningVariable warnings
        $set.Multiplier | Should -BeLessOrEqual 8
        $warnings.Count | Should -BeGreaterThan 0
    }

    It 'reports an unmeasured window as nothing, not as zero' {
        # A window with too few leaves cannot support a spread. Zero
        # would read as a perfectly uniform workload, which is the
        # opposite of what an empty window means.
        $s = Reset-FlynnelSplitStats
        $s.LeafCount | Should -Be 0
        $s.MeanLeafNs | Should -BeNullOrEmpty
        $s.PerItemNs | Should -BeNullOrEmpty
        $s.PerItemCv2PerMille | Should -BeNullOrEmpty
        $s.LeafCv2PerMille | Should -BeNullOrEmpty
    }

    It 'resets nothing and writes nothing under WhatIf' {
        @(Reset-FlynnelSplitStats -WhatIf).Count | Should -Be 0
    }

    It 'starts the observer once and is safe to call again' {
        $null = Start-FlynnelSplitObserver
        { Start-FlynnelSplitObserver } | Should -Not -Throw
    }

    It 'starts nothing, warns of nothing and writes nothing under WhatIf' {
        $warnings = @()
        @(Start-FlynnelSplitObserver -WhatIf -WarningVariable warnings).Count | Should -Be 0
        $warnings.Count | Should -Be 0
    }

    It 'says when there is no IO pool for the observer to run on' {
        # The observer runs on the IO pool and resubmits itself each
        # window, so without one the crate's start is a silent no-op. A
        # multiplier that nothing is retuning reads exactly like one
        # that is, so the absence has to be said out loud.
        $warnings = @()
        $null = Start-FlynnelSplitObserver -WarningVariable warnings
        $pool = Get-FlynnelIoPool -WarningVariable ignored
        if ($null -eq $pool) {
            $warnings.Count | Should -BeGreaterThan 0
        } else {
            $warnings.Count | Should -Be 0
        }
    }
}

Describe 'the IO pool' {
    It 'reports the worker count it was made with' {
        $io = New-FlynnelIoPool -WorkerCount 2
        $io.WorkerCount | Should -Be 2
        $io.Workers() | Should -Be 2
    }

    It 'refuses a pool with no workers' {
        { New-FlynnelIoPool -WorkerCount 0 -ErrorAction Stop } |
            Should -Throw -ExpectedMessage '*at least one*'
    }

    It 'makes no pool and writes nothing under WhatIf' {
        @(New-FlynnelIoPool -WorkerCount 2 -WhatIf).Count | Should -Be 0
    }

    It 'refuses a pool with no workers while binding, before ShouldProcess' {
        $err = $null
        try { New-FlynnelIoPool -WorkerCount 0 -WhatIf -ErrorAction Stop } catch { $err = $_ }
        $err | Should -Not -BeNullOrEmpty
        $err.FullyQualifiedErrorId | Should -BeLike 'ParameterArgumentValidationError*'
        $err.Exception.Message | Should -BeLike '*at least one*'
    }

    It 'makes through its constructor the pool New-FlynnelIoPool makes' {
        # New-FlynnelIoPool builds its pool through this constructor, so
        # the two routes are one piece of code; this checks the route a
        # script calls directly.
        $made = [Flynnel.IoPool]::new(2)
        $cmdlet = New-FlynnelIoPool -WorkerCount 2
        try {
            $made | Should -BeOfType [Flynnel.IoPool]
            $made.WorkerCount | Should -Be $cmdlet.WorkerCount
            $made.Workers() | Should -Be 2
        } finally {
            $made.Dispose()
            $cmdlet.Dispose()
        }
    }

    It 'refuses through its constructor a pool with no workers' {
        { [Flynnel.IoPool]::new(0) } | Should -Throw -ExpectedMessage '*at least one*'
    }

    It 'says when the process has no global pool rather than writing an empty one' {
        $warnings = @()
        $global = Get-FlynnelIoPool -WarningVariable warnings
        if ($null -eq $global) {
            $warnings.Count | Should -BeGreaterThan 0
        } else {
            $global.WorkerCount | Should -BeGreaterThan 0
        }
    }
}
