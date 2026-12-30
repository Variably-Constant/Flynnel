# The plan family: that a plan has what it was given, that a change
# writes a copy, and that a plan gets to the cmdlets that take one.
#
# A plan is a value rather than a fluent object, because the binding
# cannot pass an object with Rust-only state back into a cmdlet. So
# the assertion that matters most is the last group: a plan built here
# and passed to a kernel actually governs that kernel.

BeforeAll {
    . (Join-Path $PSScriptRoot 'Common.ps1')
    Import-FlynnelModule
}

Describe 'the types this family exports' {
    It 'shapes each type the way its cmdlet documents' {
        $shape = @{
            'Flynnel.JobPlan'      = @('KOuter', 'BatchSize', 'Profile', 'Workers', 'Shape')
            'Flynnel.ResolvedPlan' = @('Tier', 'ResolvedWorkers', 'CallerPinned',
                                       'EffectiveUseSmt', 'OptimalChunkCount', 'Backend')
            'Flynnel.ProfileRow'   = @('Profile', 'IsLatencyBound', 'DefaultNsPerElem',
                                       'DequeTierHint')
        }
        foreach ($type in $shape.Keys) {
            $properties = @(Get-FlynnelTypeProperty -TypeName $type | ForEach-Object Name)
            foreach ($wanted in $shape[$type]) {
                $properties | Should -Contain $wanted -Because "$type must have $wanted"
            }
        }
    }

    It 'gives every plan enum at least one value' {
        foreach ($name in 'Flynnel.BisectVariant', 'Flynnel.CooperativeRouting',
                          'Flynnel.VariantRouting', 'Flynnel.WorkloadShape') {
            $type = $name -as [type]
            $type | Should -Not -BeNullOrEmpty -Because "$name must be exported"
            [Enum]::GetValues($type).Count | Should -BeGreaterThan 0
        }
    }

    It 'takes every bisect variant and cooperative routing the enums declare' {
        # A value the enum names and the plan refuses would bind and
        # then fail at whichever kernel first used the plan.
        $base = New-FlynnelPlan -KOuter 8 -BatchSize 1000
        foreach ($v in [Enum]::GetValues([Flynnel.BisectVariant])) {
            (Update-FlynnelPlan -Plan $base -BisectVariant $v).BisectVariant | Should -Be $v
        }
        foreach ($r in [Enum]::GetValues([Flynnel.CooperativeRouting])) {
            (Update-FlynnelPlan -Plan $base -CooperativeRouting $r).CooperativeRouting |
                Should -Be $r
        }
    }
}

Describe 'New-FlynnelPlan' {
    It 'has the size and batch it was built with' {
        $p = New-FlynnelPlan -KOuter 8 -BatchSize 100000
        $p.KOuter | Should -Be 8
        $p.BatchSize | Should -Be 100000
    }

    It 'records the profile it was given, and nothing when given none' {
        (New-FlynnelPlan -KOuter 8 -BatchSize 1000 -Profile Streaming).Profile |
            Should -Be ([Flynnel.DispatchProfile]::Streaming)
        (New-FlynnelPlan -KOuter 8 -BatchSize 1000).Profile | Should -BeNullOrEmpty
    }

    It 'leaves every option it was not given unset' {
        # An option nobody gave must be null and not a zero, or a plan
        # would silently have a cost estimate of nought.
        $p = New-FlynnelPlan -KOuter 8 -BatchSize 1000
        foreach ($name in 'Workers', 'NumaHint', 'HwClass', 'Variant', 'LeafShape',
                          'PerItemNs', 'TaskOverheadNs', 'Shape', 'DequeTierHint') {
            $p.$name | Should -BeNullOrEmpty -Because "$name was not given"
        }
    }

    It 'refuses Bare and Profile together rather than silently preferring one' {
        { New-FlynnelPlan -KOuter 8 -BatchSize 1000 -Bare -Profile Streaming -ErrorAction Stop } |
            Should -Throw -ExpectedMessage '*Pass one or neither*'
    }

    It 'refuses a worker count of zero' {
        { New-FlynnelPlan -KOuter 8 -BatchSize 1000 -Workers 0 -ErrorAction Stop } |
            Should -Throw -ExpectedMessage '*at least one*'
    }

    It 'warns when only one half of the leaf-width model is given' {
        $warnings = @()
        $null = New-FlynnelPlan -KOuter 8 -BatchSize 1000 -PerItemNs 200 `
            -WarningVariable warnings
        $warnings.Count | Should -BeGreaterThan 0
    }

    It 'does not warn when both halves are given' {
        $warnings = @()
        $null = New-FlynnelPlan -KOuter 8 -BatchSize 1000 -PerItemNs 200 -TaskOverheadNs 900 `
            -WarningVariable warnings
        $warnings.Count | Should -Be 0
    }

    It 'runs under its Fly alias' {
        (New-FlyPlan -KOuter 4 -BatchSize 16).KOuter | Should -Be 4
    }
}

Describe '[Flynnel.JobPlan]::new' {
    # The constructor and the cmdlet run the same Rust function, so a
    # plan built either way must agree on every property. One case per
    # arity, each one argument longer than the last.

    It 'builds what New-FlynnelPlan builds from <Name>' -TestCases @(
        @{ Name = 'the two required arguments'
           Ctor = { [Flynnel.JobPlan]::new(8, 100000) }
           Cmdlet = { New-FlynnelPlan -KOuter 8 -BatchSize 100000 } }
        @{ Name = 'a profile'
           Ctor = { [Flynnel.JobPlan]::new(8, 100000, [Flynnel.DispatchProfile]::Streaming) }
           Cmdlet = { New-FlynnelPlan -KOuter 8 -BatchSize 100000 -Profile Streaming } }
        @{ Name = 'Bare'
           Ctor = { [Flynnel.JobPlan]::new(8, 100000, $null, $true) }
           Cmdlet = { New-FlynnelPlan -KOuter 8 -BatchSize 100000 -Bare } }
        @{ Name = 'a per-item cost alone'
           Ctor = { [Flynnel.JobPlan]::new(8, 100000, $null, $false, 200) }
           Cmdlet = { New-FlynnelPlan -KOuter 8 -BatchSize 100000 -PerItemNs 200 `
                          -WarningAction SilentlyContinue } }
        @{ Name = 'both halves of the leaf-width model'
           Ctor = { [Flynnel.JobPlan]::new(8, 100000, $null, $false, 200, 900) }
           Cmdlet = { New-FlynnelPlan -KOuter 8 -BatchSize 100000 -PerItemNs 200 -TaskOverheadNs 900 } }
        @{ Name = 'a leaf shape'
           Ctor = { [Flynnel.JobPlan]::new(8, 100000, $null, $false, $null, $null,
                        [Flynnel.LeafShape]::Gather) }
           Cmdlet = { New-FlynnelPlan -KOuter 8 -BatchSize 100000 -LeafShape Gather } }
        @{ Name = 'the siblings'
           Ctor = { [Flynnel.JobPlan]::new(8, 100000, $null, $false, $null, $null, $null, $true) }
           Cmdlet = { New-FlynnelPlan -KOuter 8 -BatchSize 100000 -Smt } }
        @{ Name = 'a worker count'
           Ctor = { [Flynnel.JobPlan]::new(8, 100000, $null, $false, $null, $null, $null,
                        $false, 3) }
           Cmdlet = { New-FlynnelPlan -KOuter 8 -BatchSize 100000 -Workers 3 } }
    ) {
        $built = & $Ctor
        $built | Should -BeOfType [Flynnel.JobPlan]
        Get-FlynnelPropertyDifference -Left $built -Right (& $Cmdlet) | Should -BeNullOrEmpty
    }

    It 'requires the size and the batch, as the cmdlet does' {
        # No parameterless constructor is left to make a plan of zeros.
        { [Flynnel.JobPlan]::new() } | Should -Throw
        { [Flynnel.JobPlan]::new(8) } | Should -Throw
        foreach ($ctor in [Flynnel.JobPlan].GetConstructors()) {
            @($ctor.GetParameters() | Where-Object { -not $_.IsOptional }).Count |
                Should -Be 2 -Because 'KOuter and BatchSize are the two required arguments'
        }
    }

    It 'refuses Bare and Profile together' {
        { [Flynnel.JobPlan]::new(8, 1000, [Flynnel.DispatchProfile]::Streaming, $true) } |
            Should -Throw -ExpectedMessage '*Pass one or neither*'
    }

    It 'refuses a worker count of zero' {
        { [Flynnel.JobPlan]::new(8, 1000, $null, $false, $null, $null, $null, $false, 0) } |
            Should -Throw -ExpectedMessage '*at least one*'
    }

    It 'builds a per-item cost alone as asked, without a warning' {
        # A constructor has no pipeline to warn on; only the cmdlet says
        # that the leaf-width model then has nothing to solve.
        $out = @(& { [Flynnel.JobPlan]::new(8, 1000, $null, $false, 200) } 3>&1)
        @($out | Where-Object { $_ -is [System.Management.Automation.WarningRecord] }).Count |
            Should -Be 0
        $plan = @($out | Where-Object { $_ -is [Flynnel.JobPlan] })
        $plan.Count | Should -Be 1
        $plan[0].PerItemNs | Should -Be 200
        $plan[0].TaskOverheadNs | Should -BeNullOrEmpty
    }

    It 'governs a kernel it is passed to' {
        $data = 1..2000 | ForEach-Object { [double]$_ }
        $pinned = [Flynnel.JobPlan]::new(10, 2000, $null, $false, $null, $null, $null, $false, 1)
        $got = Invoke-FlynnelMap -InputObject $data -Operation Square -Plan $pinned
        $want = $data | ForEach-Object { $_ * $_ }
        (Compare-Object $got $want -SyncWindow 0).Count | Should -Be 0
    }
}

Describe 'Update-FlynnelPlan' {
    It 'writes a copy and leaves the original alone' {
        $base = New-FlynnelPlan -KOuter 8 -BatchSize 1000
        $changed = Update-FlynnelPlan -Plan $base -Workers 3
        $changed.Workers | Should -Be 3
        $base.Workers | Should -BeNullOrEmpty
    }

    It 'takes a plan from the pipeline' {
        $p = New-FlynnelPlan -KOuter 8 -BatchSize 1000 | Update-FlynnelPlan -Smt
        $p.Smt | Should -BeTrue
    }

    It 'leaves an option it was not given as it was' {
        $base = Update-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 1000) `
            -Workers 4 -Variant Faithful
        $next = Update-FlynnelPlan -Plan $base -Workers 6
        $next.Workers | Should -Be 6
        $next.Variant | Should -Be ([Flynnel.Variant]::Faithful)
    }

    It 'returns every value it was given' {
        $p = Update-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 1000) `
            -HwClass Avx2 -Variant Faithful -LeafShape Gather `
            -DequeTierHint IntraCcx -MailboxRouting
        $p.HwClass | Should -Be ([Flynnel.HwClass]::Avx2)
        $p.Variant | Should -Be ([Flynnel.Variant]::Faithful)
        $p.LeafShape | Should -Be ([Flynnel.LeafShape]::Gather)
        $p.DequeTierHint | Should -Be ([Flynnel.DequeTier]::IntraCcx)
        $p.MailboxRouting | Should -BeTrue
    }

    It 'composes, each call writing a further copy' {
        $p = New-FlynnelPlan -KOuter 8 -BatchSize 1000 |
            Update-FlynnelPlan -Smt |
            Update-FlynnelPlan -Workers 4 |
            Update-FlynnelPlan -NumaHint 0
        $p.Smt | Should -BeTrue
        $p.Workers | Should -Be 4
        $p.NumaHint | Should -Be 0
    }

    It 'refuses a worker count of zero' {
        { Update-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 1000) `
            -Workers 0 -ErrorAction Stop } | Should -Throw -ExpectedMessage '*at least one*'
    }

    It 'makes a plan background work, and foreground again' {
        $base = New-FlynnelPlan -KOuter 8 -BatchSize 1000
        $base.Background | Should -BeFalse
        $background = $base | Update-FlynnelPlan -Background
        $background.Background | Should -BeTrue
        $base.Background | Should -BeFalse -Because 'the change writes a copy'
        ($background | Update-FlynnelPlan -Background:$false).Background | Should -BeFalse
    }

    It 'runs a kernel under a background plan to its whole result while nothing is in the foreground' {
        # The pool's own start-up calibration is a foreground dispatch, and a
        # background kernel that meets one writes FlynnelBackgroundStopped
        # and writes nothing else, so a stop is read and the kernel run again.
        $data = 1..2000 | ForEach-Object { [double]$_ }
        $want = $data | ForEach-Object { $_ * $_ }
        $background = New-FlynnelPlan -KOuter 10 -BatchSize 2000 | Update-FlynnelPlan -Background
        $answered = $false
        for ($attempt = 0; $attempt -lt 20 -and -not $answered; $attempt++) {
            $stops = $null
            $got = Invoke-FlynnelMap -InputObject $data -Operation Square -Plan $background `
                -ErrorAction SilentlyContinue -ErrorVariable stops
            if ($stops.Count -eq 0) {
                (Compare-Object $got $want -SyncWindow 0).Count | Should -Be 0
                $answered = $true
            } else {
                $stops[0].FullyQualifiedErrorId | Should -BeLike 'FlynnelBackgroundStopped*'
                @($got).Count | Should -Be 0 -Because 'a stopped kernel writes nothing'
                Start-Sleep -Milliseconds 50
            }
        }
        $answered | Should -BeTrue -Because 'some attempt ran with no foreground dispatch on the pool'
    }
}

Describe 'Invoke-FlynnelBackgroundScope' {
    It 'writes the output of a script that nothing stops' {
        # As for a background plan, the pool's start-up calibration can stop
        # a script, so a stop is read and the script run again.
        $data = [double[]](1..2000)
        $answered = $false
        for ($attempt = 0; $attempt -lt 20 -and -not $answered; $attempt++) {
            $errors = $null
            $out = @(Invoke-FlynnelBackgroundScope {
                'before'
                Invoke-FlynnelMap -InputObject $data -Operation Square
                'after'
            } -ErrorAction SilentlyContinue -ErrorVariable errors)
            if ($errors.Count -eq 0) {
                $out[0] | Should -Be 'before'
                $out[-1] | Should -Be 'after'
                $out.Count | Should -BeGreaterThan 2 -Because 'the kernel wrote its result between the two'
                $answered = $true
            } else {
                $errors[0].FullyQualifiedErrorId | Should -BeLike 'FlynnelBackgroundStopped*'
                Start-Sleep -Milliseconds 50
            }
        }
        $answered | Should -BeTrue -Because 'some attempt ran with no foreground dispatch on the pool'
    }

    It 'ends the script at the kernel that stopped and writes the stop in place of its output' {
        # A second runspace keeps one foreground dispatch running on the
        # pool for its whole run: an exploration whose every arm runs its
        # declared work to the end, with nothing crossing into the shell but
        # its report. The scope's script starts once the pool shows
        # foreground work, so the kernel's first boundary finds it.
        $holder = [powershell]::Create()
        $null = $holder.AddScript({
            param($manifest)
            Import-Module $manifest -ErrorAction Stop
            $null = Measure-FlynnelExploreSelect -Count 1000000 -Attempts 4 -Operation Sqrt -Repetitions 500
        }).AddArgument((Join-Path $env:PWRS_MODULE 'Flynnel.psd1'))
        $handle = $holder.BeginInvoke()
        try {
            $deadline = [DateTime]::UtcNow.AddSeconds(30)
            while (-not (Get-FlynnelPool).ForegroundWaiting -and -not $handle.IsCompleted -and
                [DateTime]::UtcNow -lt $deadline) {
                Start-Sleep -Milliseconds 5
            }
            # Counted, not enumerated: the enumerator of a running instance's
            # stream waits for the instance to finish.
            (Get-FlynnelPool).ForegroundWaiting | Should -BeTrue -Because (
                "the holder's exploration is running on the pool, with $($holder.Streams.Error.Count) records on its error stream")
            $data = [double[]](1..2000)
            $errors = $null
            $out = @(Invoke-FlynnelBackgroundScope {
                'before'
                Invoke-FlynnelMap -InputObject $data -Operation Square
                'after'
            } -ErrorAction SilentlyContinue -ErrorVariable errors)
            $errors.Count | Should -Be 1 -Because 'the kernel found the foreground dispatch at its first boundary'
            $errors[0].FullyQualifiedErrorId | Should -BeLike 'FlynnelBackgroundStopped*'
            $out.Count | Should -Be 0 -Because 'a stopped script writes none of its output'
        } finally {
            $null = $holder.EndInvoke($handle)
            $holder.Dispose()
        }
        # The pool runs the next kernel, outside any scope, to its result.
        $after = Invoke-FlynnelMap -InputObject ([double[]](1..4)) -Operation Square
        (Compare-Object $after @(1.0, 4.0, 9.0, 16.0) -SyncWindow 0).Count | Should -Be 0
    }

    It 'passes an error of the script through as its own' {
        { Invoke-FlynnelBackgroundScope { throw 'not a stop' } -ErrorAction Stop } |
            Should -Throw -ExpectedMessage '*not a stop*'
    }

    It 'nests, each scope writing its own script''s output' {
        $out = @(Invoke-FlynnelBackgroundScope { Invoke-FlynnelBackgroundScope { 'inner' }; 'outer' })
        ($out -join ',') | Should -Be 'inner,outer'
    }

    It 'stops the script at the first boundary once its flag is raised, and runs it through once lowered' {
        $flag = [Flynnel.StopFlag]::new()
        $flag.IsRaised() | Should -BeFalse
        $flag.Raise()
        $flag.IsRaised() | Should -BeTrue
        $data = [double[]](1..2000)
        $errors = $null
        $out = @(Invoke-FlynnelBackgroundScope -Until $flag {
            'before'
            Invoke-FlynnelMap -InputObject $data -Operation Square
            'after'
        } -ErrorAction SilentlyContinue -ErrorVariable errors)
        $errors.Count | Should -Be 1 -Because 'a raised flag stops the kernel at its first boundary'
        $errors[0].FullyQualifiedErrorId | Should -BeLike 'FlynnelBackgroundStopped*'
        $out.Count | Should -Be 0 -Because 'a stopped script writes none of its output'
        $flag.Lower()
        $flag.IsRaised() | Should -BeFalse
        # The pool's start-up calibration can still stop it, as for any
        # background work, so a stop is read and the script run again.
        $answered = $false
        for ($attempt = 0; $attempt -lt 20 -and -not $answered; $attempt++) {
            $errors = $null
            $out = @(Invoke-FlynnelBackgroundScope -Until $flag {
                'before'
                Invoke-FlynnelMap -InputObject $data -Operation Square
                'after'
            } -ErrorAction SilentlyContinue -ErrorVariable errors)
            if ($errors.Count -eq 0) {
                $out[-1] | Should -Be 'after'
                $answered = $true
            } else {
                Start-Sleep -Milliseconds 50
            }
        }
        $answered | Should -BeTrue -Because 'a lowered flag lets the script run through'
    }

    It 'reads an outer scope''s raised flag in the scopes inside it' {
        $flag = [Flynnel.StopFlag]::new()
        $flag.Raise()
        $data = [double[]](1..2000)
        $errors = $null
        $out = @(Invoke-FlynnelBackgroundScope -Until $flag {
            $inner = $null
            Invoke-FlynnelBackgroundScope {
                Invoke-FlynnelMap -InputObject $data -Operation Square
            } -ErrorAction SilentlyContinue -ErrorVariable inner
            "inner stops: $($inner.Count)"
        } -ErrorAction SilentlyContinue -ErrorVariable errors)
        $errors.Count | Should -Be 0 -Because 'the inner scope wrote its stop and the outer script ran on'
        ($out -join ',') | Should -Be 'inner stops: 1'
    }
}

Describe 'workload shapes' {
    It 'takes a shape that needs no numbers' {
        $p = Update-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 1000) `
            -Shape Streaming
        $p.Shape | Should -Be ([Flynnel.WorkloadShape]::Streaming)
    }

    It 'takes a shape with its numbers' {
        $p = Update-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 1000) `
            -Shape WorkSteal -ShapeConsumers 8 -ShapeBatchSize 64
        $p.ShapeConsumers | Should -Be 8
        $p.ShapeBatchSize | Should -Be 64
    }

    It 'refuses a shape whose numbers are missing rather than using zero' {
        # A shape is a name plus the numbers it needs. A zero consumer
        # count is a number nobody gave, and it would dispatch.
        { Update-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 1000) `
            -Shape WorkSteal -ErrorAction Stop } |
            Should -Throw -ExpectedMessage '*ShapeConsumers*'
        { Update-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 1000) `
            -Shape ProducerFast -ErrorAction Stop } |
            Should -Throw -ExpectedMessage '*ShapeBurst*'
    }
}

Describe 'Resolve-FlynnelPlan' {
    It 'passes the plan''s own inputs through unchanged' {
        $plan = New-FlynnelPlan -KOuter 8 -BatchSize 100000 -PerItemNs 200 -TaskOverheadNs 900
        $r = Resolve-FlynnelPlan -Plan $plan
        $r.KOuter | Should -Be $plan.KOuter
        $r.BatchSize | Should -Be $plan.BatchSize
    }

    It 'says a profile was named when one was' {
        (Resolve-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 1000 `
            -Profile Streaming)).ProfileExplicit | Should -BeTrue
        (Resolve-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 1000)).ProfileExplicit |
            Should -BeFalse
    }

    It 'resolves the worker count the caller pinned' {
        $r = Resolve-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 100000 -Workers 3)
        $r.ResolvedWorkers | Should -Be 3
        $r.CallerPinned | Should -BeOfType [bool]
    }

    It 'resolves at least one worker and no more than the pool has' {
        $r = Resolve-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 100000)
        $r.ResolvedWorkers | Should -BeGreaterThan 0
        $r.ResolvedWorkers | Should -BeLessOrEqual (Get-FlynnelPool).TotalWorkers
    }

    It 'gives a caller who asks for the siblings the siblings' {
        # The profile sets SMT for a plan that does not say. A plan
        # that does say is the caller's statement and wins over the
        # profile. Neither wins over the leaves: once the timed leaves
        # read uniform, a plan with no call site gives the siblings up,
        # and this process has timed whatever the suites before this one
        # dispatched. So the reading starts from no leaves.
        Reset-FlynnelLeafStat
        (Resolve-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 100000 `
            -Profile LatencyBound)).EffectiveUseSmt | Should -BeTrue
        (Resolve-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 100000 `
            -Profile Streaming -Smt)).EffectiveUseSmt | Should -BeTrue
    }

    It 'reports nothing for the leaf width until both its inputs are set' {
        (Resolve-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 8 -BatchSize 100000)).OptimalChunkCount |
            Should -BeNullOrEmpty
        $one = New-FlynnelPlan -KOuter 8 -BatchSize 100000 -PerItemNs 200 `
            -WarningAction SilentlyContinue
        (Resolve-FlynnelPlan -Plan $one).OptimalChunkCount | Should -BeNullOrEmpty
    }

    It 'reports a count once both are set' {
        $both = New-FlynnelPlan -KOuter 8 -BatchSize 100000 -PerItemNs 200 -TaskOverheadNs 900
        (Resolve-FlynnelPlan -Plan $both).OptimalChunkCount | Should -BeGreaterThan 0
    }

    It 'takes a plan from the pipeline' {
        (New-FlynnelPlan -KOuter 8 -BatchSize 1000 | Resolve-FlynnelPlan).KOuter | Should -Be 8
    }

    It 'gives the same answer for two plans built the same way' {
        $a = Resolve-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 9 -BatchSize 50000)
        $b = Resolve-FlynnelPlan -Plan (New-FlynnelPlan -KOuter 9 -BatchSize 50000)
        $a.ResolvedWorkers | Should -Be $b.ResolvedWorkers
        $a.Tier | Should -Be $b.Tier
    }
}

Describe 'a plan gets to the cmdlets that take one' {
    It 'governs a kernel it is passed to' {
        # The whole reason a plan is a value. A plan that no cmdlet can
        # accept is a plan nobody can use.
        $data = 1..2000 | ForEach-Object { [double]$_ }
        $pinned = New-FlynnelPlan -KOuter 10 -BatchSize 2000 -Workers 1
        $got = Invoke-FlynnelMap -InputObject $data -Operation Square -Plan $pinned
        $want = $data | ForEach-Object { $_ * $_ }
        (Compare-Object $got $want -SyncWindow 0).Count | Should -Be 0
    }

    It 'is reported on the verbose stream by the kernel that ran it' {
        $plan = New-FlynnelPlan -KOuter 10 -BatchSize 1000 -Workers 1
        $verbose = Invoke-FlynnelMap -InputObject (1..1000) -Operation Abs -Plan $plan -Verbose 4>&1 |
            Where-Object { $_ -is [System.Management.Automation.VerboseRecord] }
        ($verbose -join ' ') | Should -Match '1 worker\(s\)'
    }

    It 'refuses a bad shape at the kernel rather than dispatching' {
        $data = 1..100 | ForEach-Object { [double]$_ }
        $bad = New-FlynnelPlan -KOuter 8 -BatchSize 100
        $bad.Shape = [Flynnel.WorkloadShape]::Cooperative
        { Invoke-FlynnelMap -InputObject $data -Operation Square -Plan $bad -ErrorAction Stop } |
            Should -Throw -ExpectedMessage '*ShapeCores*'
    }
}

Describe 'Get-FlynnelKBand' {
    It 'never goes down as the size goes up' {
        $order = @{}
        $i = 0
        foreach ($t in [Enum]::GetValues([Flynnel.SchedTier])) { $order[[string]$t] = $i; $i++ }
        $previous = -1
        foreach ($k in 0..14) {
            $rank = $order[[string](Get-FlynnelKBand -KOuter $k)]
            $rank | Should -BeGreaterOrEqual $previous
            $previous = $rank
        }
    }

    It 'puts the smallest sizes inline' {
        Get-FlynnelKBand -KOuter 0 | Should -Be ([Flynnel.SchedTier]::Inline)
    }

    It 'takes -KOuter from the pipeline, one band a size' {
        $sizes = 0, 5, 10, 14
        $piped = @($sizes | Get-FlynnelKBand)
        $piped.Count | Should -Be $sizes.Count
        for ($i = 0; $i -lt $sizes.Count; $i++) {
            $piped[$i] | Should -Be (Get-FlynnelKBand -KOuter $sizes[$i])
        }
    }
}

Describe 'Get-FlynnelDispatchProfile' {
    It 'has a row for every profile' {
        @(Get-FlynnelDispatchProfile).Count |
            Should -Be ([Enum]::GetValues([Flynnel.DispatchProfile]).Count)
    }

    It 'wakes the siblings for exactly the profiles that want them' {
        $rows = @{}
        foreach ($row in Get-FlynnelDispatchProfile) { $rows[[string]$row.Profile] = $row }
        $rows['LatencyBound'].IsLatencyBound | Should -BeTrue
        $rows['MemoryBound'].IsLatencyBound | Should -BeTrue
        $rows['PortBound'].IsLatencyBound | Should -BeFalse
        $rows['Streaming'].IsLatencyBound | Should -BeFalse
    }

    It 'gives Unspecified no cost estimate, rather than a zero one' {
        $rows = @{}
        foreach ($row in Get-FlynnelDispatchProfile) { $rows[[string]$row.Profile] = $row }
        $rows['Unspecified'].DefaultNsPerElem | Should -BeNullOrEmpty
        $rows['PortBound'].DefaultNsPerElem | Should -BeGreaterThan 0
    }
}

Describe 'a plan capped at one worker' {
    # A worker's counters move only for a job it popped from its own
    # deque or stole from a peer, so a run that never gets to the pool
    # leaves their total exactly where it was, whatever else the box is
    # doing. The crate's lib test of the same name checks the thread each
    # body ran on.
    BeforeAll {
        $script:Numbers = [double[]](1..200000)
        # The sum of the squares of 1 to 200000, an integer below 2^53, so
        # every order of adding the squares gives it exactly.
        $script:SumOfSquares = [double]2666686666700000
        $script:One = New-FlynnelPlan -KOuter 10 -BatchSize 200000 -Workers 1
        function Get-PoolJobs {
            $total = [uint64]0
            foreach ($w in @(Get-FlynnelWorker)) {
                $total += [uint64]$w.LocalPops + [uint64]$w.PeerStealHits
            }
            $total
        }
    }

    It 'keeps <Primitive> off the pool and returns what the pool returns' -TestCases @(
        @{ Primitive = 'ReduceChunks' }
        @{ Primitive = 'CollectIndexed' }
        @{ Primitive = 'ForEachChunk' }
        @{ Primitive = 'ForEachChunkIndexed' }
    ) {
        $pooled = Measure-FlynnelPrimitive -InputObject $script:Numbers -Primitive $Primitive
        $before = Get-PoolJobs
        $capped = Measure-FlynnelPrimitive -InputObject $script:Numbers -Primitive $Primitive -Plan $script:One
        Get-PoolJobs | Should -Be $before -Because 'a plan capped at one worker runs on the calling thread'
        $capped.Sum | Should -Be $script:SumOfSquares
        $pooled.Sum | Should -Be $script:SumOfSquares
    }

    It 'reports the fold it took on the calling thread' {
        $null = Measure-FlynnelPrimitive -InputObject $script:Numbers -Primitive ReduceChunks -Plan $script:One
        Get-FlynnelReducePath | Should -Be ([Flynnel.ReducePath]::Caller)
    }
}
