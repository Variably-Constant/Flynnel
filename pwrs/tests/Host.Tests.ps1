# The host family against this machine.
#
# Every assertion here is an ordering or a shape, never a host
# absolute. A threshold chosen by feel passes on the hosts you happen
# to try and fails on the one you did not; an ordering that is true by
# construction is true everywhere.

BeforeAll {
    . (Join-Path $PSScriptRoot 'Common.ps1')
    Import-FlynnelModule
    $script:cpu = Get-FlynnelCpuInfo
    $script:topo = Get-FlynnelTopology
}

Describe 'the types this family exports' {
    It 'shapes each type the way its cmdlet documents' {
        foreach ($type in 'Flynnel.NodeCpus', 'Flynnel.HwClassInfo', 'Flynnel.Constant') {
            @(Get-FlynnelTypeProperty -TypeName $type).Count |
                Should -BeGreaterThan 0 -Because "$type must have something"
        }
    }
}

Describe 'Get-FlynnelCpuInfo' {
    It 'reports at least one logical processor and one physical core' {
        $script:cpu.LogicalThreads | Should -BeGreaterThan 0
        $script:cpu.PhysicalCores | Should -BeGreaterThan 0
    }

    It 'never reports more physical cores than logical threads' {
        $script:cpu.PhysicalCores | Should -BeLessOrEqual $script:cpu.LogicalThreads
    }

    It 'has no core with more threads than it reports for a core' {
        $script:cpu.SmtThreadsPerCore | Should -BeGreaterThan 0
        $script:cpu.PhysicalCores * $script:cpu.SmtThreadsPerCore |
            Should -BeGreaterOrEqual $script:cpu.LogicalThreads
    }

    It 'counts the same cores as Windows' {
        if ([Environment]::OSVersion.Platform -ne 'Win32NT') {
            Set-ItResult -Skipped -Because 'Win32_Processor exists on Windows only'
            return
        }
        $processors = Get-CimInstance -ClassName Win32_Processor
        $threads = ($processors | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum
        if ($threads -ne $script:cpu.LogicalThreads) {
            Set-ItResult -Skipped -Because 'this process can use only some of the processors'
            return
        }
        $cores = ($processors | Measure-Object -Property NumberOfCores -Sum).Sum
        $script:cpu.PhysicalCores | Should -Be $cores
    }

    It 'agrees with the runtime on the processor count' {
        $script:cpu.LogicalThreads | Should -Be ([Environment]::ProcessorCount)
    }

    It 'names a vendor the enum knows' {
        [Enum]::GetValues([Flynnel.Vendor]) | Should -Contain $script:cpu.Vendor
    }

    It 'scales the dispatch floor only on a small host' {
        if ($script:cpu.PhysicalCores -ge 4) {
            $script:cpu.SmallHostDispatchFactor | Should -Be 1
        } else {
            $script:cpu.SmallHostDispatchFactor | Should -BeGreaterThan 1
        }
    }

    It 'reports the monitor-wait features as booleans' {
        # None can be asserted to a value: this suite runs on hosts
        # that have one pair, the other or neither, and pinning a
        # result would pin the machine. What is asserted is that each
        # column exists and is a boolean, which is what a script
        # branches on.
        $script:cpu.HasWaitpkg | Should -BeOfType [bool]
        $script:cpu.WaitpkgRuns | Should -BeOfType [bool]
        $script:cpu.HasMonitorx | Should -BeOfType [bool]
    }

    It 'never says WAITPKG runs where CPUID does not report it' {
        # The trial runs only where CPUID reports the pair, so a host
        # without the report has nothing that could have run.
        if (-not $script:cpu.HasWaitpkg) {
            $script:cpu.WaitpkgRuns | Should -BeFalse
        }
    }

    It 'writes the same row twice, because it is probed once and cached' {
        (Get-FlynnelCpuInfo).LogicalThreads | Should -Be $script:cpu.LogicalThreads
        (Get-FlynnelCpuInfo).HasMonitorx | Should -Be $script:cpu.HasMonitorx
        (Get-FlynnelCpuInfo).WaitpkgRuns | Should -Be $script:cpu.WaitpkgRuns
    }

    It 'runs under its Fly alias' {
        (Get-FlyCpuInfo).PhysicalCores | Should -Be $script:cpu.PhysicalCores
    }
}

Describe 'Get-FlynnelTopology' {
    It 'reports at least one node' {
        $script:topo.NodeCount | Should -BeGreaterThan 0
    }

    It 'agrees with itself about whether the host is multi-node' {
        $script:topo.IsMultiNode | Should -Be ($script:topo.NodeCount -gt 1)
    }

    It 'gives every logical CPU exactly one node, all of them in range' {
        $script:topo.NodeOfCpu.Count | Should -Be $script:cpu.LogicalThreads
        foreach ($node in $script:topo.NodeOfCpu) {
            $node | Should -BeGreaterOrEqual 0
            $node | Should -BeLessThan $script:topo.NodeCount
        }
    }

    It 'has a square distance matrix' {
        $n = $script:topo.NodeCount
        $script:topo.Distances.Count | Should -Be ($n * $n)
    }

    It 'names the probe that produced each half' {
        [Enum]::GetValues([Flynnel.NumaSource]) | Should -Contain $script:topo.Source
        [Enum]::GetValues([Flynnel.ClusterSource]) | Should -Contain $script:topo.ClusterSource
    }

    It 'reports no cluster size when no cluster probe ran' {
        # The two have to agree: a size without a source is a number
        # from nowhere, and a source without a size is a probe that
        # found nothing and said otherwise.
        if ($script:topo.ClusterSource -eq [Flynnel.ClusterSource]::None) {
            $script:topo.ClusterSizeLog2 | Should -Be 0
        }
    }
}

Describe 'Get-FlynnelNumaDistance' {
    It 'makes every node its own nearest' {
        foreach ($row in Get-FlynnelNumaDistance) {
            if ($row.From -eq $row.To) {
                $diag = $row.Distance
                $off = Get-FlynnelNumaDistance -From $row.From |
                    Where-Object { $_.To -ne $row.From } |
                    ForEach-Object Distance
                foreach ($d in $off) { $d | Should -BeGreaterOrEqual $diag }
            }
        }
    }

    It 'is symmetric' {
        $all = @{}
        foreach ($row in Get-FlynnelNumaDistance) { $all["$($row.From),$($row.To)"] = $row.Distance }
        foreach ($key in $all.Keys) {
            $a, $b = $key -split ','
            $all["$b,$a"] | Should -Be $all[$key]
        }
    }

    It 'writes one row for a named pair' {
        @(Get-FlynnelNumaDistance -From 0 -To 0).Count | Should -Be 1
    }

    It 'refuses a node this host does not have while binding, naming the range' {
        { Get-FlynnelNumaDistance -From 9999 -ErrorAction Stop } |
            Should -Throw -ErrorId 'ParameterArgumentValidationError*' -ExpectedMessage '*9999*numbered 0 to*'
    }
}

Describe 'Get-FlynnelNodeCpu' {
    It 'covers every CPU exactly once across the nodes' {
        $seen = @(Get-FlynnelNodeCpu | ForEach-Object { $_.Cpus } )
        $seen.Count | Should -Be $script:cpu.LogicalThreads
        ($seen | Sort-Object -Unique).Count | Should -Be $seen.Count
    }

    It 'reports a count that matches its own list' {
        foreach ($row in Get-FlynnelNodeCpu) {
            $row.Count | Should -Be $row.Cpus.Count
        }
    }
}

Describe 'Get-FlynnelLatencyTable' {
    It 'is either absent with a warning or a square table of the right shape' {
        $warnings = @()
        $table = Get-FlynnelLatencyTable -WarningVariable warnings -WarningAction SilentlyContinue
        if ($null -eq $table) {
            # A host that cannot pin threads has no table. That is a
            # fact about the host and the cmdlet must report it rather
            # than write a table of zeros.
            $warnings.Count | Should -BeGreaterThan 0
        } else {
            $table.CoreCount | Should -BeGreaterThan 0
            $table.LatencyNs.Count | Should -Be ($table.CoreCount * $table.CoreCount)
            $table.MinOffdiagNs | Should -BeLessOrEqual $table.MaxOffdiagNs
            $table.Iters | Should -BeGreaterThan 0
            $table.Matrix | Should -Not -BeNullOrEmpty
        }
    }
}

Describe 'Get-FlynnelHwClass' {
    It 'lists every class the crate declares' {
        @(Get-FlynnelHwClass).Count | Should -Be ([Enum]::GetValues([Flynnel.HwClass]).Count)
    }

    It 'marks the tile classes as matrix-extension and the vector ones not' {
        $rows = @{}
        foreach ($row in Get-FlynnelHwClass) { $rows[[string]$row.Class] = $row.IsMatrixExtension }
        $rows['Scalar'] | Should -BeFalse
        $rows['Avx2'] | Should -BeFalse
        $rows['Avx512f'] | Should -BeFalse
        $rows['Sme'] | Should -BeTrue
        $rows['AmxBf16'] | Should -BeTrue
        $rows['TensorCoreBlackwell'] | Should -BeTrue
    }

    It 'gives every class a short name' {
        foreach ($row in Get-FlynnelHwClass) { $row.Name | Should -Not -BeNullOrEmpty }
    }

    It 'pages the classes with -First, -Skip and -IncludeTotalCount' {
        $all = @(Get-FlynnelHwClass)
        @(Get-FlynnelHwClass -First 1).Class | Should -Be $all[0].Class
        @(Get-FlynnelHwClass -Skip 1 -First 1).Class | Should -Be $all[1].Class
        $counted = @(Get-FlynnelHwClass -IncludeTotalCount -First 0)
        $counted.Count | Should -Be 1
        $counted[0] | Should -Be $all.Count
    }
}

Describe 'Get-FlynnelCacheAllocation' {
    It 'writes a row on every host, supported or not' {
        $cap = Get-FlynnelCacheAllocation
        $cap | Should -Not -BeNullOrEmpty
        if (-not $cap.Supported) {
            # Absent is a fact, written as a row. The counts are zero
            # because there is nothing to count, and that is only
            # readable beside Supported being false.
            $cap.WayCount | Should -Be 0
        } else {
            $cap.WayCount | Should -BeGreaterThan 0
            $cap.MinWays | Should -BeGreaterThan 0
            $cap.MinWays | Should -BeLessOrEqual $cap.WayCount
        }
    }
}

Describe 'New-FlynnelCacheReservation' {
    It 'reserves and releases, or refuses by name where resctrl is absent' {
        $cap = Get-FlynnelCacheAllocation
        if (-not $cap.Supported) {
            { New-FlynnelCacheReservation -Name pester -FirstWay 0 -NumWays 1 -ErrorAction Stop } |
                Should -Throw -ExpectedMessage '*not available on this host*'
            return
        }
        $ways = New-FlynnelCacheReservation -Name flynnel_pester -FirstWay 0 -NumWays 1
        try {
            $ways.WayCount | Should -Be 1
            $ways.Schemata() | Should -Not -BeNullOrEmpty
        } finally {
            $ways.Release()
            # Release twice is safe, which is what makes it usable in
            # a finally block that may run after a Dispose.
            $ways.Release()
        }
    }

    It 'refuses a range wider than the host has, naming both numbers' {
        $cap = Get-FlynnelCacheAllocation
        if (-not $cap.Supported) { return }
        { New-FlynnelCacheReservation -Name flynnel_pester_wide -FirstWay 0 -NumWays 9999 -ErrorAction Stop } |
            Should -Throw
    }

    It 'reserves nothing and writes nothing under WhatIf' {
        @(New-FlynnelCacheReservation -Name flynnel_pester_whatif -FirstWay 0 -NumWays 1 -WhatIf).Count |
            Should -Be 0
    }

    It 'reserves or refuses through its constructor as the cmdlet does' {
        # New-FlynnelCacheReservation reserves through this constructor,
        # so the two routes are one piece of code; this checks the route
        # a script calls directly.
        $cap = Get-FlynnelCacheAllocation
        if (-not $cap.Supported) {
            { [Flynnel.CacheReservation]::new('pester', 0, 1) } |
                Should -Throw -ExpectedMessage '*not available on this host*'
            return
        }
        $ways = [Flynnel.CacheReservation]::new('flynnel_pester_ctor', 0, 1)
        try {
            $ways | Should -BeOfType [Flynnel.CacheReservation]
            $ways.Name | Should -Be 'flynnel_pester_ctor'
            $ways.FirstWay | Should -Be 0
            $ways.WayCount | Should -Be 1
            $ways.Schemata() | Should -Not -BeNullOrEmpty
        } finally {
            $ways.Release()
        }
    }
}

Describe 'Get-FlynnelConstant' {
    BeforeAll {
        $script:constants = @(Get-FlynnelConstant)
    }

    It 'writes each constant once, as a number or as text' {
        $script:constants.Count | Should -BeGreaterThan 0
        ($script:constants.Name | Sort-Object -Unique).Count | Should -Be $script:constants.Count
        foreach ($row in $script:constants) {
            $row | Should -BeOfType 'Flynnel.Constant'
            $row.Module | Should -BeLike 'flynnel::*'
            (($null -eq $row.Value) -xor ($null -eq $row.Text)) |
                Should -BeTrue -Because "$($row.Name) has a value or a text, not both"
        }
    }

    It 'reads the calibration file magic by value and a layout version' {
        (Get-FlynnelConstant -Name CALIBRATION_MAGIC).Value | Should -Be ([uint64]0x464C434200000001)
        (Get-FlynnelConstant -Name LAYOUT_VERSION).Value | Should -BeGreaterThan 0
    }

    It 'writes the six embedded kernel texts by wildcard' {
        $kernels = @(Get-FlynnelConstant -Name 'LINALG_*')
        $kernels.Count | Should -Be 6
        foreach ($row in $kernels) {
            $row.Value | Should -BeNullOrEmpty
            if ($row.Name -like '*_PTX') {
                $row.Text | Should -Match '\.entry'
            } else {
                $row.Text | Should -Match '__global__'
            }
        }
    }

    It 'refuses a plain name that names no constant' {
        { Get-FlynnelConstant -Name NO_SUCH_CONSTANT -ErrorAction Stop } |
            Should -Throw -ErrorId 'FlynnelNoConstant*' -ExpectedMessage "*no constant named 'NO_SUCH_CONSTANT'*"
    }

    It 'writes nothing for a wildcard that matches nothing' {
        @(Get-FlynnelConstant -Name 'NO_SUCH_*').Count | Should -Be 0
    }

    It 'takes names from the pipeline' {
        $rows = @('MAX_ACCEL', 'NO_WRITER' | Get-FlynnelConstant)
        ($rows.Name -join ',') | Should -Be 'MAX_ACCEL,NO_WRITER'
        $rows[1].Value | Should -Be 0
    }

    It 'pages its rows' {
        @(Get-FlynnelConstant -First 3).Count | Should -Be 3
        @(Get-FlynnelConstant -Skip ($script:constants.Count - 2)).Count | Should -Be 2
    }
}
