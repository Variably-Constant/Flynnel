# The backend family: that every backend gets a row on every host,
# that the three availability questions stay three questions, and that
# a capability nobody registered reads as absent rather than as zero.
#
# What this file does not cover, said first because it is the thing a
# reader is most likely to get wrong. Most of it asserts about a host
# with no accelerator, because that is the common case. The device
# paths - a registered CUDA backend, a bound kernel, a route
# that sends work to one - are only exercised where a device exists. So the
# suite prints what it found before it asserts anything, and the device
# assertions are skipped by name rather than quietly absent: a passing
# run on a deviceless box must never be read as covering them.

BeforeAll {
    . (Join-Path $PSScriptRoot 'Common.ps1')
    Import-FlynnelModule

    $script:TestHost = Get-FlynnelTestHost
    $script:Rows = @(Get-FlynnelBackend)
    $script:Available = @($script:Rows | Where-Object Available | ForEach-Object Name)
    $script:HasDevice = @($script:Rows |
        Where-Object { $_.Available -and $_.Kind -ne 'Cpu' }).Count -gt 0

    Write-Host ("BACKEND_SUITE host={0}/{1} platform={2} cpus={3}" -f
        $script:TestHost.Edition, $script:TestHost.Version,
        $script:TestHost.Platform, $script:TestHost.ProcessorCount)
    Write-Host ("BACKEND_SUITE available={0}" -f
        $(if ($script:Available) { $script:Available -join ',' } else { 'cpu only' }))
    if (-not $script:HasDevice) {
        Write-Host 'BACKEND_SUITE no accelerator on this host: the device assertions are skipped rather than passed'
    }
}

Describe 'the types and enums this family exports' {
    It 'shapes each type the way its cmdlet documents' {
        foreach ($type in 'Flynnel.Backend', 'Flynnel.BackendProbe', 'Flynnel.CudaDevice',
                          'Flynnel.WgpuAdapter', 'Flynnel.AccelOp', 'Flynnel.AccelTarget') {
            @(Get-FlynnelTypeProperty -TypeName $type).Count |
                Should -BeGreaterThan 0 -Because "$type must have something"
        }
    }

    It 'names every backend kind the taxonomy has' {
        $names = [enum]::GetNames([Flynnel.BackendKind])
        foreach ($kind in 'Cpu', 'Cuda', 'Rocm', 'Metal', 'Tpu', 'Ane',
                          'Wasm', 'SharedMemoryWorker', 'Custom', 'Wgpu') {
            $names | Should -Contain $kind
        }
    }
}

Describe 'Get-FlynnelBackend' {
    It 'writes a row for every enumerable kind, on every host' {
        # The point of the family: an absent device is a row reporting it.
        # A missing row reads exactly like a capability nobody bound,
        # and this module compiles every backend in, so absence is
        # always a runtime fact rather than a build one.
        $kinds = @($script:Rows | ForEach-Object { $_.Kind.ToString() })
        foreach ($kind in 'Cpu', 'Cuda', 'Rocm', 'Metal', 'Tpu', 'Ane',
                          'Wasm', 'SharedMemoryWorker', 'Wgpu') {
            $kinds | Should -Contain $kind -Because "$kind needs a row even where it is absent"
        }
    }

    It 'always has the CPU registered and available' {
        $cpu = $script:Rows | Where-Object Kind -eq 'Cpu' | Select-Object -First 1
        $cpu | Should -Not -BeNullOrEmpty
        $cpu.Registered | Should -BeTrue
        $cpu.Available | Should -BeTrue
        $cpu.IsSimt | Should -BeFalse -Because 'the CPU backend is not a SIMT device'
    }

    It 'gives the CPU real capabilities rather than zeros' {
        $cpu = $script:Rows | Where-Object Kind -eq 'Cpu' | Select-Object -First 1
        $cpu.CapabilitiesKnown | Should -BeTrue
        $cpu.SimtWidth | Should -Be 1
        $cpu.MaxThreadsInFlight | Should -BeGreaterThan 0
        $cpu.LaunchLatencyNs | Should -BeGreaterThan 0
        $cpu.H2dBandwidthBytesPerSec | Should -Be 0 -Because 'the CPU backend moves nothing across a bus'
    }

    It 'says when the capability columns are not measurements' {
        # Zero SimtWidth on an unregistered backend is the absence of a
        # reading, not a reading of zero. CapabilitiesKnown is the only
        # thing that tells those apart, and without it a script would
        # divide by a width that was never measured.
        foreach ($row in $script:Rows | Where-Object { -not $_.Registered }) {
            $row.CapabilitiesKnown | Should -BeFalse -Because "$($row.Kind) has no implementation to read from"
            $row.SimtWidth | Should -Be 0
            $row.MaxThreadsInFlight | Should -Be 0
            $row.LaunchLatencyNs | Should -Be 0
        }
    }

    It 'reads the multiprocessor count only where there is one to read' {
        # Zero with SmCountKnown false is an unread number; zero with
        # it true would be a device claiming no multiprocessors, which
        # is not a thing. Every non-CUDA row must be the former.
        foreach ($row in $script:Rows | Where-Object Kind -ne 'Cuda') {
            $row.SmCountKnown | Should -BeFalse -Because "$($row.Kind) has no multiprocessor count"
            $row.SmCount | Should -Be 0
        }
        $cuda = $script:Rows | Where-Object Kind -eq 'Cuda' | Select-Object -First 1
        if ($cuda.SmCountKnown) {
            $cuda.SmCount | Should -BeGreaterThan 0 -Because 'a count that was read is a real count'
        } else {
            $cuda.SmCount | Should -Be 0
        }
    }

    It 'reports Registered, Available and Detected as three columns' {
        foreach ($row in $script:Rows) {
            $row.Registered | Should -BeOfType [bool]
            $row.Available | Should -BeOfType [bool]
            $row.Detected | Should -BeOfType [bool]
        }
    }

    It 'says what each probe looked at' {
        # A false Available a caller cannot argue with is one they have
        # to take on faith.
        foreach ($row in $script:Rows) {
            $row.Probe | Should -Not -BeNullOrEmpty -Because "$($row.Kind) must say how it was found"
        }
    }

    It 'writes one kind when given one' {
        $one = Get-FlynnelBackend -Kind Cuda
        @($one).Count | Should -Be 1
        $one.Kind | Should -Be 'Cuda'
    }

    It 'runs under its Fly alias' {
        @(Get-FlyBackend).Count | Should -Be $script:Rows.Count
    }

    It 'pages its rows with -First, -Skip and -IncludeTotalCount' {
        @(Get-FlynnelBackend -First 1).Kind | Should -Be $script:Rows[0].Kind
        @(Get-FlynnelBackend -Skip ($script:Rows.Count - 1)).Count | Should -Be 1
        $counted = @(Get-FlynnelBackend -IncludeTotalCount -First 0)
        $counted.Count | Should -Be 1
        $counted[0] | Should -Be $script:Rows.Count
    }

    It 'throws on nothing, whatever the host has' {
        { Get-FlynnelBackend } | Should -Not -Throw
        { Get-FlynnelBackend -Kind Tpu } | Should -Not -Throw
        { Get-FlynnelBackend -Kind Custom -DeviceId 9999 } | Should -Not -Throw
    }
}

Describe 'Test-FlynnelBackend' {
    It 'agrees with the listing about what is available' {
        # Two cmdlets reading the same probe must not disagree. If they
        # ever do, one of them is caching and the caller cannot tell
        # which result is current.
        foreach ($probe in Test-FlynnelBackend) {
            $row = $script:Rows | Where-Object Kind -eq $probe.Kind | Select-Object -First 1
            if ($row) {
                $probe.Available | Should -Be $row.Available -Because "$($probe.Kind) must read the same both ways"
            }
        }
    }

    It 'probes one kind when asked' {
        $one = Test-FlynnelBackend -Kind Wasm
        @($one).Count | Should -Be 1
        $one.Kind | Should -Be 'Wasm'
    }

    It 'reports the CPU as available without claiming it probed one' {
        $cpu = Test-FlynnelBackend -Kind Cpu
        $cpu.Available | Should -BeTrue
        $cpu.Probe | Should -Match 'not probed'
    }

    It 'throws on nothing' {
        { Test-FlynnelBackend } | Should -Not -Throw
    }
}

Describe 'Get-FlynnelWgpuAdapter' {
    BeforeAll {
        $script:Adapters = @(Get-FlynnelWgpuAdapter)
        Write-Host ("BACKEND_SUITE wgpu_adapters={0}" -f $script:Adapters.Count)
    }

    It 'numbers its rows by their place in the list and fills each one' {
        for ($i = 0; $i -lt $script:Adapters.Count; $i++) {
            $row = $script:Adapters[$i]
            $row.DeviceId | Should -Be $i
            $row.Name | Should -Not -BeNullOrEmpty
            $row.Api | Should -BeIn 'Vulkan', 'Metal', 'Dx12', 'Gl'
            $row.DeviceType | Should -BeIn 'DiscreteGpu', 'IntegratedGpu', 'VirtualGpu', 'Cpu', 'Other'
        }
    }

    It 'takes one adapter by its id, and refuses one the host does not list' {
        if ($script:Adapters.Count -gt 0) {
            (Get-FlynnelWgpuAdapter -DeviceId 0).Name | Should -Be $script:Adapters[0].Name
        }
        { Get-FlynnelWgpuAdapter -DeviceId 99999 } | Should -Throw -ErrorId 'FlynnelNoWgpuAdapter*'
    }

    It 'runs under its alias and pages' {
        @(Get-FlyWgpuAdapter).Count | Should -Be $script:Adapters.Count
        @(Get-FlynnelWgpuAdapter -Skip $script:Adapters.Count).Count | Should -Be 0
        $counted = @(Get-FlynnelWgpuAdapter -IncludeTotalCount -First 0)
        $counted.Count | Should -Be 1
    }
}

Describe 'Get-FlynnelCudaDevice' {
    BeforeAll {
        $script:Devices = @(Get-FlynnelCudaDevice -WarningVariable devicesWarned -WarningAction SilentlyContinue)
        $script:DevicesWarned = @($devicesWarned)
        Write-Host ("BACKEND_SUITE cuda_devices={0}" -f $script:Devices.Count)
    }

    It 'writes a row for each device, or warns that no driver loaded' {
        if ($script:Devices.Count -eq 0) {
            $script:DevicesWarned.Count | Should -BeGreaterThan 0 -Because 'no rows must say why'
            Set-ItResult -Skipped -Because "no CUDA device on this host: $($script:DevicesWarned -join ' ')"
            return
        }
        $script:DevicesWarned.Count | Should -Be 0
        for ($i = 0; $i -lt $script:Devices.Count; $i++) {
            $script:Devices[$i].DeviceId | Should -Be $i -Because 'rows come in the driver''s order'
        }
    }

    It 'agrees with the Cuda backend row about the multiprocessors' {
        $cuda = $script:Rows | Where-Object Kind -eq 'Cuda' | Select-Object -First 1
        if ($script:Devices.Count -eq 0 -or -not $cuda.SmCountKnown) {
            Set-ItResult -Skipped -Because 'no CUDA device reported a multiprocessor count here'
            return
        }
        $script:Devices[0].Multiprocessors | Should -Be $cuda.SmCount
    }

    It 'reports facts that agree with each other' {
        if ($script:Devices.Count -eq 0) {
            Set-ItResult -Skipped -Because 'no CUDA device on this host'
            return
        }
        foreach ($d in $script:Devices) {
            $d.Name | Should -Not -BeNullOrEmpty
            $d.Capability | Should -BeGreaterThan 0
            $d.MemoryBytes | Should -BeGreaterThan 0
            $d.MaxThreadsPerBlock | Should -BeLessOrEqual $d.MaxThreadsPerMultiprocessor
            $d.Fp64Ratio | Should -BeGreaterOrEqual 1
            $d.MapsHostMemory | Should -BeOfType [bool]
            $d.Watchdog | Should -BeOfType [bool]
        }
    }

    It 'writes one device, and refuses one past the count' {
        if ($script:Devices.Count -eq 0) {
            Set-ItResult -Skipped -Because 'no CUDA device on this host'
            return
        }
        $one = Get-FlynnelCudaDevice -DeviceId 0
        @($one).Count | Should -Be 1
        $one.Name | Should -Be $script:Devices[0].Name
        { Get-FlynnelCudaDevice -DeviceId 9999 } | Should -Throw -ExpectedMessage '*no CUDA device 9999*'
    }

    It 'runs under its Fly alias' {
        @(Get-FlyCudaDevice -WarningAction SilentlyContinue).Count | Should -Be $script:Devices.Count
    }

    It 'pages by ordinal with -First, -Skip and -IncludeTotalCount' {
        if ($script:Devices.Count -eq 0) {
            Set-ItResult -Skipped -Because 'no CUDA device on this host'
            return
        }
        @(Get-FlynnelCudaDevice -First 1).DeviceId | Should -Be 0
        @(Get-FlynnelCudaDevice -Skip $script:Devices.Count).Count | Should -Be 0
        $counted = @(Get-FlynnelCudaDevice -IncludeTotalCount -First 0)
        $counted.Count | Should -Be 1
        $counted[0] | Should -Be $script:Devices.Count
    }
}

Describe 'Get-FlynnelAccelOp' {
    It 'runs without throwing, whether or not anything is registered' {
        # An empty list is the ordinary state: the crate registers its
        # linear-algebra operations only when a caller calls its register
        # function, so nothing having called it is not the same as the
        # build lacking them.
        { Get-FlynnelAccelOp } | Should -Not -Throw
    }

    It 'gives every listed operation a name and a binding column' {
        foreach ($op in Get-FlynnelAccelOp) {
            $op.Name | Should -Not -BeNullOrEmpty
            $op.HasBinding | Should -BeOfType [bool]
            # HasBinding and the bound list have to agree, or a script
            # branching on one and reading the other gets nothing.
            $op.HasBinding | Should -Be (@($op.BoundKinds).Count -gt 0)
        }
    }

    It 'filters by name' {
        { Get-FlynnelAccelOp -Name 'no-such-operation-anywhere' } | Should -Not -Throw
        @(Get-FlynnelAccelOp -Name 'no-such-operation-anywhere').Count | Should -Be 0
    }

    It 'matches plain text anywhere in a name, and a wildcard pattern against the whole name without regard to case' {
        # A device context registers the three linear-algebra operations
        # for as long as it is held, so there are names to match.
        $dev = New-FlynnelAccelDevice
        try {
            $gemm = 'flynnel.linalg.gemm_batched_f64'
            @(Get-FlynnelAccelOp -Name 'gemm_batched' | ForEach-Object Name) | Should -Contain $gemm
            $linalg = @(Get-FlynnelAccelOp -Name 'FLYNNEL.LINALG.*' | ForEach-Object Name)
            foreach ($op in $gemm, 'flynnel.linalg.syev_jacobi_f64', 'flynnel.linalg.gesvd_jacobi_f64') {
                $linalg | Should -Contain $op
            }
            @(Get-FlynnelAccelOp -Name 'gemm_*').Count | Should -Be 0
            @(Get-FlynnelAccelOp -Name '*').Count | Should -Be @(Get-FlynnelAccelOp).Count
            { Get-FlynnelAccelOp -Name 'flynnel.[' } |
                Should -Throw -ExpectedMessage '*not a wildcard pattern*'
        } finally {
            $dev.Dispose()
        }
    }

    It 'says in its help that -Name takes wildcards' {
        $attributes = (Get-Command Get-FlynnelAccelOp).Parameters['Name'].Attributes
        @($attributes | Where-Object { $_ -is [System.Management.Automation.SupportsWildcardsAttribute] }).Count |
            Should -Be 1
    }
}

Describe 'Get-FlynnelAccelTarget' {
    It 'refuses an unknown operation and says what is registered' {
        # The two mistakes are a misspelt name and an empty registry,
        # and a message that cannot tell them apart sends the reader to
        # the wrong place.
        { Get-FlynnelAccelTarget -Name 'definitely-not-registered' } |
            Should -Throw -ExpectedMessage '*definitely-not-registered*'
    }

    It 'resolves a registered operation without launching it' {
        # The skip is set here and not in a -Skip: expression.
        # Pester evaluates -Skip: during discovery, before BeforeAll
        # has imported the module, so a -Skip: calling a cmdlet of the
        # module under test throws CommandNotFoundException and the
        # whole file fails discovery. The run then reports a higher
        # pass count with no failures, because the tests that did not
        # run cannot fail - which is the most misleading shape a
        # broken suite can take.
        $ops = @(Get-FlynnelAccelOp)
        if ($ops.Count -eq 0) {
            Set-ItResult -Skipped -Because 'no accelerator operation is registered in this process'
            return
        }
        $op = $ops[0]
        $target = Get-FlynnelAccelTarget -Name $op.Name
        $target.Name | Should -Be $op.Name
        $target.RoutedToBackend | Should -BeOfType [bool]
        if (-not $target.RoutedToBackend) {
            # A false result is a real one: the CPU implementation runs.
            $target.KernelHandle | Should -Be 0
        }
    }
}

Describe 'what this run did not cover' {
    It 'records whether a device was present, so the skip is visible' {
        # Not an assertion about the host. This exists so the run's own
        # output says which half of the family it exercised, and a
        # passing run on a deviceless box is never mistaken for one
        # that covered the device paths.
        $script:HasDevice | Should -BeOfType [bool]
        if (-not $script:HasDevice) {
            Set-ItResult -Skipped -Because 'no accelerator on this host; the device routing paths were not exercised'
        }
    }
}
