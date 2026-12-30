# Accelerator ops from a script: a device context held by an object or by
# the call, and one dispatch routed by the op's measured placement.
#
# Two arms, skipped by name rather than passed quietly. On any host the
# context's lifetime and every dispatch are checked against the CPU
# reference. On a host with a loadable CUDA driver the context also
# registers the device's backend, a cold size bucket races both sides,
# and the device's result is checked against the same reference.

BeforeAll {
    . (Join-Path $PSScriptRoot 'Common.ps1')
    # The cold-bucket race below needs a site file no earlier run wrote.
    $script:CalibrationDir = Use-FlynnelFreshCalibrationDirectory
    Import-FlynnelModule
    $script:TestHost = Get-FlynnelTestHost
    $script:HasCuda =[bool](Get-FlynnelBackend | Where-Object { $_.Kind -eq 'Cuda' -and $_.Available })
    Write-Host ("ACCEL_SUITE host={0}/{1} cuda={2}" -f
        $script:TestHost.Edition, $script:TestHost.Version, $script:HasCuda)

    $script:Gemm = 'flynnel.linalg.gemm_batched_f64'
    $script:Syev = 'flynnel.linalg.syev_jacobi_f64'
    $script:Gesvd = 'flynnel.linalg.gesvd_jacobi_f64'

    # Objects another suite left undisposed hold a context until they are
    # collected, which would make this suite's counts start from theirs.
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()

    function script:LinalgOpCount {
        @(Get-FlynnelAccelOp | Where-Object { $_.Name -like 'flynnel.linalg.*' }).Count
    }
    function script:CudaRegistered([uint32] $id) {
        [bool](Get-FlynnelBackend | Where-Object { $_.Kind -eq 'Cuda' -and $_.DeviceId -eq $id -and $_.Registered })
    }
    function script:RandomDoubles([int] $n, [int] $seed) {
        $r = [System.Random]::new($seed)
        $out = [double[]]::new($n)
        for ($i = 0; $i -lt $n; $i++) { $out[$i] = $r.NextDouble() * 2.0 - 1.0 }
        , $out
    }
    function script:SymmetricBatch([int] $batch, [int] $n, [int] $seed) {
        $a = RandomDoubles ($batch * $n * $n) $seed
        for ($b = 0; $b -lt $batch; $b++) {
            for ($i = 0; $i -lt $n; $i++) {
                for ($j = 0; $j -lt $i; $j++) {
                    $a[$b * $n * $n + $i * $n + $j] = $a[$b * $n * $n + $j * $n + $i]
                }
            }
        }
        , $a
    }
    function script:MaxAbsDiff([double[]] $x, [double[]] $y) {
        $x.Length | Should -Be $y.Length
        $m = 0.0
        for ($i = 0; $i -lt $x.Length; $i++) {
            $d = [Math]::Abs($x[$i] - $y[$i])
            if ($d -gt $m) { $m = $d }
        }
        $m
    }
}

Describe 'the types this family exports' {
    It 'exports <Name>' -TestCases @(
        @{ Name = 'Flynnel.AccelDevice' }, @{ Name = 'Flynnel.AccelRun' }, @{ Name = 'Flynnel.AccelSide' }
    ) {
        param($Name)
        ($Name -as [type]) | Should -Not -BeNullOrEmpty
    }
}

Describe 'a device context lives exactly as long as something holds it' {
    It 'registers the three ops while an object holds them and gives them back when it is disposed' {
        $before = LinalgOpCount
        $dev = New-FlynnelAccelDevice
        try {
            $dev.Operations | Should -Be @($script:Gemm, $script:Syev, $script:Gesvd)
            LinalgOpCount | Should -Be ($before + 3)
            if ($script:HasCuda) {
                $dev.Kind | Should -Be 'Cuda'
                CudaRegistered $dev.DeviceId | Should -BeTrue
                (Get-FlynnelAccelOp | Where-Object Name -eq $script:Gemm).HasBinding | Should -BeTrue
                (Get-FlynnelAccelTarget -Name $script:Gemm).RoutedToBackend | Should -BeTrue
            } else {
                $dev.Kind | Should -Be 'Cpu'
                (Get-FlynnelAccelOp | Where-Object Name -eq $script:Gemm).HasBinding | Should -BeFalse
            }
        } finally {
            $dev.Dispose()
        }
        LinalgOpCount | Should -Be $before
        if ($script:HasCuda) {
            CudaRegistered 0 | Should -BeFalse
        }
    }

    It 'shares one context between two objects and keeps it until the last is disposed' {
        $before = LinalgOpCount
        $first = New-FlynnelAccelDevice
        $second = New-FlynnelAccelDevice
        try {
            LinalgOpCount | Should -Be ($before + 3)
            $first.Dispose()
            LinalgOpCount | Should -Be ($before + 3)
        } finally {
            $first.Dispose()
            $second.Dispose()
        }
        LinalgOpCount | Should -Be $before
    }

    It 'holds a context for a call with no -Device only while the call runs' {
        $before = LinalgOpCount
        $r = Invoke-FlynnelAccelOp $script:Gemm -A ([double[]](1, 2, 3, 4)) -B ([double[]](5, 6, 7, 8)) -M 2 -N 2 -K 2
        $r.Values | Should -Be @(19, 22, 43, 50)
        LinalgOpCount | Should -Be $before
        if ($script:HasCuda) {
            CudaRegistered 0 | Should -BeFalse
        }
    }

    It 'refuses a device the host does not have' {
        { New-FlynnelAccelDevice -DeviceId 4096 } | Should -Throw -ErrorId 'FlynnelNoCudaDevice*'
    }

    It 'refuses a device the host does not have under WhatIf as well, before ShouldProcess' {
        { New-FlynnelAccelDevice -DeviceId 4096 -WhatIf } | Should -Throw -ErrorId 'FlynnelNoCudaDevice*'
    }

    It 'holds nothing and registers nothing under WhatIf' {
        $before = LinalgOpCount
        @(New-FlynnelAccelDevice -WhatIf).Count | Should -Be 0
        LinalgOpCount | Should -Be $before
    }
}

Describe 'one dispatch, checked against the CPU reference' {
    BeforeAll { $script:Dev = New-FlynnelAccelDevice }
    AfterAll { $script:Dev.Dispose() }

    It 'gives GEMM results bit for bit as the CPU reference does, whichever side ran' {
        $a = RandomDoubles (8 * 24 * 28) 41
        $b = RandomDoubles (8 * 28 * 20) 42
        $ref = Invoke-FlynnelGpuGemm -A $a -B $b -Batch 8 -M 24 -N 20 -K 28 -OnCpu
        $runs = @(1..3 | ForEach-Object {
                Invoke-FlynnelAccelOp $script:Gemm -Device $script:Dev -A $a -B $b -Batch 8 -M 24 -N 20 -K 28
            })
        foreach ($r in $runs) {
            MaxAbsDiff $r.Values $ref.Values | Should -Be 0
            $r.Name | Should -Be $script:Gemm
            $r.Batch | Should -Be 8
            $r.FellBack | Should -BeFalse
        }
        if ($script:HasCuda) {
            # A size bucket nothing in this process has dispatched races:
            # the kernel, then the CPU implementation, both timed.
            $runs[0].Placement | Should -Be 'Race'
            $runs[0].CpuNs | Should -BeGreaterThan 0
            $runs[0].BackendNs | Should -BeGreaterThan 0
            $runs[0].MaxAbsDifference | Should -Be 0
            $runs[0].RoutedToBackend | Should -BeTrue
            $runs[0].Backend | Should -Be 'Cuda'
            $runs[0].ResultFrom | Should -Be 'Backend'
        } else {
            foreach ($r in $runs) {
                $r.Placement | Should -Be 'Cpu'
                $r.RoutedToBackend | Should -BeFalse
                $r.ResultFrom | Should -Be 'Cpu'
                $r.MaxAbsDifference | Should -BeNullOrEmpty
            }
        }
    }

    It 'runs as a job, the device object passed to the job''s thread, and writes what it writes inline' {
        $a = RandomDoubles (8 * 24 * 28) 43
        $b = RandomDoubles (8 * 28 * 20) 44
        $ref = Invoke-FlynnelGpuGemm -A $a -B $b -Batch 8 -M 24 -N 20 -K 28 -OnCpu
        $job = Invoke-FlynnelAccelOp $script:Gemm -Device $script:Dev -A $a -B $b -Batch 8 -M 24 -N 20 -K 28 -AsJob
        $null = Wait-Job $job
        $job.State | Should -Be 'Completed'
        $r = Receive-Job $job -Wait -AutoRemoveJob
        MaxAbsDiff $r.Values $ref.Values | Should -Be 0
        $r.Name | Should -Be $script:Gemm
        $r.FellBack | Should -BeFalse
    }

    It 'gives eigenvalues ascending, within rounding of the CPU reference, whichever side ran' {
        $s = SymmetricBatch 32 8 51
        $ref = Invoke-FlynnelGpuEigen -A $s -Batch 32 -N 8 -Sorted -OnCpu
        $runs = @(1..3 | ForEach-Object {
                Invoke-FlynnelAccelOp $script:Syev -Device $script:Dev -A $s -Batch 32 -N 8 -Vectors
            })
        foreach ($r in $runs) {
            $r.Vectors.Length | Should -Be (32 * 8 * 8)
            $r.U.Length | Should -Be 0
            MaxAbsDiff $r.Values $ref.Values | Should -BeLessThan 1e-10
            if ($null -ne $r.MaxAbsDifference) {
                $r.MaxAbsDifference | Should -BeLessThan 1e-10
            }
        }
    }

    It 'gives singular values descending, within rounding of the CPU reference, and leaves A as it was' {
        $g = RandomDoubles (16 * 8 * 4) 52
        $copy = [double[]]$g.Clone()
        $ref = Invoke-FlynnelGpuSvd -A $g -Batch 16 -M 8 -N 4 -Sorted -OnCpu
        $runs = @(1..3 | ForEach-Object {
                Invoke-FlynnelAccelOp $script:Gesvd -Device $script:Dev -A $g -Batch 16 -M 8 -N 4
            })
        foreach ($r in $runs) {
            $r.U.Length | Should -Be (16 * 8 * 4)
            $r.Vectors.Length | Should -Be 0
            MaxAbsDiff $r.Values $ref.Sigma | Should -BeLessThan 1e-10
            if ($null -ne $r.MaxAbsDifference) {
                $r.MaxAbsDifference | Should -BeLessThan 1e-10
            }
        }
        MaxAbsDiff $g $copy | Should -Be 0
    }

    It 'refuses an eigen or SVD over a matrix containing a value that is not finite' {
        $bad = [double[]](1, [double]::NaN, [double]::NaN, 1)
        { Invoke-FlynnelAccelOp $script:Syev -Device $script:Dev -A $bad -N 2 } |
            Should -Throw -ErrorId 'FlynnelArgument*'
    }

    It 'refuses an op it does not run' {
        { Invoke-FlynnelAccelOp 'not.an.op' -A ([double[]](1)) -N 1 } |
            Should -Throw -ErrorId 'FlynnelUnknownAccelOp*'
    }

    It 'refuses operands of the wrong length before anything is uploaded' {
        { Invoke-FlynnelAccelOp $script:Gemm -Device $script:Dev -A ([double[]](1, 2, 3)) -B ([double[]](1, 2, 3, 4)) -M 2 -N 2 -K 2 } |
            Should -Throw -ErrorId 'FlynnelArgument*'
    }

    It 'refuses an SVD with fewer rows than columns' {
        { Invoke-FlynnelAccelOp $script:Gesvd -Device $script:Dev -A (RandomDoubles 8 1) -M 2 -N 4 } |
            Should -Throw -ErrorId 'FlynnelArgument*'
    }

    It 'refuses a device named by both -Device and -DeviceId' {
        { Invoke-FlynnelAccelOp $script:Gemm -Device $script:Dev -DeviceId 0 -A ([double[]](1)) -B ([double[]](1)) -M 1 -N 1 -K 1 } |
            Should -Throw -ErrorId 'FlynnelArgument*'
    }
}
