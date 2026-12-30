# Work on a running GPU peer: ops on its lanes, resident buffers, the
# poller, L2, device memory, waves, mirrors and batched linear algebra.
#
# Two arms, skipped by name rather than passed quietly. On any host the
# CPU reference of every linear-algebra cmdlet runs and every device
# cmdlet refuses with no peer running. On a host with a loadable CUDA
# driver one peer is started for the device arm and torn down after it,
# and each device result is checked against the CPU reference or against
# arithmetic done here.

BeforeAll {
    . (Join-Path $PSScriptRoot 'Common.ps1')
    Import-FlynnelModule
    $script:TestHost = Get-FlynnelTestHost
    $script:HasCuda = [bool](Get-FlynnelBackend | Where-Object { $_.Kind -eq 'Cuda' -and $_.Available })
    Write-Host ("GPUDEVICE_SUITE host={0}/{1} cuda={2}" -f
        $script:TestHost.Edition, $script:TestHost.Version, $script:HasCuda)

    # Little-endian bytes of 32-bit unsigned integers and floats.
    function script:U32Bytes([uint32[]] $v) {
        $out = [System.Collections.Generic.List[byte]]::new()
        foreach ($x in $v) { $out.AddRange([BitConverter]::GetBytes($x)) }
        , $out.ToArray()
    }
    function script:F32Bytes([single[]] $v) {
        $out = [System.Collections.Generic.List[byte]]::new()
        foreach ($x in $v) { $out.AddRange([BitConverter]::GetBytes($x)) }
        , $out.ToArray()
    }
    function script:RandomDoubles([int] $n, [int] $seed) {
        $r = [System.Random]::new($seed)
        $out = [double[]]::new($n)
        for ($i = 0; $i -lt $n; $i++) { $out[$i] = $r.NextDouble() * 2.0 - 1.0 }
        , $out
    }
    # A batch of symmetric matrices.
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
    # A CUDA allocation on device 0, exported as an opaque Win32 handle the
    # way Vulkan exports memory, and mapped here so a test reads what landed
    # in it without going through the import.
    function script:Add-FlynnelTestCudaExporter {
        if ('FlynnelTestCudaExport' -as [type]) { return }
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public sealed class FlynnelTestCudaExport : IDisposable
{
    [StructLayout(LayoutKind.Sequential)] struct Location { public int Type; public int Id; }
    [StructLayout(LayoutKind.Sequential)] struct Prop { public int Type; public int HandleTypes; public Location Location; public IntPtr Win32Meta; public ulong AllocFlags; }
    [StructLayout(LayoutKind.Sequential)] struct Access { public Location Location; public int Flags; }

    [DllImport("nvcuda.dll")] static extern int cuInit(uint flags);
    [DllImport("nvcuda.dll")] static extern int cuDeviceGet(out int dev, int ordinal);
    [DllImport("nvcuda.dll")] static extern int cuDevicePrimaryCtxRetain(out IntPtr ctx, int dev);
    [DllImport("nvcuda.dll", EntryPoint = "cuDevicePrimaryCtxRelease_v2")] static extern int cuDevicePrimaryCtxRelease(int dev);
    [DllImport("nvcuda.dll", EntryPoint = "cuCtxPushCurrent_v2")] static extern int cuCtxPushCurrent(IntPtr ctx);
    [DllImport("nvcuda.dll", EntryPoint = "cuCtxPopCurrent_v2")] static extern int cuCtxPopCurrent(out IntPtr ctx);
    [DllImport("nvcuda.dll")] static extern int cuMemGetAllocationGranularity(out UIntPtr gran, ref Prop prop, int option);
    [DllImport("nvcuda.dll")] static extern int cuMemCreate(out ulong handle, UIntPtr size, ref Prop prop, ulong flags);
    [DllImport("nvcuda.dll")] static extern int cuMemExportToShareableHandle(out IntPtr shareable, ulong handle, int type, ulong flags);
    [DllImport("nvcuda.dll")] static extern int cuMemAddressReserve(out ulong ptr, UIntPtr size, UIntPtr align, ulong addr, ulong flags);
    [DllImport("nvcuda.dll")] static extern int cuMemMap(ulong ptr, UIntPtr size, UIntPtr offset, ulong handle, ulong flags);
    [DllImport("nvcuda.dll")] static extern int cuMemSetAccess(ulong ptr, UIntPtr size, ref Access desc, UIntPtr count);
    [DllImport("nvcuda.dll", EntryPoint = "cuMemsetD8_v2")] static extern int cuMemsetD8(ulong ptr, byte value, UIntPtr count);
    [DllImport("nvcuda.dll", EntryPoint = "cuMemcpyDtoH_v2")] static extern int cuMemcpyDtoH(byte[] dst, ulong src, UIntPtr count);
    [DllImport("nvcuda.dll")] static extern int cuCtxSynchronize();
    [DllImport("nvcuda.dll")] static extern int cuMemUnmap(ulong ptr, UIntPtr size);
    [DllImport("nvcuda.dll")] static extern int cuMemAddressFree(ulong ptr, UIntPtr size);
    [DllImport("nvcuda.dll")] static extern int cuMemRelease(ulong handle);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);

    public IntPtr Handle;
    public ulong Size;
    ulong va;
    ulong memory;
    IntPtr ctx;
    IntPtr meta;

    static void Ok(int r, string call)
    {
        if (r != 0) throw new InvalidOperationException(call + ": CUresult " + r);
    }

    public static FlynnelTestCudaExport Create(ulong bytes)
    {
        var e = new FlynnelTestCudaExport();
        int dev;
        Ok(cuInit(0), "cuInit");
        Ok(cuDeviceGet(out dev, 0), "cuDeviceGet");
        Ok(cuDevicePrimaryCtxRetain(out e.ctx, dev), "cuDevicePrimaryCtxRetain");
        Ok(cuCtxPushCurrent(e.ctx), "cuCtxPushCurrent");
        try
        {
            // OBJECT_ATTRIBUTES with default security: Length, then zeros.
            e.meta = Marshal.AllocHGlobal(48);
            for (int i = 0; i < 48; i += 4) Marshal.WriteInt32(e.meta, i, 0);
            Marshal.WriteInt32(e.meta, 0, 48);
            var location = new Location { Type = 1, Id = 0 };
            var prop = new Prop { Type = 1, HandleTypes = 2, Location = location, Win32Meta = e.meta, AllocFlags = 0 };
            UIntPtr gran;
            Ok(cuMemGetAllocationGranularity(out gran, ref prop, 0), "cuMemGetAllocationGranularity");
            ulong g = gran.ToUInt64();
            e.Size = (bytes + g - 1) / g * g;
            Ok(cuMemCreate(out e.memory, new UIntPtr(e.Size), ref prop, 0), "cuMemCreate");
            Ok(cuMemExportToShareableHandle(out e.Handle, e.memory, 2, 0), "cuMemExportToShareableHandle");
            Ok(cuMemAddressReserve(out e.va, new UIntPtr(e.Size), UIntPtr.Zero, 0, 0), "cuMemAddressReserve");
            Ok(cuMemMap(e.va, new UIntPtr(e.Size), UIntPtr.Zero, e.memory, 0), "cuMemMap");
            var access = new Access { Location = location, Flags = 3 };
            Ok(cuMemSetAccess(e.va, new UIntPtr(e.Size), ref access, new UIntPtr(1)), "cuMemSetAccess");
            Ok(cuMemsetD8(e.va, 0, new UIntPtr(e.Size)), "cuMemsetD8");
            Ok(cuCtxSynchronize(), "cuCtxSynchronize");
        }
        finally
        {
            IntPtr popped;
            cuCtxPopCurrent(out popped);
        }
        return e;
    }

    public byte[] Read(ulong offset, int count)
    {
        var out_ = new byte[count];
        Ok(cuCtxPushCurrent(ctx), "cuCtxPushCurrent");
        try
        {
            Ok(cuMemcpyDtoH(out_, va + offset, new UIntPtr((uint)count)), "cuMemcpyDtoH");
        }
        finally
        {
            IntPtr popped;
            cuCtxPopCurrent(out popped);
        }
        return out_;
    }

    public void Dispose()
    {
        if (ctx == IntPtr.Zero) return;
        cuCtxPushCurrent(ctx);
        cuMemUnmap(va, new UIntPtr(Size));
        cuMemAddressFree(va, new UIntPtr(Size));
        cuMemRelease(memory);
        IntPtr popped;
        cuCtxPopCurrent(out popped);
        CloseHandle(Handle);
        Marshal.FreeHGlobal(meta);
        cuDevicePrimaryCtxRelease(0);
        ctx = IntPtr.Zero;
    }
}
'@
    }

    function script:MaxAbsDiff([double[]] $x, [double[]] $y) {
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
        @{ Name = 'Flynnel.GpuTicket' }, @{ Name = 'Flynnel.GpuOpResult' },
        @{ Name = 'Flynnel.GpuLane' }, @{ Name = 'Flynnel.GpuResident' },
        @{ Name = 'Flynnel.GpuL2' }, @{ Name = 'Flynnel.GpuL2Benchmark' },
        @{ Name = 'Flynnel.GpuMemory' }, @{ Name = 'Flynnel.GpuWave' },
        @{ Name = 'Flynnel.GpuWaveStats' }, @{ Name = 'Flynnel.GpuWaveBlock' },
        @{ Name = 'Flynnel.GpuWaveRow' }, @{ Name = 'Flynnel.GpuWaveCosts' },
        @{ Name = 'Flynnel.GpuMirror' }, @{ Name = 'Flynnel.GpuMirrorStep' },
        @{ Name = 'Flynnel.GpuGemm' }, @{ Name = 'Flynnel.GpuEigen' },
        @{ Name = 'Flynnel.GpuSvd' }, @{ Name = 'Flynnel.GpuLu' },
        @{ Name = 'Flynnel.GpuEinsum' }, @{ Name = 'Flynnel.EinsumSpec' },
        @{ Name = 'Flynnel.GpuSemaphore' }, @{ Name = 'Flynnel.GpuRecipe' },
        @{ Name = 'Flynnel.GpuWideKernel' }, @{ Name = 'Flynnel.GpuWideLaunch' }
    ) {
        param($Name)
        ($Name -as [type]) | Should -Not -BeNullOrEmpty
    }

    It 'exports the enumeration <Name> with members <Members>' -TestCases @(
        @{ Name = 'Flynnel.GpuOp'; Members = 'Nop', 'Add1F32', 'SumU32' }
        @{ Name = 'Flynnel.GpuResidentOp'; Members = 'Add1F32', 'SumU32' }
        @{ Name = 'Flynnel.GpuMemoryHandle'; Members = 'D3D12Heap', 'D3D12Resource', 'OpaqueWin32', 'OpaqueFd' }
        @{ Name = 'Flynnel.GpuSemaphoreHandle'; Members = 'D3D12Fence', 'TimelineWin32', 'TimelineFd' }
        @{ Name = 'Flynnel.GpuOpStatus'; Members = 'Done', 'Failed', 'TeamIncomplete' }
        @{ Name = 'Flynnel.WaveResume'; Members = 'Device', 'Host' }
        @{ Name = 'Flynnel.WaveSliceBudget'; Members = 'Detected', 'Unbounded', 'Fixed' }
        @{ Name = 'Flynnel.WaveSliceState'; Members = 'Running', 'Yielded', 'Continue', 'Finished', 'Failed' }
        @{ Name = 'Flynnel.WaveSegmentReport'; Members = 'Expanded', 'Refused', 'Retired' }
        @{ Name = 'Flynnel.MirrorState'; Members = 'Host', 'Device', 'Both' }
        @{ Name = 'Flynnel.GpuGemmMethod'; Members = 'Exact', 'Ozaki', 'Tandem' }
        @{ Name = 'Flynnel.GpuSolver'; Members = 'Auto', 'Jacobi', 'Bisection', 'Tandem' }
    ) {
        param($Name, $Members)
        [Enum]::GetNames(($Name -as [type])) | Should -Be $Members
    }
}

Describe 'the CPU reference, on any host' {
    It 'multiplies a batch as row-major GEMM' {
        # Two 2x2 items whose products are known.
        $a = [double[]](1, 2, 3, 4, 1, 0, 0, 1)
        $b = [double[]](5, 6, 7, 8, 2, 3, 4, 5)
        $r = Invoke-FlynnelGpuGemm -A $a -B $b -Batch 2 -M 2 -N 2 -K 2 -OnCpu
        $r.OnCpu | Should -BeTrue
        $r.Values | Should -Be @(19, 22, 43, 50, 2, 3, 4, 5)
    }

    It 'factors, solves and inverts, and the inverse times A is the identity' {
        $a = [double[]](4, 3, 6, 3)
        $f = Invoke-FlynnelGpuLu -A $a -Batch 1 -N 2 -OnCpu
        $f.Determinants[0] | Should -BeLessThan (-5.999)
        $f.Determinants[0] | Should -BeGreaterThan (-6.001)
        $f.Info[0] | Should -Be 0
        $x = Invoke-FlynnelGpuSolve -Factors $f -B ([double[]](10, 12)) -Rhs 1 -OnCpu
        [Math]::Abs($x[0] - 1.0) | Should -BeLessThan 1e-12
        [Math]::Abs($x[1] - 2.0) | Should -BeLessThan 1e-12
        $inv = Invoke-FlynnelGpuSolve -Factors $f -Inverse -OnCpu
        $id = Invoke-FlynnelGpuGemm -A $inv -B $a -Batch 1 -M 2 -N 2 -K 2 -OnCpu
        MaxAbsDiff $id.Values ([double[]](1, 0, 0, 1)) | Should -BeLessThan 1e-12
    }

    It 'finds the eigenvalues of a diagonal matrix, ascending when sorted' {
        $a = [double[]](3, 0, 0, 0, 1, 0, 0, 0, 2)
        $e = Invoke-FlynnelGpuEigen -A $a -Batch 1 -N 3 -Sorted -OnCpu
        $e.Values | Should -Be @(1, 2, 3)
        $e.Sorted | Should -BeTrue
    }

    It 'finds singular values descending when sorted' {
        $a = [double[]](3, 0, 0, 4, 0, 0)
        $s = Invoke-FlynnelGpuSvd -A $a -Batch 1 -M 3 -N 2 -Sorted -OnCpu
        [Math]::Abs($s.Sigma[0] - 4.0) | Should -BeLessThan 1e-12
        [Math]::Abs($s.Sigma[1] - 3.0) | Should -BeLessThan 1e-12
    }

    It 'evaluates an einsum trace and says what a spec computes' {
        $a = [double[]](1, 2, 3, 4)
        $t = Invoke-FlynnelGpuEinsum -Spec 'ii->' -A $a -AShape 2, 2 -Batch 1 -OnCpu
        $t.Values | Should -Be @(5)
        $spec = Get-FlynnelEinsumSpec -Spec 'bij,bjk->bik' -AShape 2, 3, 4 -BShape 2, 4, 5
        $spec.OutputShape | Should -Be @(2, 3, 5)
        $spec.OutputSize | Should -Be 30
    }

    It 'runs each linear-algebra cmdlet as a job and writes what it writes inline' {
        $a = [double[]](4, 3, 6, 3)
        $run = {
            param($Job)
            $null = Wait-Job $Job
            $Job.State | Should -Be 'Completed'
            Receive-Job $Job -Wait -AutoRemoveJob
        }
        $gemm = & $run (Invoke-FlynnelGpuGemm -A ([double[]](1, 2, 3, 4)) -B ([double[]](5, 6, 7, 8)) -Batch 1 -M 2 -N 2 -K 2 -OnCpu -AsJob)
        $gemm.Values | Should -Be @(19, 22, 43, 50)
        $f = & $run (Invoke-FlynnelGpuLu -A $a -Batch 1 -N 2 -OnCpu -AsJob)
        $f.Info[0] | Should -Be 0
        $x = & $run (Invoke-FlynnelGpuSolve -Factors $f -B ([double[]](10, 12)) -Rhs 1 -OnCpu -AsJob)
        [Math]::Abs($x[0] - 1.0) | Should -BeLessThan 1e-12
        [Math]::Abs($x[1] - 2.0) | Should -BeLessThan 1e-12
        $e = & $run (Invoke-FlynnelGpuEigen -A ([double[]](3, 0, 0, 0, 1, 0, 0, 0, 2)) -Batch 1 -N 3 -Sorted -OnCpu -AsJob)
        $e.Values | Should -Be @(1, 2, 3)
        $s = & $run (Invoke-FlynnelGpuSvd -A ([double[]](3, 0, 0, 4, 0, 0)) -Batch 1 -M 3 -N 2 -Sorted -OnCpu -AsJob)
        [Math]::Abs($s.Sigma[0] - 4.0) | Should -BeLessThan 1e-12
        $t = & $run (Invoke-FlynnelGpuEinsum -Spec 'ii->' -A ([double[]](1, 2, 3, 4)) -AShape 2, 2 -Batch 1 -OnCpu -AsJob)
        $t.Values | Should -Be @(5)
    }

    It 'refuses an array whose length is not the batch''s' {
        { Invoke-FlynnelGpuGemm -A ([double[]](1, 2, 3)) -B ([double[]](1, 2, 3, 4)) -Batch 1 -M 2 -N 2 -K 2 -OnCpu } |
            Should -Throw -ExpectedMessage '*needs 4*'
    }

    It 'refuses an einsum spec that does not fit its shapes' {
        { Get-FlynnelEinsumSpec -Spec 'ij->i' -AShape 2, 3, 4 } | Should -Throw -ExpectedMessage '*does not fit*'
    }
}

Describe 'device cmdlets with no peer running' {
    BeforeAll { Remove-FlynnelGpuPeer -WarningAction SilentlyContinue | Out-Null }

    It 'refuses <Name> and names the cmdlet that starts a peer' -TestCases @(
        @{ Name = 'Submit-FlynnelGpuOp'; Call = { Submit-FlynnelGpuOp -Op Nop } }
        @{ Name = 'Get-FlynnelGpuLane'; Call = { Get-FlynnelGpuLane } }
        @{ Name = 'New-FlynnelGpuResident'; Call = { New-FlynnelGpuResident -Data ([byte[]](1, 2, 3, 4)) } }
        @{ Name = 'Import-FlynnelGpuBuffer'; Call = { Import-FlynnelGpuBuffer -Handle 4 -Kind OpaqueWin32 -Size 4096 -Length 4096 } }
        @{ Name = 'Import-FlynnelGpuSemaphore'; Call = { Import-FlynnelGpuSemaphore -Handle 4 -Kind D3D12Fence } }
        @{ Name = 'Send-FlynnelGpuSignal'; Call = { Send-FlynnelGpuSignal -Semaphore ([Flynnel.GpuSemaphore]::new()) -Value 1 } }
        @{ Name = 'Remove-FlynnelGpuSemaphore'; Call = { Remove-FlynnelGpuSemaphore -Semaphore ([Flynnel.GpuSemaphore]::new()) } }
        @{ Name = 'Get-FlynnelGpuL2'; Call = { Get-FlynnelGpuL2 } }
        @{ Name = 'Get-FlynnelGpuMemory'; Call = { Get-FlynnelGpuMemory } }
        @{ Name = 'Invoke-FlynnelGpuGemm'; Call = { Invoke-FlynnelGpuGemm -A ([double[]](1)) -B ([double[]](1)) -Batch 1 -M 1 -N 1 -K 1 } }
        @{ Name = 'New-FlynnelGpuRecipe'; Call = { New-FlynnelGpuRecipe -Op 100 -Bytes 8 -HostScript {} } }
        @{ Name = 'Get-FlynnelGpuRecipe'; Call = { Get-FlynnelGpuRecipe -Op 100 } }
        @{ Name = 'Remove-FlynnelGpuRecipe'; Call = { Remove-FlynnelGpuRecipe -Op 100 } }
        @{ Name = 'Submit-FlynnelGpuOp -UserOp'; Call = { Submit-FlynnelGpuOp -UserOp 100 } }
        @{ Name = 'Submit-FlynnelGpuWave'; Call = { Submit-FlynnelGpuWave -Wave ([Flynnel.GpuWave]::new()) -Op 100 } }
        @{ Name = 'Measure-FlynnelGpuWaveCost'; Call = { Measure-FlynnelGpuWaveCost } }
        @{ Name = 'New-FlynnelGpuWideKernel'; Call = { New-FlynnelGpuWideKernel -Entry addk -Ptx 'x' } }
        @{ Name = 'Invoke-FlynnelGpuWideKernel'; Call = { Invoke-FlynnelGpuWideKernel -Kernel ([Flynnel.GpuWideKernel]::new()) -Scalar 4 -BlockThreads 256 } }
        @{ Name = 'Wait-FlynnelGpuWideKernel'; Call = { Wait-FlynnelGpuWideKernel } }
        @{ Name = 'Remove-FlynnelGpuWideKernel'; Call = { Remove-FlynnelGpuWideKernel -Kernel ([Flynnel.GpuWideKernel]::new()) } }
    ) {
        param($Name, $Call)
        $Call | Should -Throw -ExpectedMessage '*New-FlynnelGpuPeer starts one*'
    }

    It 'refuses <Name> under WhatIf as well, before ShouldProcess' -TestCases @(
        @{ Name = 'New-FlynnelGpuRecipe'; Call = { New-FlynnelGpuRecipe -Op 100 -Bytes 8 -HostScript {} -WhatIf } }
        @{ Name = 'Remove-FlynnelGpuRecipe'; Call = { Remove-FlynnelGpuRecipe -Op 100 -WhatIf } }
        @{ Name = 'Submit-FlynnelGpuOp -UserOp'; Call = { Submit-FlynnelGpuOp -UserOp 100 -WhatIf } }
        @{ Name = 'Submit-FlynnelGpuWave'; Call = { Submit-FlynnelGpuWave -Wave ([Flynnel.GpuWave]::new()) -Op 100 -WhatIf } }
        @{ Name = 'Submit-FlynnelGpuOp'; Call = { Submit-FlynnelGpuOp -Op Nop -WhatIf } }
        @{ Name = 'New-FlynnelGpuResident'; Call = { New-FlynnelGpuResident -Data ([byte[]](1, 2, 3, 4)) -WhatIf } }
        @{ Name = 'Write-FlynnelGpuResident'; Call = { Write-FlynnelGpuResident -Resident ([Flynnel.GpuResident]::new()) -Data ([byte[]](1)) -WhatIf } }
        @{ Name = 'Remove-FlynnelGpuResident'; Call = { Remove-FlynnelGpuResident -Resident ([Flynnel.GpuResident]::new()) -WhatIf } }
        @{ Name = 'Copy-FlynnelGpuResident'; Call = { Copy-FlynnelGpuResident -From ([Flynnel.GpuResident]::new()) -To ([Flynnel.GpuResident]::new()) -WhatIf } }
        @{ Name = 'Import-FlynnelGpuBuffer'; Call = { Import-FlynnelGpuBuffer -Handle 4 -Kind OpaqueWin32 -Size 4096 -Length 4096 -WhatIf } }
        @{ Name = 'Import-FlynnelGpuSemaphore'; Call = { Import-FlynnelGpuSemaphore -Handle 4 -Kind D3D12Fence -WhatIf } }
        @{ Name = 'Send-FlynnelGpuSignal'; Call = { Send-FlynnelGpuSignal -Semaphore ([Flynnel.GpuSemaphore]::new()) -Value 1 -WhatIf } }
        @{ Name = 'Remove-FlynnelGpuSemaphore'; Call = { Remove-FlynnelGpuSemaphore -Semaphore ([Flynnel.GpuSemaphore]::new()) -WhatIf } }
        @{ Name = 'Suspend-FlynnelGpuPoller'; Call = { Suspend-FlynnelGpuPoller -WhatIf } }
        @{ Name = 'Resume-FlynnelGpuPoller'; Call = { Resume-FlynnelGpuPoller -WhatIf } }
        @{ Name = 'New-FlynnelGpuWave'; Call = { New-FlynnelGpuWave -Roots 0 -IdCapacity 4 -BarrierDeadlineNs 1000 -LongestGenerationSeedNs 1000 -WhatIf } }
        @{ Name = 'Add-FlynnelGpuWaveSegment'; Call = { Add-FlynnelGpuWaveSegment -Wave ([Flynnel.GpuWave]::new()) -Parent 0 -Id 1 -WhatIf } }
        @{ Name = 'Set-FlynnelGpuWaveSegment'; Call = { Set-FlynnelGpuWaveSegment -Wave ([Flynnel.GpuWave]::new()) -Id 1 -Report Retired -WhatIf } }
        @{ Name = 'Remove-FlynnelGpuWave'; Call = { Remove-FlynnelGpuWave -Wave ([Flynnel.GpuWave]::new()) -WhatIf } }
        @{ Name = 'New-FlynnelGpuMirror'; Call = { New-FlynnelGpuMirror -Data ([byte[]](1, 2, 3, 4)) -WhatIf } }
        @{ Name = 'Remove-FlynnelGpuMirror'; Call = { Remove-FlynnelGpuMirror -Mirror ([Flynnel.GpuMirror]::new()) -WhatIf } }
        @{ Name = 'New-FlynnelGpuWideKernel'; Call = { New-FlynnelGpuWideKernel -Entry addk -Ptx 'x' -WhatIf } }
        @{ Name = 'Remove-FlynnelGpuWideKernel'; Call = { Remove-FlynnelGpuWideKernel -Kernel ([Flynnel.GpuWideKernel]::new()) -WhatIf } }
    ) {
        param($Name, $Call)
        $Call | Should -Throw -ExpectedMessage '*New-FlynnelGpuPeer starts one*'
    }
}

Describe 'a semaphore another API exported' {
    # In a PowerShell of its own, which makes its D3D12 fence before any
    # CUDA work in that process.
    It 'is imported, set to a value D3D12 then reads, and released once' {
        if (-not $script:HasCuda) {
            Set-ItResult -Skipped -Because 'no loadable CUDA driver on this host'
            return
        }
        if ($PSVersionTable.PSEdition -eq 'Core' -and -not $IsWindows) {
            Set-ItResult -Skipped -Because 'the exporter here is D3D12'
            return
        }
        $shell = [System.Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
        $manifest = Join-Path $env:PWRS_MODULE 'Flynnel.psd1'
        $child = Join-Path $PSScriptRoot 'GpuSemaphore.child.ps1'
        $out = Join-Path ([System.IO.Path]::GetTempPath()) ('flynnel-semaphore-{0}.txt' -f $PID)
        $err = $out + '.err'
        $p = Start-Process -FilePath $shell -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError $err `
            -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $child, '-ModulePath', $manifest)
        # Windows PowerShell reports a started process's exit code only
        # when its handle was taken while it ran.
        $null = $p.Handle
        $finished = $p.WaitForExit(120000)
        $lines = @(Get-Content $out -ErrorAction SilentlyContinue)
        $errors = (Get-Content $err -ErrorAction SilentlyContinue) -join ' '
        Remove-Item $out, $err -ErrorAction SilentlyContinue
        $finished | Should -BeTrue -Because "the child wrote: $lines $errors"
        $p.ExitCode | Should -Be 0 -Because $errors
        $lines | Should -Contain 'KIND D3D12Fence'
        $lines | Should -Contain 'BEFORE 0'
        $lines | Should -Contain 'AFTER 3'
        ($lines | Where-Object { $_ -like 'SECOND_REMOVAL*' }) | Should -BeLike '*refused*removed already*'
        $lines | Should -Contain 'DONE'
    }
}

Describe 'work on a running peer' {
    BeforeAll {
        if ($script:HasCuda) {
            $script:Peer = New-FlynnelGpuPeer -Config (New-FlynnelGpuPeerConfig -Lanes 2)
        }
    }
    AfterAll {
        Remove-FlynnelGpuPeer -WarningAction SilentlyContinue | Out-Null
    }
    BeforeEach {
        if (-not $script:HasCuda) {
            Set-ItResult -Skipped -Because 'no loadable CUDA driver on this host'
        }
    }

    It 'imports an allocation another API exported, copies a pool buffer into it, and releases it once' {
        if ($PSVersionTable.PSEdition -eq 'Core' -and -not $IsWindows) {
            Set-ItResult -Skipped -Because 'the exporter here is CUDA exporting a Win32 handle'
            return
        }
        Add-FlynnelTestCudaExporter
        $exported = [FlynnelTestCudaExport]::Create(65536)
        try {
            $buf = Import-FlynnelGpuBuffer -Handle $exported.Handle.ToInt64() -Kind OpaqueWin32 -Size $exported.Size -Length 65536
            $buf.Imported | Should -BeTrue
            $buf.Bytes | Should -Be 65536
            $data = [byte[]](0..255)
            $pool = New-FlynnelGpuResident -Data $data
            $t = Copy-FlynnelGpuResident -From $pool -To $buf -Offset 1000
            (Wait-FlynnelGpuOp $t).Status | Should -Be 'Done'
            (Read-FlynnelGpuResident -Resident $buf -Offset 1000 -Length 256) | Should -Be $data
            $exported.Read(1000, 256) | Should -Be $data
            { Copy-FlynnelGpuResident -From $pool -To $buf -Offset 65400 } | Should -Throw -ExpectedMessage '*past the end*'
            { Copy-FlynnelGpuResident -From $buf -To $pool } | Should -Throw -ExpectedMessage '*source is a resident span*'
            { Write-FlynnelGpuResident -Resident $buf -Data (U32Bytes 1) -ThroughSlot } | Should -Throw -ExpectedMessage '*slot path*'
            Remove-FlynnelGpuResident -Resident $pool
            Remove-FlynnelGpuResident -Resident $buf
            { Remove-FlynnelGpuResident -Resident $buf } | Should -Throw -ExpectedMessage '*removed already*'
        } finally {
            $exported.Dispose()
        }
    }

    It 'refuses a handle value that is not open in this process' {
        { Import-FlynnelGpuBuffer -Handle 0x7FFFFFF0 -Kind OpaqueWin32 -Size 4096 -Length 4096 } |
            Should -Throw -ExpectedMessage '*not open in this process*'
        { Import-FlynnelGpuSemaphore -Handle 0x7FFFFFF0 -Kind D3D12Fence } |
            Should -Throw -ExpectedMessage '*not open in this process*'
    }

    It 'sums a payload on the device' {
        $t = Submit-FlynnelGpuOp -Op SumU32 -Payload (U32Bytes 1, 2, 3, 40)
        $t.Epoch | Should -Be $script:Peer.Epoch
        $t.PSObject.TypeNames | Should -Contain 'Flynnel.GpuTicket'
        # Test-FlynnelGpuOp only reads; it may write false before the
        # poller has run the slot, and true afterwards.
        $deadline = [DateTime]::UtcNow.AddSeconds(5)
        do { $done = Test-FlynnelGpuOp -Ticket $t } until ($done -or [DateTime]::UtcNow -gt $deadline)
        $done | Should -BeOfType [bool]
        $r = Wait-FlynnelGpuOp -Ticket $t -ResultBytes 8
        $r.PSObject.TypeNames | Should -Contain 'Flynnel.GpuOpResult'
        $r.Status | Should -Be 'Done'
        [BitConverter]::ToUInt64($r.Result, 0) | Should -Be 46
    }

    It 'adds one to every float of a payload' {
        $r = Submit-FlynnelGpuOp -Op Add1F32 -Payload (F32Bytes 1.5, -2) | Wait-FlynnelGpuOp -ResultBytes 8
        [BitConverter]::ToSingle($r.Result, 0) | Should -Be 2.5
        [BitConverter]::ToSingle($r.Result, 4) | Should -Be -1
    }

    It 'takes numbers of any type unchanged, and returns them as the type -As names' {
        $sum = Submit-FlynnelGpuOp -Op SumU32 -Payload ([uint32[]](300, 70000)) | Wait-FlynnelGpuOp -ResultBytes 8
        [BitConverter]::ToUInt64($sum.Result, 0) | Should -Be 70300
        { Submit-FlynnelGpuOp -Op SumU32 -Payload (300, 70000) } |
            Should -Throw -ExpectedMessage '*-Payload takes an array of numbers of one type*'

        $numbers = [float[]](1.5, 2.5, 300)
        $buf = New-FlynnelGpuResident -Data $numbers
        try {
            $buf.Bytes | Should -Be 12
            Write-FlynnelGpuResident -Resident $buf -Data ([float[]](7.25)) -Offset 4
            $back = Read-FlynnelGpuResident -Resident $buf -As Single
            $back.GetType() | Should -Be ([float[]])
            $back | Should -Be ([float[]](1.5, 7.25, 300))
            { Read-FlynnelGpuResident -Resident $buf -As Double } | Should -Throw -ExpectedMessage '*12 bytes*8 bytes*'
        } finally {
            Remove-FlynnelGpuResident -Resident $buf
        }

        $m = New-FlynnelGpuMirror -Data $numbers
        try {
            $back = Read-FlynnelGpuMirror -Mirror $m -As Single
            $back | Should -Be $numbers
        } finally {
            Remove-FlynnelGpuMirror -Mirror $m
        }
    }

    It 'waits on a lane oldest first, names the oldest, and counts what is outstanding' {
        # Two tickets on one lane: Nop twice lands on the next free lane each
        # time, so submit until two share a lane.
        $tickets = 1..4 | ForEach-Object { Submit-FlynnelGpuOp -Op Nop }
        $lane = $tickets[0].Lane
        $mine = @($tickets | Where-Object Lane -EQ $lane)
        $mine.Count | Should -BeGreaterThan 1
        (Get-FlynnelGpuLane | Where-Object Lane -EQ $lane).Outstanding | Should -Be $mine.Count
        { Wait-FlynnelGpuOp -Ticket $mine[1] } | Should -Throw -ExpectedMessage ("*oldest outstanding ticket is seq {0}*" -f $mine[0].Seq)
        foreach ($t in $tickets | Sort-Object Lane, Seq) { Wait-FlynnelGpuOp -Ticket $t | Out-Null }
        (Get-FlynnelGpuLane | Measure-Object Outstanding -Sum).Sum | Should -Be 0
    }

    It 'stores bytes in bulk, overwrites at an offset, reads them back and frees them once' {
        $data = [byte[]](0..255)
        $buf = New-FlynnelGpuResident -Data $data
        $buf.Bytes | Should -Be 256
        $buf.ThroughSlot | Should -BeFalse
        Write-FlynnelGpuResident -Resident $buf -Data ([byte[]](9, 9, 9)) -Offset 10
        $back = Read-FlynnelGpuResident -Resident $buf
        $back[10] | Should -Be 9
        $back[13] | Should -Be 13
        (Read-FlynnelGpuResident -Resident $buf -Offset 250 -Length 6) | Should -Be @(250, 251, 252, 253, 254, 255)
        { Write-FlynnelGpuResident -Resident $buf -Data ([byte[]](1, 2)) -Offset 255 } | Should -Throw
        Remove-FlynnelGpuResident -Resident $buf
        { Remove-FlynnelGpuResident -Resident $buf } | Should -Throw -ExpectedMessage '*removed already*'
    }

    It 'shares the blocks of -Shared buffers of the same bytes, and refuses a write while two hold them' {
        $data = [byte[]](0..255)
        $first = New-FlynnelGpuResident -Data $data -Shared
        $second = New-FlynnelGpuResident -Data $data -Shared
        $first.Shared | Should -BeTrue
        $second.Lane | Should -Be $first.Lane
        { Write-FlynnelGpuResident -Resident $first -Data ([byte[]](9)) } | Should -Throw -ExpectedMessage '*other holders*'
        Remove-FlynnelGpuResident -Resident $second
        (Read-FlynnelGpuResident -Resident $first) | Should -Be $data
        Write-FlynnelGpuResident -Resident $first -Data ([byte[]](9))
        (Read-FlynnelGpuResident -Resident $first -Length 1) | Should -Be 9
        Remove-FlynnelGpuResident -Resident $first
        { New-FlynnelGpuResident -Data $data -Shared -Lane 1 } | Should -Throw -ExpectedMessage '*do not go with -Shared*'
    }

    It 'runs a resident op where the buffer is' {
        $buf = New-FlynnelGpuResident -Data (F32Bytes 1, 2, 3, 4)
        try {
            Submit-FlynnelGpuOp -Resident $buf -ResidentOp Add1F32 | Wait-FlynnelGpuOp | Out-Null
            $back = Read-FlynnelGpuResident -Resident $buf
            [BitConverter]::ToSingle($back, 12) | Should -Be 5
        } finally {
            Remove-FlynnelGpuResident -Resident $buf
        }
    }

    It 'copies through a slot, and refuses a slot copy while a ticket is outstanding' {
        $buf = New-FlynnelGpuResident -Data (U32Bytes 7, 8) -ThroughSlot
        $buf.ThroughSlot | Should -BeTrue
        (Read-FlynnelGpuResident -Resident $buf -ThroughSlot) | Should -Be (U32Bytes 7, 8)
        $t = Submit-FlynnelGpuOp -Op Nop
        { New-FlynnelGpuResident -Data (U32Bytes 1) -ThroughSlot } | Should -Throw -ExpectedMessage '*outstanding*'
        Wait-FlynnelGpuOp -Ticket $t | Out-Null
        { New-FlynnelGpuResident -Data ([byte[]](1, 2, 3)) -ThroughSlot } | Should -Throw -ExpectedMessage '*multiple of four*'
        Remove-FlynnelGpuResident -Resident $buf
    }

    It 'returns a slot copy before it lands with -NoWait, and its ticket completes it' {
        $buf, $copy = New-FlynnelGpuResident -Data (U32Bytes 3, 4) -ThroughSlot -NoWait
        $copy.Lane | Should -Be $buf.Lane
        (Wait-FlynnelGpuOp -Ticket $copy).Status | Should -Be 'Done'
        (Read-FlynnelGpuResident -Resident $buf) | Should -Be (U32Bytes 3, 4)
        Remove-FlynnelGpuResident -Resident $buf
    }

    It 'pauses and resumes the poller' {
        Suspend-FlynnelGpuPoller | Should -BeTrue
        (Get-FlynnelGpuPeer).PollerPaused | Should -BeTrue
        { New-FlynnelGpuResident -Data (U32Bytes 1) -ThroughSlot } | Should -Throw -ExpectedMessage '*paused*'
        Resume-FlynnelGpuPoller | Should -BeFalse
        (Submit-FlynnelGpuOp -Op Nop | Wait-FlynnelGpuOp).Status | Should -Be 'Done'
    }

    It 'reads the device''s L2 ceilings and memory' {
        $l2 = Get-FlynnelGpuL2
        $l2.Supported | Should -Be ($l2.MaxPersistingBytes -gt 0 -and $l2.MaxAccessWindowBytes -gt 0)
        $m = Get-FlynnelGpuMemory
        $m.TotalBytes | Should -BeGreaterThan 0
        $m.UsedBytes | Should -BeLessOrEqual $m.TotalBytes
    }

    It 'times the L2 persisting window where the device has one' {
        if (-not (Get-FlynnelGpuL2).Supported) {
            Set-ItResult -Skipped -Because 'this device has no L2 persistence'
            return
        }
        $b = Measure-FlynnelGpuL2 -HotBytes 1MB -PollutionBytes 64MB -Iterations 8 -Runs 2
        $b.PSObject.TypeNames | Should -Contain 'Flynnel.GpuL2Benchmark'
        $b.PersistUs | Should -BeGreaterThan 0
        $b.StreamUs | Should -BeGreaterThan 0
        Write-Host ("gpu_l2 reserved={0} hot={1} speedup={2:F2}" -f $b.ReservedBytes, $b.HotBytes, $b.Speedup)
    }

    It 'times the L2 window as a job where the device has one' {
        if (-not (Get-FlynnelGpuL2).Supported) {
            Set-ItResult -Skipped -Because 'this device has no L2 persistence'
            return
        }
        $job = Measure-FlynnelGpuL2 -HotBytes 1MB -PollutionBytes 64MB -Iterations 8 -Runs 2 -AsJob
        $null = Wait-Job $job
        $job.State | Should -Be 'Completed'
        $b = Receive-Job $job -Wait -AutoRemoveJob
        $b.PSObject.TypeNames | Should -Contain 'Flynnel.GpuL2Benchmark'
        $b.PersistUs | Should -BeGreaterThan 0
    }

    It 'creates a wave, links and reports segments, reads it, and frees it once' {
        $w = New-FlynnelGpuWave -Roots 0, 1 -IdCapacity 64 -RobCapacity 64 -BarrierDeadlineNs 50000000 `
            -LongestGenerationSeedNs 1000000 -SliceBudget Unbounded
        $w.Epoch | Should -Be $script:Peer.Epoch
        $w.RobCapacity | Should -Be 64
        Add-FlynnelGpuWaveSegment -Wave $w -Parent 0, 0 -Id 2, 3
        Set-FlynnelGpuWaveSegment -Wave $w -Id 2, 3 -Report Retired
        $s = Get-FlynnelGpuWave -Wave $w
        $s.PSObject.TypeNames | Should -Contain 'Flynnel.GpuWaveStats'
        $s.Failed | Should -BeFalse
        # No user op runs here, so no wave has been calibrated on this
        # device unless a stored record says otherwise; either result is
        # a reading, and a warning when there is none.
        $costs = @(Get-FlynnelGpuWaveCost -WarningAction SilentlyContinue)
        foreach ($c in $costs) { $c.PSObject.TypeNames | Should -Contain 'Flynnel.GpuWaveCosts' }
        $s.Blocks | Should -Be $w.Width
        @(Get-FlynnelGpuWaveBlock -Wave $w).Count | Should -Be $w.Width
        @(Get-FlynnelGpuWaveRow -Wave $w).Root | Should -Be @(0, 1)
        (Get-Item "Flynnel:\peer\waves\$($w.Id)").Id | Should -Be $w.Id
        Remove-FlynnelGpuWave -Wave $w
        { Remove-FlynnelGpuWave -Wave $w } | Should -Throw -ExpectedMessage '*removed already*'
    }

    It 'takes each ticket, resident, wave and mirror from the pipeline' {
        # The calls of the tests above, with the object piped in.
        $t = Submit-FlynnelGpuOp -Op Nop
        $deadline = [DateTime]::UtcNow.AddSeconds(5)
        do { $done = $t | Test-FlynnelGpuOp } until ($done -or [DateTime]::UtcNow -gt $deadline)
        $done | Should -BeOfType [bool]
        (Wait-FlynnelGpuOp -Ticket $t).Status | Should -Be 'Done'

        $buf = New-FlynnelGpuResident -Data ([byte[]](0..15))
        ($buf | Read-FlynnelGpuResident) | Should -Be ([byte[]](0..15))
        $buf | Remove-FlynnelGpuResident
        { Remove-FlynnelGpuResident -Resident $buf } | Should -Throw -ExpectedMessage '*removed already*'

        $w = New-FlynnelGpuWave -Roots 0, 1 -IdCapacity 64 -RobCapacity 64 -BarrierDeadlineNs 50000000 `
            -LongestGenerationSeedNs 1000000 -SliceBudget Unbounded
        ($w | Get-FlynnelGpuWave).Blocks | Should -Be $w.Width
        @($w | Get-FlynnelGpuWaveBlock).Count | Should -Be $w.Width
        @($w | Get-FlynnelGpuWaveRow).Root | Should -Be @(0, 1)
        $w | Remove-FlynnelGpuWave
        { Remove-FlynnelGpuWave -Wave $w } | Should -Throw -ExpectedMessage '*removed already*'

        $m = New-FlynnelGpuMirror -Data (F32Bytes 1, 2)
        $removed = $false
        try {
            ($m | Invoke-FlynnelGpuMirror).PSObject.TypeNames | Should -Contain 'Flynnel.GpuMirrorStep'
            $back = $m | Read-FlynnelGpuMirror
            [BitConverter]::ToSingle($back, 0) | Should -Be 2
            $m | Remove-FlynnelGpuMirror
            $removed = $true
        } finally {
            if (-not $removed) { Remove-FlynnelGpuMirror -Mirror $m }
        }
    }

    It 'steps a mirror on whichever side the site has measured to be cheaper, and reads its bytes' {
        $m = New-FlynnelGpuMirror -Data (F32Bytes 1, 2)
        try {
            $step = Invoke-FlynnelGpuMirror -Mirror $m
            $step.PSObject.TypeNames | Should -Contain 'Flynnel.GpuMirrorStep'
            $step.Placement | Should -Not -BeNullOrEmpty
            $back = Read-FlynnelGpuMirror -Mirror $m
            [BitConverter]::ToSingle($back, 0) | Should -Be 2
            [BitConverter]::ToSingle($back, 4) | Should -Be 3
        } finally {
            Remove-FlynnelGpuMirror -Mirror $m
        }
    }

    It 'steps a mirror as a job, from the job''s thread' {
        $m = New-FlynnelGpuMirror -Data (F32Bytes 1, 2)
        try {
            $job = Invoke-FlynnelGpuMirror -Mirror $m -AsJob
            $null = Wait-Job $job
            $job.State | Should -Be 'Completed'
            $step = Receive-Job $job -Wait -AutoRemoveJob
            $step.PSObject.TypeNames | Should -Contain 'Flynnel.GpuMirrorStep'
            [BitConverter]::ToSingle((Read-FlynnelGpuMirror -Mirror $m), 0) | Should -Be 2
        } finally {
            Remove-FlynnelGpuMirror -Mirror $m
        }
    }

    It 'submits, allocates, writes and frees nothing under WhatIf' {
        $outstanding = (Get-FlynnelGpuLane | Measure-Object Outstanding -Sum).Sum
        @(Submit-FlynnelGpuOp -Op Nop -WhatIf).Count | Should -Be 0
        @(New-FlynnelGpuResident -Data ([byte[]](0..15)) -WhatIf).Count | Should -Be 0
        (Get-FlynnelGpuLane | Measure-Object Outstanding -Sum).Sum | Should -Be $outstanding
        $buf = New-FlynnelGpuResident -Data ([byte[]](0..15))
        try {
            @(Write-FlynnelGpuResident -Resident $buf -Data ([byte[]](9, 9)) -Offset 4 -WhatIf).Count | Should -Be 0
            @(Submit-FlynnelGpuOp -Resident $buf -ResidentOp Add1F32 -WhatIf).Count | Should -Be 0
            @(Remove-FlynnelGpuResident -Resident $buf -WhatIf).Count | Should -Be 0
            (Read-FlynnelGpuResident -Resident $buf) | Should -Be ([byte[]](0..15))
        } finally {
            Remove-FlynnelGpuResident -Resident $buf
        }
    }

    It 'keeps the poller, a wave and a mirror as they were under WhatIf' {
        @(Suspend-FlynnelGpuPoller -WhatIf).Count | Should -Be 0
        (Get-FlynnelGpuPeer).PollerPaused | Should -BeFalse
        $spec = @{
            Roots = 0, 1; IdCapacity = 64; RobCapacity = 64; BarrierDeadlineNs = 50000000
            LongestGenerationSeedNs = 1000000; SliceBudget = 'Unbounded'
        }
        @(New-FlynnelGpuWave @spec -WhatIf).Count | Should -Be 0
        $w = New-FlynnelGpuWave @spec
        try {
            @(Add-FlynnelGpuWaveSegment -Wave $w -Parent 0, 0 -Id 2, 3 -WhatIf).Count | Should -Be 0
            @(Remove-FlynnelGpuWave -Wave $w -WhatIf).Count | Should -Be 0
            (Get-FlynnelGpuWave -Wave $w).Failed | Should -BeFalse
        } finally {
            Remove-FlynnelGpuWave -Wave $w
        }
        @(New-FlynnelGpuMirror -Data (F32Bytes 1, 2) -WhatIf).Count | Should -Be 0
        $m = New-FlynnelGpuMirror -Data (F32Bytes 1, 2)
        try {
            @(Remove-FlynnelGpuMirror -Mirror $m -WhatIf).Count | Should -Be 0
            [BitConverter]::ToSingle((Read-FlynnelGpuMirror -Mirror $m), 0) | Should -Be 1
        } finally {
            Remove-FlynnelGpuMirror -Mirror $m
        }
    }

    It 'gives GEMM, LU and einsum results bit for bit as the CPU reference does' {
        $a = RandomDoubles (8 * 6 * 5) 11
        $b = RandomDoubles (8 * 5 * 7) 12
        $dev = Invoke-FlynnelGpuGemm -A $a -B $b -Batch 8 -M 6 -N 7 -K 5
        $cpu = Invoke-FlynnelGpuGemm -A $a -B $b -Batch 8 -M 6 -N 7 -K 5 -OnCpu
        MaxAbsDiff $dev.Values $cpu.Values | Should -Be 0
        $sq = RandomDoubles (16 * 4 * 4) 13
        $fd = Invoke-FlynnelGpuLu -A $sq -Batch 16 -N 4
        $fc = Invoke-FlynnelGpuLu -A $sq -Batch 16 -N 4 -OnCpu
        MaxAbsDiff $fd.Lu $fc.Lu | Should -Be 0
        $fd.Pivots | Should -Be $fc.Pivots
        $ed = Invoke-FlynnelGpuEinsum -Spec 'ij,jk->ik' -A $a[0..29] -AShape 6, 5 -B $b[0..34] -BShape 5, 7 -Batch 1
        $ec = Invoke-FlynnelGpuEinsum -Spec 'ij,jk->ik' -A $a[0..29] -AShape 6, 5 -B $b[0..34] -BShape 5, 7 -Batch 1 -OnCpu
        MaxAbsDiff $ed.Values $ec.Values | Should -Be 0
    }

    It 'gives eigenvalues and singular values within rounding of the CPU reference' {
        $s = SymmetricBatch 32 8 21
        $ed = Invoke-FlynnelGpuEigen -A $s -Batch 32 -N 8 -Sorted
        $ec = Invoke-FlynnelGpuEigen -A $s -Batch 32 -N 8 -Sorted -OnCpu
        MaxAbsDiff $ed.Values $ec.Values | Should -BeLessThan 1e-10
        $g = RandomDoubles (16 * 8 * 4) 22
        $sd = Invoke-FlynnelGpuSvd -A $g -Batch 16 -M 8 -N 4 -Sorted
        $sc = Invoke-FlynnelGpuSvd -A $g -Batch 16 -M 8 -N 4 -Sorted -OnCpu
        MaxAbsDiff $sd.Sigma $sc.Sigma | Should -BeLessThan 1e-10
    }

    It 'gives an Ozaki GEMM result within its stated error bound' {
        $a = RandomDoubles (32 * 32) 31
        $b = RandomDoubles (32 * 32) 32
        $oz = Invoke-FlynnelGpuGemm -A $a -B $b -Batch 1 -M 32 -N 32 -K 32 -Method Ozaki -ErrorBound
        $ex = Invoke-FlynnelGpuGemm -A $a -B $b -Batch 1 -M 32 -N 32 -K 32 -OnCpu
        $oz.ErrorBound | Should -BeGreaterThan 0
        MaxAbsDiff $oz.Values $ex.Values | Should -BeLessOrEqual $oz.ErrorBound
    }

    It 'shows the lanes on the drive as Get-FlynnelGpuLane writes them' {
        # The leaf contains every row as one object; Get-Content streams them.
        $drive = @(Get-Content 'Flynnel:\peer\lanes')
        $cmd = @(Get-FlynnelGpuLane)
        $drive.Count | Should -Be $cmd.Count
        # Get-Content adds the provider's PSPath, PSDrive and ReadCount
        # notes to what it streams; the row's own columns are what compare.
        for ($i = 0; $i -lt $cmd.Count; $i++) {
            foreach ($p in 'Lane', 'TeamSize', 'Outstanding', 'OldestSeq') {
                $drive[$i].$p | Should -Be $cmd[$i].$p -Because "lane $i's $p"
            }
        }
    }

    It 'refuses a handle from a peer since removed' {
        $buf = New-FlynnelGpuResident -Data ([byte[]](1, 2, 3, 4))
        Remove-FlynnelGpuPeer | Out-Null
        $script:Peer = New-FlynnelGpuPeer -Config (New-FlynnelGpuPeerConfig -Lanes 2)
        $script:Peer.Epoch | Should -BeGreaterThan $buf.Epoch
        { Read-FlynnelGpuResident -Resident $buf } | Should -Throw -ExpectedMessage '*since removed*'
    }

    It 'refuses user ops on a peer that composed none' {
        $script:Peer.UserOps | Should -BeFalse
        { Submit-FlynnelGpuOp -UserOp 100 } | Should -Throw -ExpectedMessage '*composed no user ops*'
        { New-FlynnelGpuRecipe -Op 100 -Bytes 8 -HostScript {} } | Should -Throw -ExpectedMessage '*composed no user ops*'
        { Measure-FlynnelGpuWaveCost } | Should -Throw -ExpectedMessage '*composed no user ops*'
    }

    It 'refuses a lane on a built-in op, and two ops at once' {
        { Submit-FlynnelGpuOp -Op Nop -Lane 1 } | Should -Throw -ExpectedMessage '*Lane goes with UserOp*'
        $buf = New-FlynnelGpuResident -Data (U32Bytes 1, 2)
        { Submit-FlynnelGpuOp -UserOp 100 -Resident $buf -ResidentOp SumU32 } | Should -Throw -ExpectedMessage '*give one*'
        Remove-FlynnelGpuResident -Resident $buf
    }
}

Describe 'user ops, waves and recipes on a composed peer' {
    BeforeAll {
        Remove-FlynnelGpuPeer -WarningAction SilentlyContinue | Out-Null
        $script:Composed = $false
        if ($script:HasCuda) {
            # Thread 0 of the block reads the arguments once. Op 100 squares
            # f64s, op 101 adds two inputs with the second scaled by a param,
            # op 102 fuses what op 100's script rounds, op 103 writes its count
            # and its first argument word to its result, and op 104 runs a
            # segmented wave of one generation a root.
            $source = @'
__shared__ long long recipe_a;
__shared__ long long recipe_b;
__shared__ double recipe_k;

extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload, unsigned team_rank, unsigned team_size)
{
    if (op == 103u) {
        if (team_rank == 0u && threadIdx.x == 0u) {
            unsigned first = *(volatile unsigned*)payload;
            *(volatile unsigned*)(payload + 4u) = count;
            *(volatile unsigned*)(payload + 8u) = first + 1u;
        }
        return 0u;
    }
    if (op == 104u) {
        flw_slice s;
        u32 bad = flw_slice_begin(&s, block, count, team_rank, team_size);
        if (bad != 0u) return bad;
        while (s.running) {
            flw_generation_end(&s);
        }
        return flw_slice_end(&s);
    }
    if (threadIdx.x == 0u) {
        const unsigned inputs = *(volatile unsigned*)payload;
        recipe_a = *(volatile long long*)(payload + 8u);
        recipe_b = inputs > 1u ? *(volatile long long*)(payload + 24u) : 0;
        recipe_k = inputs > 1u ? *(volatile double*)(payload + 40u) : 0.0;
    }
    __syncthreads();
    const unsigned n = count / 8u;
    double* y = (double*)block;
    const double* a = (const double*)(block + recipe_a);
    const double* b = (const double*)(block + recipe_b);
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        if (op == 100u) y[i] = a[i] * a[i];
        else if (op == 101u) y[i] = a[i] + b[i] * recipe_k;
        else y[i] = fma(a[i], a[i], -1.0);
    }
    return 0u;
}
'@
            $config = New-FlynnelGpuPeerConfig -Lanes 2 -VramBlockBytes 65536 -VramBlocks 64 `
                -UserOpsCuda $source -UserOpsNvrtcOption '--fmad=false'
            try {
                $script:ComposedPeer = New-FlynnelGpuPeer -Config $config
                $script:Composed = $true
            } catch {
                if ($_.Exception.Message -notmatch 'this host has none to load') { throw }
            }
        }
        $script:SquareTwin = {
            param($inputs, $params, $output)
            for ($i = 0; $i -lt $output.Length; $i += 8) {
                $v = [BitConverter]::ToDouble($inputs[0], $i)
                [Array]::Copy([BitConverter]::GetBytes($v * $v), 0, $output, $i, 8)
            }
        }
        $script:SumTwin = {
            param($inputs, $params, $output)
            $k = [BitConverter]::ToDouble($params, 0)
            for ($i = 0; $i -lt $output.Length; $i += 8) {
                $a = [BitConverter]::ToDouble($inputs[0], $i)
                $b = [BitConverter]::ToDouble($inputs[1], $i)
                [Array]::Copy([BitConverter]::GetBytes($a + $b * $k), 0, $output, $i, 8)
            }
        }
        function script:Doubles([double[]] $v) {
            $out = [System.Collections.Generic.List[byte]]::new()
            foreach ($x in $v) { $out.AddRange([BitConverter]::GetBytes($x)) }
            , $out.ToArray()
        }
        # Values whose squares round, so a fused and an unfused op part.
        function script:Rounding([int] $n) {
            $v = [double[]]::new($n)
            for ($i = 0; $i -lt $n; $i++) { $v[$i] = 1.0 + ($i + 1) * 1.2345678901234e-7 }
            Doubles $v
        }
        # Waits for the ticket that follows a pin's buffer, when there is one.
        function script:Finish($pin) {
            if ($pin.Count -gt 1) { (Wait-FlynnelGpuOp -Ticket $pin[1]).Status | Should -Be 'Done' }
            $pin | Select-Object -First 1
        }
    }
    AfterAll {
        Remove-FlynnelGpuPeer -WarningAction SilentlyContinue | Out-Null
    }
    BeforeEach {
        if (-not $script:Composed) {
            Set-ItResult -Skipped -Because 'no CUDA driver with NVRTC on this host'
        }
    }

    It 'says on the peer row that it composed user ops' {
        $script:ComposedPeer.UserOps | Should -BeTrue
        (Get-FlynnelGpuPeer).UserOpCompiles | Should -BeGreaterThan 0
    }

    It 'runs a user op on a buffer, on a chosen lane, and reads its result' {
        $buf = New-FlynnelGpuResident -Data (U32Bytes 7, 8)
        $r = Submit-FlynnelGpuOp -UserOp 103 -Resident $buf -Payload (U32Bytes 41) | Wait-FlynnelGpuOp -ResultBytes 20
        $r.Status | Should -Be 'Done'
        [BitConverter]::ToUInt32($r.Result, 12) | Should -Be 8
        [BitConverter]::ToUInt32($r.Result, 16) | Should -Be 42
        $t = Submit-FlynnelGpuOp -UserOp 103 -Resident $buf -Payload (U32Bytes 1) -Lane 1
        $t.Lane | Should -Be 1
        (Wait-FlynnelGpuOp -Ticket $t).Status | Should -Be 'Done'
        Remove-FlynnelGpuResident -Resident $buf
    }

    It 'pins a recipe containing its host script''s bytes, on every call' {
        $source = Rounding 512
        $want = [byte[]]::new($source.Length)
        & $script:SquareTwin @(, $source) ([byte[]]@()) $want
        $x = New-FlynnelGpuResident -Data $source
        (Get-FlynnelGpuRecipe -Op 100).ResidualBytes | Should -BeNullOrEmpty
        foreach ($call in 1..5) {
            $pin = @(New-FlynnelGpuRecipe -Op 100 -Bytes $source.Length -InputBuffer $x -HostScript $script:SquareTwin)
            if ($call -eq 1) { $pin.Count | Should -Be 1 -Because 'an op''s first call waits for its own ticket' }
            $y = Finish $pin
            $y.RecipeOp | Should -Be 100
            $y.Lane | Should -Be $x.Lane
            $y.Bytes | Should -Be $source.Length
            (Read-FlynnelGpuResident -Resident $y) | Should -Be $want
            Remove-FlynnelGpuResident -Resident $y
        }
        $seen = Get-FlynnelGpuRecipe -Op 100 -Bytes $source.Length
        $seen.PSObject.TypeNames | Should -Contain 'Flynnel.GpuRecipe'
        $seen.ResidualBytes | Should -Be 0
        $seen.DeviceGbPerS | Should -BeGreaterThan 0
        $seen.BusGbPerS | Should -BeGreaterThan 0
        $seen.HostGbPerS | Should -BeGreaterThan 0 -Because 'the first call times the host route'
        Remove-FlynnelGpuResident -Resident $x
    }

    It 'gives a recipe its params and every input, in order' {
        $a = Doubles ([double[]](1.5, 2.5, 3.5, 4.5))
        $b = Doubles ([double[]](0.25, 0.5, 0.75, 1.0))
        $k = [BitConverter]::GetBytes([double]3.0)
        $ha = New-FlynnelGpuResident -Data $a
        $hb = New-FlynnelGpuResident -Data $b
        $y = Finish @(New-FlynnelGpuRecipe -Op 101 -Bytes 32 -InputBuffer $ha, $hb -Params $k -HostScript $script:SumTwin)
        (Read-FlynnelGpuResident -Resident $y) | Should -Be (Doubles ([double[]](2.25, 4.0, 5.75, 7.5)))
        (Get-FlynnelGpuRecipe -Op 101).ResidualBytes | Should -Be 0
        Remove-FlynnelGpuResident -Resident $y
        Remove-FlynnelGpuResident -Resident $hb
        Remove-FlynnelGpuResident -Resident $ha
    }

    It 'refuses an op whose bytes differ from its script, until its recipe is removed' {
        $source = Rounding 256
        $x = New-FlynnelGpuResident -Data $source
        $before = (Get-FlynnelGpuPeer).PoolFreeBlocks
        { New-FlynnelGpuRecipe -Op 102 -Bytes $source.Length -InputBuffer $x -HostScript $script:SquareTwin } |
            Should -Throw -ExpectedMessage '*other bytes*'
        (Get-FlynnelGpuRecipe -Op 102).ResidualBytes | Should -BeGreaterThan 0
        (Get-FlynnelGpuPeer).PoolFreeBlocks | Should -Be $before -Because 'the output''s blocks are back'
        { New-FlynnelGpuRecipe -Op 102 -Bytes $source.Length -InputBuffer $x -HostScript $script:SquareTwin } |
            Should -Throw -ExpectedMessage '*other bytes*'
        102 | Remove-FlynnelGpuRecipe
        (102 | Get-FlynnelGpuRecipe).ResidualBytes | Should -BeNullOrEmpty
        Remove-FlynnelGpuResident -Resident $x
    }

    It 'gives the blocks back when a host script throws, and leaves the op unproven' {
        $source = Rounding 64
        $x = New-FlynnelGpuResident -Data $source
        $before = (Get-FlynnelGpuPeer).PoolFreeBlocks
        Remove-FlynnelGpuRecipe -Op 100
        { New-FlynnelGpuRecipe -Op 100 -Bytes $source.Length -InputBuffer $x -HostScript { throw 'the twin failed' } } |
            Should -Throw -ExpectedMessage '*the twin failed*'
        (Get-FlynnelGpuPeer).PoolFreeBlocks | Should -Be $before
        (Get-FlynnelGpuRecipe -Op 100).ResidualBytes | Should -BeNullOrEmpty
        Remove-FlynnelGpuResident -Resident $x
    }

    It 'lets a host script use the peer while the call waits on it' {
        $source = Rounding 64
        $x = New-FlynnelGpuResident -Data $source
        Remove-FlynnelGpuRecipe -Op 100
        $twin = {
            param($inputs, $params, $output)
            (Get-FlynnelGpuPeer).Running | Should -BeTrue
            & $script:SquareTwin $inputs $params $output
        }
        $y = Finish @(New-FlynnelGpuRecipe -Op 100 -Bytes $source.Length -InputBuffer $x -HostScript $twin)
        Remove-FlynnelGpuResident -Resident $y
        Remove-FlynnelGpuResident -Resident $x
    }

    It 'runs a wave slice through a user op and measures what waves cost' {
        $w = New-FlynnelGpuWave -Roots 0, 1 -IdCapacity 16 -BarrierDeadlineNs 100000000 -LongestGenerationSeedNs 1000000
        $r = $w | Submit-FlynnelGpuWave -Op 104 | Wait-FlynnelGpuOp -TimeoutMs 30000
        $r.Status | Should -Be 'Done'
        (Get-FlynnelGpuWave -Wave $w).Failed | Should -BeFalse
        Remove-FlynnelGpuWave -Wave $w
        $costs = Measure-FlynnelGpuWaveCost
        $costs.PSObject.TypeNames | Should -Contain 'Flynnel.GpuWaveCosts'
        $costs.Width | Should -BeGreaterThan 0
        (Get-FlynnelGpuWaveCost).Width | Should -Be $costs.Width
    }

    It 'refuses wave calibration while a ticket is outstanding' {
        $t = Submit-FlynnelGpuOp -Op Nop
        { Measure-FlynnelGpuWaveCost } | Should -Throw -ExpectedMessage '*outstanding*'
        Wait-FlynnelGpuOp -Ticket $t | Out-Null
    }
}

Describe 'wide kernels on a running peer' {
    BeforeAll {
        $script:Addk = @'
extern "C" __global__ void addk(float* p, unsigned n, unsigned k) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        p[i] += (float)k;
    }
}
'@
        # The same kernel as PTX, written by NVRTC 13.3 for sm_75.
        $script:AddkPtx = @'
.version 9.3
.target sm_75
.address_size 64

.visible .entry addk(
	.param .u64 addk_param_0,
	.param .u32 addk_param_1,
	.param .u32 addk_param_2
)
{
	.reg .pred 	%p<3>;
	.reg .f32 	%f<4>;
	.reg .b32 	%r<12>;
	.reg .b64 	%rd<5>;

	ld.param.u64 	%rd2, [addk_param_0];
	ld.param.u32 	%r6, [addk_param_1];
	ld.param.u32 	%r7, [addk_param_2];
	mov.u32 	%r1, %ntid.x;
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r9, %tid.x;
	mad.lo.s32 	%r11, %r8, %r1, %r9;
	setp.ge.u32 	%p1, %r11, %r6;
	@%p1 bra 	$L__BB0_3;

	cvt.rn.f32.u32 	%f1, %r7;
	mov.u32 	%r10, %nctaid.x;
	mul.lo.s32 	%r3, %r10, %r1;
	cvta.to.global.u64 	%rd1, %rd2;

$L__BB0_2:
	mul.wide.u32 	%rd3, %r11, 4;
	add.s64 	%rd4, %rd1, %rd3;
	ld.global.f32 	%f2, [%rd4];
	add.f32 	%f3, %f2, %f1;
	st.global.f32 	[%rd4], %f3;
	add.s32 	%r11, %r11, %r3;
	setp.lt.u32 	%p2, %r11, %r6;
	@%p2 bra 	$L__BB0_2;

$L__BB0_3:
	ret;

}
'@
        function Floats([int]$Count, [single]$Value) {
            $bytes = New-Object byte[] ($Count * 4)
            $one = [BitConverter]::GetBytes($Value)
            for ($i = 0; $i -lt $Count; $i++) { [Array]::Copy($one, 0, $bytes, $i * 4, 4) }
            , $bytes
        }
        function Get-FloatsNot([byte[]]$Bytes, [single]$Value) {
            for ($i = 0; $i -lt $Bytes.Length; $i += 4) {
                $v = [BitConverter]::ToSingle($Bytes, $i)
                if ($v -ne $Value) { "float $($i / 4) is $v" }
            }
        }
        if ($script:HasCuda) {
            Remove-FlynnelGpuPeer -WarningAction SilentlyContinue | Out-Null
            $script:Peer = New-FlynnelGpuPeer -Config (New-FlynnelGpuPeerConfig -Lanes 2)
        }
    }
    AfterAll {
        Remove-FlynnelGpuPeer -WarningAction SilentlyContinue | Out-Null
    }
    BeforeEach {
        if (-not $script:HasCuda) {
            Set-ItResult -Skipped -Because 'no loadable CUDA driver on this host'
        }
    }

    It 'loads PTX and runs it across a grid over a resident buffer' {
        $k = New-FlynnelGpuWideKernel -Entry addk -Ptx $script:AddkPtx
        $k | Should -BeOfType 'Flynnel.GpuWideKernel'
        $k.Entry | Should -Be 'addk'
        $buf = New-FlynnelGpuResident -Data (Floats 1024 1.0)
        $launch = Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 1024, 4 -BlockThreads 256
        $launch | Should -BeOfType 'Flynnel.GpuWideLaunch'
        $launch.Kernel | Should -Be $k.Id
        $launch.GridBlocks | Should -Be 4
        $launch.BlockThreads | Should -Be 256
        $launch.Waited | Should -BeTrue
        @(Get-FloatsNot (Read-FlynnelGpuResident -Resident $buf) 5.0) | Should -BeNullOrEmpty
        $k | Remove-FlynnelGpuWideKernel
        Remove-FlynnelGpuResident -Resident $buf
    }

    It 'compiles CUDA C with NVRTC where the host has it' {
        try {
            $k = New-FlynnelGpuWideKernel -Entry addk -Cuda $script:Addk
        } catch {
            if ($_.Exception.Message -notmatch 'this host has none to load') { throw }
            Set-ItResult -Skipped -Because 'this host has no NVRTC to load'
            return
        }
        $buf = New-FlynnelGpuResident -Data (Floats 300 2.0)
        $launch = $k | Invoke-FlynnelGpuWideKernel -Buffer $buf -Scalar 300, 3 -BlockThreads 128 -GridBlocks 2
        $launch.GridBlocks | Should -Be 2
        @(Get-FloatsNot (Read-FlynnelGpuResident -Resident $buf) 5.0) | Should -BeNullOrEmpty
        Remove-FlynnelGpuWideKernel -Kernel $k
        Remove-FlynnelGpuResident -Resident $buf
    }

    It 'queues launches in order under -NoWait, and a wait or a bulk read follows them' {
        $k = New-FlynnelGpuWideKernel -Entry addk -Ptx $script:AddkPtx
        $buf = New-FlynnelGpuResident -Data (Floats 4096 0.0)
        for ($i = 0; $i -lt 10; $i++) {
            (Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 4096, 1 -BlockThreads 256 -NoWait).Waited | Should -BeFalse
        }
        Wait-FlynnelGpuWideKernel
        @(Get-FloatsNot (Read-FlynnelGpuResident -Resident $buf) 10.0) | Should -BeNullOrEmpty
        for ($i = 0; $i -lt 5; $i++) {
            Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 4096, 1 -BlockThreads 256 -NoWait | Out-Null
        }
        @(Get-FloatsNot (Read-FlynnelGpuResident -Resident $buf) 15.0) | Should -BeNullOrEmpty
        Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 4096, 1 -BlockThreads 256 -NoWait | Out-Null
        Remove-FlynnelGpuResident -Resident $buf
        Remove-FlynnelGpuWideKernel -Kernel $k
    }

    It 'clamps the block to 1024 threads and sizes the grid from the first scalar' {
        $k = New-FlynnelGpuWideKernel -Entry addk -Ptx $script:AddkPtx
        $buf = New-FlynnelGpuResident -Data (Floats 5000 0.0)
        $launch = Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 5000, 2 -BlockThreads 4096
        $launch.BlockThreads | Should -Be 1024
        $launch.GridBlocks | Should -Be 5
        @(Get-FloatsNot (Read-FlynnelGpuResident -Resident $buf) 2.0) | Should -BeNullOrEmpty
        Remove-FlynnelGpuResident -Resident $buf
        Remove-FlynnelGpuWideKernel -Kernel $k
    }

    It 'refuses what it cannot launch, and changes nothing under -WhatIf' {
        { New-FlynnelGpuWideKernel -Entry absent -Ptx $script:AddkPtx } | Should -Throw -ExpectedMessage '*absent*'
        { New-FlynnelGpuWideKernel -Entry nope -Cuda 'this is not CUDA' } | Should -Throw
        @(New-FlynnelGpuWideKernel -Entry addk -Ptx $script:AddkPtx -WhatIf).Count | Should -Be 0
        $k = New-FlynnelGpuWideKernel -Entry addk -Ptx $script:AddkPtx
        $buf = New-FlynnelGpuResident -Data (Floats 64 0.0)
        { Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -BlockThreads 64 } | Should -Throw -ExpectedMessage '*no -Scalar*'
        { Invoke-FlynnelGpuWideKernel -Kernel ([Flynnel.GpuWideKernel]::new()) -Buffer $buf -Scalar 64 -BlockThreads 64 } |
            Should -Throw -ExpectedMessage '*peer since removed*'
        Remove-FlynnelGpuWideKernel -Kernel $k -WhatIf
        (Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 64, 1 -BlockThreads 64).Waited | Should -BeTrue
        Remove-FlynnelGpuWideKernel -Kernel $k
        { Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 64, 1 -BlockThreads 64 } |
            Should -Throw -ExpectedMessage '*not held by the running peer*'
        { Remove-FlynnelGpuWideKernel -Kernel $k } | Should -Throw -ExpectedMessage '*not held by the running peer*'
        Remove-FlynnelGpuResident -Resident $buf
        { Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 64 -BlockThreads 64 } | Should -Throw
    }

    It 'runs as a job' {
        $k = New-FlynnelGpuWideKernel -Entry addk -Ptx $script:AddkPtx
        $buf = New-FlynnelGpuResident -Data (Floats 256 0.0)
        $job = Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 256, 7 -BlockThreads 256 -AsJob
        $null = Wait-Job $job
        $job.State | Should -Be 'Completed'
        (Receive-Job $job -Wait -AutoRemoveJob).Waited | Should -BeTrue
        @(Get-FloatsNot (Read-FlynnelGpuResident -Resident $buf) 7.0) | Should -BeNullOrEmpty
        Remove-FlynnelGpuResident -Resident $buf
        Remove-FlynnelGpuWideKernel -Kernel $k
    }
}
