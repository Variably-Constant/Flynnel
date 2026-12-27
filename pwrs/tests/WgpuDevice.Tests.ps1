# A wgpu device a script opens, and the buffers, kernels and launches on it.
#
# The suites run on the host's software adapter when it lists one, which is WARP
# on Windows, and on a discrete GPU beside it where there is one. WARP takes one
# device at a time, so every object a test makes is disposed after it, and each
# block opens its devices afresh.

BeforeAll {
    . (Join-Path $PSScriptRoot 'Common.ps1')
    Import-FlynnelModule

    $script:Adapters = @(Get-FlynnelWgpuAdapter)
    $script:Software = @($script:Adapters | Where-Object DeviceType -eq 'Cpu' | Select-Object -First 1)
    $script:Discrete = @($script:Adapters | Where-Object DeviceType -eq 'DiscreteGpu' | Select-Object -First 1)
    $script:Chosen = @($script:Software) + @($script:Discrete)
    $script:NoDevice = 'this host lists neither a software adapter nor a discrete GPU for wgpu'
    Write-Host ("WGPU_SUITE adapters={0} chosen={1}" -f $script:Adapters.Count,
        (($script:Chosen | ForEach-Object { "$($_.Name)/$($_.Api)" }) -join '; '))

    # What a test made, disposed after it whether or not it passed.
    $script:Held = [System.Collections.ArrayList]::new()
    function Hold {
        param([Parameter(Mandatory, ValueFromPipeline)]$Object)
        process {
            [void]$script:Held.Add($Object)
            $Object
        }
    }
    function Release-Held {
        foreach ($object in $script:Held) { $object.Dispose() }
        $script:Held.Clear()
    }

    function Open-Chosen {
        @($script:Chosen | ForEach-Object { New-FlynnelWgpuDevice -DeviceId $_.DeviceId })
    }

    function ConvertTo-WordBytes {
        param([uint32[]]$Words)
        $out = New-Object byte[] ($Words.Count * 4)
        [Buffer]::BlockCopy($Words, 0, $out, 0, $out.Length)
        , $out
    }
    function ConvertFrom-WordBytes {
        param([byte[]]$Bytes)
        $out = New-Object uint32[] ($Bytes.Length / 4)
        [Buffer]::BlockCopy($Bytes, 0, $out, 0, $Bytes.Length)
        $out
    }

    # The HASH kernel's arithmetic on the CPU.
    function Get-CpuHash {
        param([uint32[]]$Words, [int]$Rounds)
        $mask = [uint64]4294967295
        foreach ($word in $Words) {
            $x = [uint64]$word
            for ($r = 0; $r -lt $Rounds; $r++) {
                $x = ($x * [uint64]1664525 + [uint64]1013904223) -band $mask
                $x = $x -bxor ($x -shr 16)
            }
            [uint32]$x
        }
    }

    $script:Hash = @'
struct Args { n: u32, rounds: u32 }
var<immediate> args: Args;
@group(0) @binding(0) var<storage, read_write> words: array<u32>;

@compute @workgroup_size(64)
fn hash(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= args.n) { return; }
    var x = words[id.x];
    for (var r = 0u; r < args.rounds; r = r + 1u) {
        x = x * 1664525u + 1013904223u;
        x = x ^ (x >> 16u);
    }
    words[id.x] = x;
}
'@

    $script:Mark = @'
@group(0) @binding(0) var<storage, read_write> words: array<u32>;

@compute @workgroup_size(4)
fn mark(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&words)) { words[id.x] = id.x + 1u; }
}
'@

    $script:Copy = @'
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> dest: array<u32>;

@compute @workgroup_size(32)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&dest)) { dest[id.x] = source[id.x] + 1u; }
}
'@

    # This WGSL's SPIR-V, written by naga:
    #   @group(0) @binding(0) var<storage, read_write> words: array<u32>;
    #   @compute @workgroup_size(4)
    #   fn bump(@builtin(global_invocation_id) id: vec3<u32>) {
    #       if (id.x < arrayLength(&words)) { words[id.x] = words[id.x] + 1u; }
    #   }
    $script:BumpSpirV = [Convert]::FromBase64String('AwIjBwAAAQAcAAAAIgAAAAAAAAARAAIAAQAAAAoACwBTUFZfS0hSX3N0b3JhZ2VfYnVmZmVyX3N0b3JhZ2VfY2xhc3MAAAAACwAGAAEAAABHTFNMLnN0ZC40NTAAAAAADgADAAAAAAABAAAADwAGAAUAAAANAAAAYnVtcAAAAAAKAAAAEAAGAA0AAAARAAAABAAAAAEAAAABAAAARwAEAAQAAAAGAAAABAAAAEcABAAGAAAAIgAAAAAAAABHAAQABgAAACEAAAAAAAAARwADAAcAAAACAAAASAAFAAcAAAAAAAAAIwAAAAAAAABHAAQACgAAAAsAAAAcAAAAEwACAAIAAAAVAAQAAwAAACAAAAAAAAAAHQADAAQAAAADAAAAFwAEAAUAAAADAAAAAwAAAB4AAwAHAAAABAAAACAABAAIAAAADAAAAAcAAAA7AAQACAAAAAYAAAAMAAAAIAAEAAsAAAABAAAABQAAADsABAALAAAACgAAAAEAAAAhAAMADgAAAAIAAAAgAAQADwAAAAwAAAAEAAAAKwAEAAMAAAAQAAAAAAAAACsABAADAAAAEgAAAAEAAAAUAAIAFgAAACAABAAcAAAADAAAAAMAAAA2AAUAAgAAAA0AAAAAAAAADgAAAPgAAgAJAAAAPQAEAAUAAAAMAAAACgAAAEEABQAPAAAAEQAAAAYAAAAQAAAA+QACABMAAAD4AAIAEwAAAFEABQADAAAAFAAAAAwAAAAAAAAARAAFAAMAAAAVAAAABgAAAAAAAACwAAUAFgAAABcAAAAUAAAAFQAAAPcAAwAYAAAAAAAAAPoABAAXAAAAGQAAABoAAAD4AAIAGQAAAFEABQADAAAAGwAAAAwAAAAAAAAAUQAFAAMAAAAdAAAADAAAAAAAAABBAAUAHAAAAB4AAAARAAAAHQAAAD0ABAADAAAAHwAAAB4AAACAAAUAAwAAACAAAAAfAAAAEgAAAEEABQAcAAAAIQAAABEAAAAbAAAAPgADACEAAAAgAAAA/QABAPgAAgAaAAAA/QABAPgAAgAYAAAA/QABADgAAQA=')
}

Describe 'the types this family exports' {
    It 'shapes each type the way its cmdlet documents' {
        foreach ($type in 'Flynnel.WgpuDevice', 'Flynnel.WgpuLimit', 'Flynnel.WgpuBuffer',
                          'Flynnel.WgpuKernelBinding', 'Flynnel.WgpuKernel', 'Flynnel.WgpuLaunch') {
            @(Get-FlynnelTypeProperty -TypeName $type).Count |
                Should -BeGreaterThan 0 -Because "$type must carry something"
        }
    }

    It 'names the two submit modes' {
        [enum]::GetNames([Flynnel.WgpuSubmitMode]) | Should -Be @('Inline', 'Thread')
    }
}

Describe 'refusals with no device open' {
    It 'refuses an adapter the host does not list, and gives the reason in the error and with -Verbose' {
        { New-FlynnelWgpuDevice -DeviceId 99999 } | Should -Throw -ErrorId 'FlynnelWgpu*'
        { New-FlynnelWgpuDevice -DeviceId 99999 } |
            Should -Throw -ExpectedMessage 'opening wgpu adapter 99999: adapter 99999: the process lists * adapters (*'
        $said = @(try { New-FlynnelWgpuDevice -DeviceId 99999 -Verbose 4>&1 } catch { $_ })
        ($said | Out-String) | Should -Match 'adapter 99999: the process lists \d+ adapters'
    }

    It 'opens nothing under -WhatIf' {
        @(New-FlynnelWgpuDevice -DeviceId 99999 -WhatIf).Count | Should -Be 0
    }
}

Describe 'a device and what it reports' {
    BeforeAll { $script:Devices = Open-Chosen }
    AfterAll { foreach ($d in $script:Devices) { $d.Dispose() } }
    AfterEach { Release-Held }

    It 'reads as the adapter it opened, with what opening it measured' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $d | Should -BeOfType 'Flynnel.WgpuDevice'
            $adapter = Get-FlynnelWgpuAdapter -DeviceId $d.DeviceId
            $d.Name | Should -Be $adapter.Name
            $d.Api | Should -Be $adapter.Api
            $d.DeviceType | Should -Be $adapter.DeviceType
            $d.Vendor | Should -Be $adapter.Vendor
            $d.Device | Should -Be $adapter.Device
            $d.SimtWidth | Should -BeGreaterThan 0
            $d.MaxThreadsInFlight | Should -BeGreaterThan 0
            $d.LaunchLatencyNs | Should -BeGreaterThan 0
            $d.H2dBandwidthBytesPerSec | Should -BeGreaterThan 0
            $d.MeasuredSubmitNs | Should -BeGreaterThan 0
            $d.MeasuredHopNs | Should -BeGreaterThan 0
        }
    }

    It 'lists every limit by name, and takes a wildcard or a plain name' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $limits = @(Get-FlynnelWgpuLimit -Device $d)
            $limits.Count | Should -BeGreaterThan 20
            $limits[0] | Should -BeOfType 'Flynnel.WgpuLimit'
            $limits[0].DeviceId | Should -Be $d.DeviceId
            ($limits | Where-Object Name -eq 'MaxBindGroups').Value | Should -BeGreaterThan 0
            $compute = @($d | Get-FlynnelWgpuLimit -Name 'MaxCompute*')
            $compute.Count | Should -BeGreaterThan 1
            @($compute | Where-Object Name -notlike 'MaxCompute*').Count | Should -Be 0
            @(Get-FlynnelWgpuLimit -Device $d -Name 'maxbindgroups').Count | Should -Be 1
            @(Get-FlynnelWgpuLimit -Device $d -Name 'NoSuchLimit*').Count | Should -Be 0
            { Get-FlynnelWgpuLimit -Device $d -Name 'NoSuchLimit' } | Should -Throw -ErrorId 'FlynnelNoWgpuLimit*'
            { Get-FlynnelWgpuLimit -Device $d -Name '[' } | Should -Throw
            @(Get-FlynnelWgpuLimit -Device $d -First 2).Count | Should -Be 2
        }
    }

    It 'sets how launches reach the queue, and -WhatIf leaves it' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $opened = $d.SubmitMode()
            Set-FlynnelWgpuDevice -Device $d -SubmitMode Inline
            $d.SubmitMode() | Should -Be ([Flynnel.WgpuSubmitMode]::Inline)
            Set-FlynnelWgpuDevice -Device $d -SubmitMode Thread -WhatIf
            $d.SubmitMode() | Should -Be ([Flynnel.WgpuSubmitMode]::Inline)
            $same = $d | Set-FlynnelWgpuDevice -SubmitMode Thread -PassThru
            [object]::ReferenceEquals($same, $d) -or $same.Equals($d) | Should -BeTrue
            $d.SubmitMode() | Should -Be ([Flynnel.WgpuSubmitMode]::Thread)
            Set-FlynnelWgpuDevice $d $opened
        }
    }

    It 'registers under its id, and takes the registration back' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $row = { Get-FlynnelBackend -Kind Wgpu -DeviceId $d.DeviceId }
            $d.Registered() | Should -BeFalse
            (& $row).Registered | Should -BeFalse
            Register-FlynnelWgpuDevice -Device $d -WhatIf
            $d.Registered() | Should -BeFalse

            Register-FlynnelWgpuDevice -Device $d
            $d.Registered() | Should -BeTrue
            $registered = & $row
            $registered.Registered | Should -BeTrue
            $registered.CapabilitiesKnown | Should -BeTrue
            $registered.LaunchLatencyNs | Should -Be $d.LaunchLatencyNs

            Unregister-FlynnelWgpuDevice -Device $d -WhatIf
            $d.Registered() | Should -BeTrue
            $same = $d | Unregister-FlynnelWgpuDevice -PassThru
            $same.DeviceId | Should -Be $d.DeviceId
            $d.Registered() | Should -BeFalse
            (& $row).Registered | Should -BeFalse

            Unregister-FlynnelWgpuDevice -Device $d -WarningVariable said 3>$null
            ($said | Out-String) | Should -Match 'not the backend registered'

            $same = $d | Register-FlynnelWgpuDevice -PassThru
            $same.DeviceId | Should -Be $d.DeviceId
            $d.Registered() | Should -BeTrue
            Unregister-FlynnelWgpuDevice -Device $d
        }
    }

    It 'takes every parameter a pipeline can give it' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $d | Wait-FlynnelWgpuDevice
            $buffer = $d | New-FlynnelWgpuBuffer -Bytes 16 | Hold
            $buffer.Bytes | Should -Be 16
            @($buffer | Read-FlynnelWgpuBuffer).Count | Should -Be 1
            $kernel = $d | New-FlynnelWgpuKernel -Name mark -Wgsl $script:Mark | Hold
            $launch = $kernel | Invoke-FlynnelWgpuKernel -Binding @{ words = $buffer } -Invocations 4
            $launch.Kernel | Should -Be 'mark'
        }
    }
}

Describe 'buffers' {
    BeforeAll { $script:Devices = Open-Chosen }
    AfterAll { foreach ($d in $script:Devices) { $d.Dispose() } }
    AfterEach { Release-Held }

    It 'reads back what was written, whole and in part' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $words = [uint32[]](1..16)
            $bytes = ConvertTo-WordBytes $words
            $buffer = New-FlynnelWgpuBuffer -Device $d -Bytes 64 | Hold
            $buffer | Should -BeOfType 'Flynnel.WgpuBuffer'
            $buffer.DeviceId | Should -Be $d.DeviceId
            $buffer.Bytes | Should -Be 64
            $buffer.Indirect | Should -BeFalse

            Write-FlynnelWgpuBuffer -Buffer $buffer -Data $bytes
            $whole = Read-FlynnelWgpuBuffer -Buffer $buffer
            $whole.GetType() | Should -Be ([byte[]])
            ConvertFrom-WordBytes $whole | Should -Be $words

            Write-FlynnelWgpuBuffer -Buffer $buffer -Data (ConvertTo-WordBytes ([uint32[]](100, 101))) -Offset 8
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $buffer -Offset 4 -Length 12) |
                Should -Be ([uint32[]](2, 100, 101))
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $buffer -Offset 56) |
                Should -Be ([uint32[]](15, 16))

            Write-FlynnelWgpuBuffer -Buffer $buffer -Data (ConvertTo-WordBytes ([uint32[]](7))) -WhatIf
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $buffer -Length 4) | Should -Be 1
        }
    }

    It 'copies numbers unchanged and returns them as the type -As names' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $numbers = [float[]](1.5, 2.5, 300)
            $buffer = New-FlynnelWgpuBuffer -Device $d -Data $numbers | Hold
            $buffer.Bytes | Should -Be 12
            $back = Read-FlynnelWgpuBuffer -Buffer $buffer -As Single
            $back.GetType() | Should -Be ([float[]])
            $back | Should -Be $numbers

            Write-FlynnelWgpuBuffer -Buffer $buffer -Data ([int[]](-1, 70000)) -Offset 4
            $integers = Read-FlynnelWgpuBuffer -Buffer $buffer -As Int32 -Offset 4
            $integers | Should -Be @(-1, 70000)
            $first = Read-FlynnelWgpuBuffer -Buffer $buffer -As ([Flynnel.NumberType]::Single) -Length 4
            $first.Count | Should -Be 1
            $first[0] | Should -Be 1.5
            { Read-FlynnelWgpuBuffer -Buffer $buffer -As Double } | Should -Throw -ExpectedMessage '*12 bytes*8 bytes*'
        }
    }

    It 'takes the bytes a function returns, and refuses an untyped array of other numbers' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $buffer = New-FlynnelWgpuBuffer -Device $d -Bytes 16 | Hold
            $unrolled = & { [byte[]](1, 2, 3, 4) }
            $unrolled.GetType() | Should -Be ([object[]])
            Write-FlynnelWgpuBuffer -Buffer $buffer -Data $unrolled
            $back = Read-FlynnelWgpuBuffer -Buffer $buffer -Length 4
            $back.GetType() | Should -Be ([byte[]])
            $back | Should -Be @(1, 2, 3, 4)
            { Write-FlynnelWgpuBuffer -Buffer $buffer -Data (1, 2, 3, 4) } |
                Should -Throw -ExpectedMessage '*-Data takes an array of numbers of one type*'
            { New-FlynnelWgpuBuffer -Device $d -Data (1.5, 2.5) } | Should -Throw -ExpectedMessage '*System.Object*'
        }
    }

    It 'refuses a size, an offset or a length the device cannot take' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            { New-FlynnelWgpuBuffer -Device $d -Bytes 0 } | Should -Throw
            { New-FlynnelWgpuBuffer -Device $d -Bytes 3 } | Should -Throw -ErrorId 'FlynnelWgpu*'
            { New-FlynnelWgpuBuffer -Device $d -Bytes 3 } | Should -Throw -ExpectedMessage '*multiple of 4*'
            $buffer = New-FlynnelWgpuBuffer -Device $d -Bytes 16 | Hold
            { Write-FlynnelWgpuBuffer -Buffer $buffer -Data (New-Object byte[] 20) } | Should -Throw -ErrorId 'FlynnelWgpu*'
            { Write-FlynnelWgpuBuffer -Buffer $buffer -Data (New-Object byte[] 4) -Offset 2 } | Should -Throw -ErrorId 'FlynnelWgpu*'
            { Read-FlynnelWgpuBuffer -Buffer $buffer -Length 20 } | Should -Throw -ErrorId 'FlynnelWgpu*'
            { Read-FlynnelWgpuBuffer -Buffer $buffer -Offset 20 } | Should -Throw -ErrorId 'FlynnelWgpu*'
        }
    }

    It 'allocates nothing under -WhatIf, and is gone once disposed' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            @(New-FlynnelWgpuBuffer -Device $d -Bytes 16 -WhatIf).Count | Should -Be 0
            $buffer = New-FlynnelWgpuBuffer -Device $d -Bytes 16
            $buffer.Dispose()
            { Read-FlynnelWgpuBuffer -Buffer $buffer } | Should -Throw
        }
    }
}

Describe 'kernels' {
    BeforeAll { $script:Devices = Open-Chosen }
    AfterAll { foreach ($d in $script:Devices) { $d.Dispose() } }
    AfterEach { Release-Held }

    It 'reads what the kernel declares' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $kernel = New-FlynnelWgpuKernel -Device $d -Name copy -Wgsl $script:Copy | Hold
            $kernel | Should -BeOfType 'Flynnel.WgpuKernel'
            $kernel.DeviceId | Should -Be $d.DeviceId
            $kernel.Name | Should -Be 'copy'
            $kernel.WorkgroupSize | Should -Be @(32, 1, 1)
            $kernel.Bindings.Count | Should -Be 2
            $kernel.Bindings[0] | Should -BeOfType 'Flynnel.WgpuKernelBinding'
            $kernel.Bindings[0].Name | Should -Be 'source'
            $kernel.Bindings[0].Group | Should -Be 0
            $kernel.Bindings[0].Binding | Should -Be 0
            $kernel.Bindings[0].Writable | Should -BeFalse
            $kernel.Bindings[0].Uniform | Should -BeFalse
            $kernel.Bindings[0].MinBytes | Should -Be 4
            $kernel.Bindings[1].Name | Should -Be 'dest'
            $kernel.Bindings[1].Binding | Should -Be 1
            $kernel.Bindings[1].Writable | Should -BeTrue
        }
    }

    It 'compiles SPIR-V and gives what its WGSL gives' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $kernel = New-FlynnelWgpuKernel -Device $d -Name bump -SpirV $script:BumpSpirV | Hold
            $kernel.WorkgroupSize | Should -Be @(4, 1, 1)
            $kernel.Bindings.Count | Should -Be 1
            $words = [uint32[]](10, 20, 30, 40, 50, 60, 70, 80)
            $buffer = New-FlynnelWgpuBuffer -Device $d -Bytes 32 | Hold
            Write-FlynnelWgpuBuffer -Buffer $buffer -Data (ConvertTo-WordBytes $words)
            Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ '0:0' = $buffer } -Invocations 8 | Out-Null
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $buffer) |
                Should -Be ([uint32[]](11, 21, 31, 41, 51, 61, 71, 81))
        }
    }

    It 'refuses source that does not compile, naming what was wrong' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            { New-FlynnelWgpuKernel -Device $d -Name broken -Wgsl '@compute fn broken( {' } |
                Should -Throw -ErrorId 'FlynnelWgpu*'
            { New-FlynnelWgpuKernel -Device $d -Name other -Wgsl $script:Mark } |
                Should -Throw -ExpectedMessage '*no compute entry point named*other*'
            { New-FlynnelWgpuKernel -Device $d -Name bump -SpirV ([byte[]](3, 2, 35, 7, 0, 0, 0, 0)) } |
                Should -Throw -ExpectedMessage '*SPIR-V does not parse*'
        }
    }

    It 'compiles nothing under -WhatIf' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            @(New-FlynnelWgpuKernel -Device $d -Name mark -Wgsl $script:Mark -WhatIf).Count | Should -Be 0
        }
    }
}

Describe 'launches' {
    BeforeAll {
        $script:Devices = Open-Chosen
        $script:Kernels = @{}
        foreach ($d in $script:Devices) {
            $script:Kernels[$d.DeviceId] = @{
                Hash = New-FlynnelWgpuKernel -Device $d -Name hash -Wgsl $script:Hash
                Mark = New-FlynnelWgpuKernel -Device $d -Name mark -Wgsl $script:Mark
                Copy = New-FlynnelWgpuKernel -Device $d -Name copy -Wgsl $script:Copy
            }
        }
    }
    AfterAll {
        foreach ($set in $script:Kernels.Values) { foreach ($k in $set.Values) { $k.Dispose() } }
        foreach ($d in $script:Devices) { $d.Dispose() }
    }
    AfterEach { Release-Held }

    It 'gives the bits the CPU gives, by name with immediates' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $seeds = [uint32[]](0..127 | ForEach-Object { [uint32](($_ * 7919 + 1) % 65536) })
            $buffer = New-FlynnelWgpuBuffer -Device $d -Bytes 512 | Hold
            Write-FlynnelWgpuBuffer -Buffer $buffer -Data (ConvertTo-WordBytes $seeds)
            $launch = Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Hash `
                -Binding @{ words = $buffer } -Invocations 128 -Immediates (ConvertTo-WordBytes ([uint32[]](128, 5)))
            $launch | Should -BeOfType 'Flynnel.WgpuLaunch'
            $launch.DeviceId | Should -Be $d.DeviceId
            $launch.Kernel | Should -Be 'hash'
            $launch.Workgroups | Should -Be @(2, 1, 1)
            $launch.Waited | Should -BeTrue
            $launch.DeviceNs | Should -BeNullOrEmpty
            $expected = [uint32[]]@(Get-CpuHash -Words $seeds -Rounds 5)
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $buffer) | Should -Be $expected
        }
    }

    It 'gives the same bits by position, with buffers and immediates in order' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $seeds = [uint32[]](0..63 | ForEach-Object { [uint32]($_ * 31 + 3) })
            $buffer = New-FlynnelWgpuBuffer -Device $d -Bytes 256 | Hold
            Write-FlynnelWgpuBuffer -Buffer $buffer -Data (ConvertTo-WordBytes $seeds)
            $launch = $script:Kernels[$d.DeviceId].Hash |
                Invoke-FlynnelWgpuKernel -Count 64 -Arguments $buffer, ([uint32]64), ([uint32]3)
            $launch.Workgroups | Should -Be @(1, 1, 1)
            $expected = [uint32[]]@(Get-CpuHash -Words $seeds -Rounds 3)
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $buffer) | Should -Be $expected

            $bytes = ConvertTo-WordBytes ([uint32[]](5, 6, 7, 8))
            $to = New-FlynnelWgpuBuffer -Device $d -Bytes 16 | Hold
            Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Copy -Count 4 -Arguments $bytes, $to | Out-Null
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $to) | Should -Be ([uint32[]](6, 7, 8, 9))

            { Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Mark -Count 4 -Arguments 'text' } |
                Should -Throw -ExpectedMessage '*-Arguments`[0`] is a System.String*'
            { Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Mark -Count 4 } |
                Should -Throw -ExpectedMessage '*binds 1 buffers*'
        }
    }

    It 'sizes a launch by workgroups, by invocations and from a buffer' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $kernel = $script:Kernels[$d.DeviceId].Mark
            $marked = {
                param([int]$Count)
                [uint32[]]@(1..16 | ForEach-Object { if ($_ -le $Count) { [uint32]$_ } else { [uint32]0 } })
            }
            $fresh = { $b = New-FlynnelWgpuBuffer -Device $d -Bytes 64 | Hold; Write-FlynnelWgpuBuffer -Buffer $b -Data (New-Object byte[] 64); $b }

            $b = & $fresh
            $launch = Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $b } -Workgroups 2
            $launch.Workgroups | Should -Be @(2, 1, 1)
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $b) | Should -Be (& $marked 8)

            $b = & $fresh
            $launch = Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $b } -Workgroups 1, 2, 1
            $launch.Workgroups | Should -Be @(1, 2, 1)
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $b) | Should -Be (& $marked 4)

            $b = & $fresh
            $launch = Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $b } -Invocations 9
            $launch.Workgroups | Should -Be @(3, 1, 1)
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $b) | Should -Be (& $marked 12)

            $b = & $fresh
            $counts = New-FlynnelWgpuBuffer -Device $d -Bytes 32 -Indirect | Hold
            $counts.Indirect | Should -BeTrue
            Write-FlynnelWgpuBuffer -Buffer $counts -Data (ConvertTo-WordBytes ([uint32[]](0, 0, 0, 0, 2, 1, 1, 0)))
            $launch = Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $b } -IndirectBuffer $counts -IndirectOffset 16
            $launch.Workgroups | Should -Be @(0, 0, 0)
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $b) | Should -Be (& $marked 8)

            { Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $b } -Workgroups 1, 1, 1, 1 } |
                Should -Throw -ExpectedMessage '*one to three numbers*'
            { Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $b } -IndirectBuffer $b } |
                Should -Throw -ExpectedMessage '*indirect*'
        }
    }

    It 'binds part of a buffer, and bytes copied for the launch' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $align = [uint64](Get-FlynnelWgpuLimit -Device $d -Name MinStorageBufferOffsetAlignment).Value
            $bytes = [uint64]($align + 32)
            $b = New-FlynnelWgpuBuffer -Device $d -Bytes $bytes | Hold
            Write-FlynnelWgpuBuffer -Buffer $b -Data (New-Object byte[] $bytes)
            Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Mark `
                -Binding @{ words = @{ Buffer = $b; Offset = $align; Size = 16 } } -Invocations 32 | Out-Null
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $b -Offset $align -Length 32) |
                Should -Be ([uint32[]](1, 2, 3, 4, 0, 0, 0, 0))

            $b2 = New-FlynnelWgpuBuffer -Device $d -Bytes 16 | Hold
            Write-FlynnelWgpuBuffer -Buffer $b2 -Data (New-Object byte[] 16)
            Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Mark `
                -Binding ([ordered]@{ words = [ordered]@{ Buffer = $b2; Size = 8 } }) -Invocations 4 | Out-Null
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $b2) | Should -Be ([uint32[]](1, 2, 0, 0))

            $to = New-FlynnelWgpuBuffer -Device $d -Bytes 16 | Hold
            Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Copy `
                -Binding @{ source = (ConvertTo-WordBytes ([uint32[]](1, 2, 3, 4))); dest = $to } -Invocations 4 | Out-Null
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $to) | Should -Be ([uint32[]](2, 3, 4, 5))
        }
    }

    It 'names what is wrong with a binding' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $kernel = $script:Kernels[$d.DeviceId].Copy
            $b = New-FlynnelWgpuBuffer -Device $d -Bytes 16 | Hold
            { Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ dest = $b } -Invocations 4 } |
                Should -Throw -ExpectedMessage '*no resource was given for source*'
            { Invoke-FlynnelWgpuKernel -Kernel $kernel -Invocations 4 } |
                Should -Throw -ExpectedMessage '*no resource was given*'
            { Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ source = $b; dest = $b; other = $b } -Invocations 4 } |
                Should -Throw -ExpectedMessage '*no binding named other*'
            { Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ source = $null; dest = $b } -Invocations 4 } |
                Should -Throw -ExpectedMessage "*-Binding 'source' is `$null*"
            { Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ source = @{ Offset = 0 }; dest = $b } -Invocations 4 } |
                Should -Throw -ExpectedMessage "*-Binding 'source' is a table*"
            { Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ source = 'text'; dest = $b } -Invocations 4 } |
                Should -Throw -ExpectedMessage "*-Binding 'source' is a System.String*"
            $gone = New-FlynnelWgpuBuffer -Device $d -Bytes 16
            $gone.Dispose()
            { Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ source = $gone; dest = $b } -Invocations 4 } | Should -Throw
        }
    }

    It 'refuses another device''s buffer, naming the binding' {
        if ($script:Devices.Count -lt 2) {
            Set-ItResult -Skipped -Because 'this host has one device to open, and the refusal takes two'
            return
        }
        $first, $second = $script:Devices[0], $script:Devices[1]
        $other = New-FlynnelWgpuBuffer -Device $second -Bytes 16 | Hold
        $otherCounts = New-FlynnelWgpuBuffer -Device $second -Bytes 16 -Indirect | Hold
        $mine = New-FlynnelWgpuBuffer -Device $first -Bytes 16 | Hold
        $kernel = $script:Kernels[$first.DeviceId].Mark
        { Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $other } -Invocations 4 } |
            Should -Throw -ExpectedMessage "*-Binding 'words' is a buffer of another device*"
        { Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $mine } -IndirectBuffer $otherCounts } |
            Should -Throw -ExpectedMessage '*-IndirectBuffer is a buffer of another device*'
        { Invoke-FlynnelWgpuKernel -Kernel $kernel -Count 4 -Arguments $other } |
            Should -Throw -ExpectedMessage '*-Arguments`[0`] is a buffer of another device*'
    }

    It 'returns before the work finishes under -NoWait, and a wait covers it in either mode' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $opened = $d.SubmitMode()
            foreach ($mode in 'Inline', 'Thread') {
                Set-FlynnelWgpuDevice -Device $d -SubmitMode $mode
                $seeds = [uint32[]](0..63 | ForEach-Object { [uint32]($_ + 11) })
                $b = New-FlynnelWgpuBuffer -Device $d -Bytes 256 | Hold
                Write-FlynnelWgpuBuffer -Buffer $b -Data (ConvertTo-WordBytes $seeds)
                $kernel = $script:Kernels[$d.DeviceId].Hash
                $named = Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $b } -Invocations 64 `
                    -Immediates (ConvertTo-WordBytes ([uint32[]](64, 2))) -NoWait
                $named.Waited | Should -BeFalse
                $named.Workgroups | Should -Be @(1, 1, 1)
                $positional = Invoke-FlynnelWgpuKernel -Kernel $kernel -Count 64 -Arguments $b, ([uint32]64), ([uint32]2) -NoWait
                $positional.Waited | Should -BeFalse
                Wait-FlynnelWgpuDevice -Device $d
                $expected = [uint32[]]@(Get-CpuHash -Words $seeds -Rounds 4)
                ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $b) | Should -Be $expected
            }
            Set-FlynnelWgpuDevice -Device $d -SubmitMode $opened
        }
    }

    It 'measures the device''s time when asked, where the device can' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $b = New-FlynnelWgpuBuffer -Device $d -Bytes 64 | Hold
            $launch = Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Mark -Binding @{ words = $b } -Invocations 16 -Timed
            if ($null -ne $launch.DeviceNs) { $launch.DeviceNs | Should -BeGreaterOrEqual 0 }
            { Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Mark -Binding @{ words = $b } -Invocations 16 -Timed -NoWait } |
                Should -Throw -ExpectedMessage '*-Timed cannot take -NoWait*'
        }
    }

    It 'runs as a job' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $b = New-FlynnelWgpuBuffer -Device $d -Bytes 64 | Hold
            Write-FlynnelWgpuBuffer -Buffer $b -Data (New-Object byte[] 64)
            $job = Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Mark -Binding @{ words = $b } -Invocations 16 -AsJob
            $null = Wait-Job $job
            $job.State | Should -Be 'Completed'
            $launch = Receive-Job $job -Wait -AutoRemoveJob
            $launch.Kernel | Should -Be 'mark'
            $launch.Waited | Should -BeTrue
            ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $b) | Should -Be ([uint32[]](1..16))

            $job = Invoke-FlynnelWgpuKernel -Kernel $script:Kernels[$d.DeviceId].Mark -Count 16 -Arguments $b -AsJob
            $null = Wait-Job $job
            (Receive-Job $job -Wait -AutoRemoveJob).Workgroups | Should -Be @(4, 1, 1)
        }
    }
}

Describe 'what holds a device open' {
    AfterEach { Release-Held }

    It 'keeps it open for a buffer or a kernel after the device object goes, and closes with the last' {
        if ($script:Software.Count -eq 0) {
            Set-ItResult -Skipped -Because 'this host lists no software adapter, whose one device at a time shows when a device has closed'
            return
        }
        $id = $script:Software[0].DeviceId
        $warpLike = $script:Software[0].Name -match 'Basic Render'
        $device = $script:Software[0] | New-FlynnelWgpuDevice | Hold
        $buffer = New-FlynnelWgpuBuffer -Device $device -Bytes 16 | Hold
        $kernel = New-FlynnelWgpuKernel -Device $device -Name mark -Wgsl $script:Mark | Hold
        $device.Dispose()
        { New-FlynnelWgpuBuffer -Device $device -Bytes 16 } | Should -Throw

        Write-FlynnelWgpuBuffer -Buffer $buffer -Data (New-Object byte[] 16)
        Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $buffer } -Invocations 4 | Out-Null
        ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $buffer) | Should -Be ([uint32[]](1, 2, 3, 4))

        if ($warpLike) {
            { New-FlynnelWgpuDevice -DeviceId $id } | Should -Throw -ErrorId 'FlynnelWgpu*'
        }
        $buffer.Dispose()
        if ($warpLike) {
            { New-FlynnelWgpuDevice -DeviceId $id } | Should -Throw -ErrorId 'FlynnelWgpu*'
        }
        $kernel.Dispose()
        $again = New-FlynnelWgpuDevice -DeviceId $id | Hold
        $again.DeviceId | Should -Be $id
    }

    It 'takes the registration back when the device object goes' {
        if (-not $script:Chosen) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        $id = $script:Chosen[0].DeviceId
        $device = New-FlynnelWgpuDevice -DeviceId $id | Register-FlynnelWgpuDevice -PassThru | Hold
        (Get-FlynnelBackend -Kind Wgpu -DeviceId $id).Registered | Should -BeTrue
        $device.Dispose()
        (Get-FlynnelBackend -Kind Wgpu -DeviceId $id).Registered | Should -BeFalse
    }
}

Describe 'accelerator operations a script registers' {
    BeforeAll {
        $null = Use-FlynnelFreshCalibrationDirectory
        $script:Devices = Open-Chosen
        $script:OpName = { param([string]$What) "suite.wgpu.$PID.$What" }
    }
    AfterAll { foreach ($d in $script:Devices) { $d.Dispose() } }
    AfterEach { Release-Held }

    It 'registers under a name, refuses the name twice, and unregisters' {
        $name = & $script:OpName 'named'
        $op = Register-FlynnelAccelOp -Name $name -BytesPerItem 4 -CpuScript {} | Hold
        $op | Should -BeOfType 'Flynnel.UserAccelOp'
        $op.Name | Should -Be $name
        $op.BytesPerItem | Should -Be 4
        $listed = @(Get-FlynnelAccelOp -Name $name)
        $listed.Count | Should -Be 1
        $listed[0].HasBinding | Should -BeFalse
        { Register-FlynnelAccelOp -Name $name -BytesPerItem 4 -CpuScript {} } | Should -Throw -ExpectedMessage '*registered already*'
        @(Register-FlynnelAccelOp -Name "$name.whatif" -BytesPerItem 4 -CpuScript {} -WhatIf).Count | Should -Be 0
        @(Get-FlynnelAccelOp -Name "$name.whatif").Count | Should -Be 0
        Unregister-FlynnelAccelOp -Op $op -WhatIf
        @(Get-FlynnelAccelOp -Name $name).Count | Should -Be 1
        $op | Unregister-FlynnelAccelOp
        @(Get-FlynnelAccelOp -Name $name).Count | Should -Be 0
        Unregister-FlynnelAccelOp -Op $op -WarningVariable said 3>$null
        ($said | Out-String) | Should -Match 'unregistered already'
    }

    It 'runs the script on the CPU with the count and the CPU arguments when no kernel is bound' {
        $state = @{ Count = 0; Second = $null }
        $op = Register-FlynnelAccelOp (& $script:OpName 'cpu') 4 {
            param($count, $arguments)
            $arguments[0].Count = $count
            $arguments[0].Second = $arguments[1]
        } | Hold
        $row = $op | Invoke-FlynnelUserAccelOp -Count 7 -CpuArguments $state, 'second'
        $row | Should -BeOfType 'Flynnel.AccelDispatch'
        $row.Name | Should -Be $op.Name
        $row.Placement | Should -Be ([Flynnel.Placement]::Cpu)
        $row.RoutedToBackend | Should -BeFalse
        $row.Backend | Should -Be ([Flynnel.BackendKind]::Cpu)
        $row.CpuNs | Should -BeGreaterThan 0
        $row.BackendNs | Should -BeNullOrEmpty
        $state.Count | Should -Be 7
        $state.Second | Should -Be 'second'
    }

    It 'raises the script''s error after writing its row' {
        $op = Register-FlynnelAccelOp (& $script:OpName 'throws') 4 { throw 'the CPU side failed' } | Hold
        $rows = [System.Collections.ArrayList]::new()
        $raised = $null
        try {
            Invoke-FlynnelUserAccelOp -Op $op -Count 1 | ForEach-Object { [void]$rows.Add($_) }
        } catch {
            $raised = $_
        }
        $rows.Count | Should -Be 1
        $raised | Should -Not -BeNullOrEmpty
        $raised.Exception.Message | Should -Match 'the CPU side failed'
    }

    It 'binds a kernel on a registered device, races a cold bucket, and either side leaves the same words' {
        if (-not $script:Devices) { Set-ItResult -Skipped -Because $script:NoDevice; return }
        foreach ($d in $script:Devices) {
            $name = & $script:OpName "hash.$($d.DeviceId)"
            $cpu = {
                param($count, $arguments)
                $state = $arguments[0]
                $state.Words = [uint32[]]@(Get-CpuHash -Words $state.Seeds -Rounds 4)
            }
            $op = Register-FlynnelAccelOp -Name $name -BytesPerItem 4 -CpuScript $cpu | Hold
            $kernel = New-FlynnelWgpuKernel -Device $d -Name hash -Wgsl $script:Hash | Hold
            { Set-FlynnelAccelKernel -Name $name -WgpuKernel $kernel } |
                Should -Throw -ExpectedMessage '*not the backend registered under its id*'
            Register-FlynnelWgpuDevice -Device $d
            try {
                Set-FlynnelAccelKernel -Name $name -WgpuKernel $kernel -WhatIf
                (Get-FlynnelAccelOp -Name $name).HasBinding | Should -BeFalse
                $op | Set-FlynnelAccelKernel -WgpuKernel $kernel
                $bound = Get-FlynnelAccelOp -Name $name
                $bound.HasBinding | Should -BeTrue
                $bound.BoundKinds | Should -Contain ([Flynnel.BackendKind]::Wgpu)
                $seeds = [uint32[]](0..63 | ForEach-Object { [uint32]($_ * 17 + 5) })
                $expected = [uint32[]]@(Get-CpuHash -Words $seeds -Rounds 4)
                $placements = @()
                for ($call = 0; $call -lt 6; $call++) {
                    $state = @{ Seeds = $seeds; Words = $null }
                    $words = New-FlynnelWgpuBuffer -Device $d -Bytes 256 | Hold
                    Write-FlynnelWgpuBuffer -Buffer $words -Data (ConvertTo-WordBytes $seeds)
                    $row = Invoke-FlynnelUserAccelOp -Op $op -Count 64 -Arguments $words, ([uint32]64), ([uint32]4) -CpuArguments $state
                    $placements += $row.Placement.ToString()
                    $row.FellBack | Should -BeFalse -Because "$($row.FallbackError)"
                    $row.RoutedToBackend | Should -BeTrue
                    $row.Backend | Should -Be ([Flynnel.BackendKind]::Wgpu)
                    $row.DeviceId | Should -Be $d.DeviceId
                    if ($row.Placement -ne [Flynnel.Placement]::Cpu) {
                        ConvertFrom-WordBytes (Read-FlynnelWgpuBuffer -Buffer $words) | Should -Be $expected
                    }
                    if ($row.Placement -ne [Flynnel.Placement]::Backend) {
                        $state.Words | Should -Be $expected
                    }
                }
                $placements[0] | Should -Be 'Race' -Because ($placements -join ', ')

                $text = & $script:OpName "text.$($d.DeviceId)"
                $byText = Register-FlynnelAccelOp -Name $text -BytesPerItem 4 -CpuScript $cpu | Hold
                Set-FlynnelAccelKernel -Name $text -Kind Wgpu -DeviceId $d.DeviceId -Entry hash -Text $script:Hash
                $bytes = & $script:OpName "bytes.$($d.DeviceId)"
                $byBytes = Register-FlynnelAccelOp -Name $bytes -BytesPerItem 4 -CpuScript $cpu | Hold
                Set-FlynnelAccelKernel -Name $bytes -Kind Wgpu -DeviceId $d.DeviceId -Entry hash -Bytes ([Text.Encoding]::UTF8.GetBytes($script:Hash))
                foreach ($each in $byText, $byBytes) {
                    $state = @{ Seeds = $seeds; Words = $null }
                    $words = New-FlynnelWgpuBuffer -Device $d -Bytes 256 | Hold
                    Write-FlynnelWgpuBuffer -Buffer $words -Data (ConvertTo-WordBytes $seeds)
                    $row = Invoke-FlynnelUserAccelOp -Op $each -Count 64 -Arguments $words, ([uint32]64), ([uint32]4) -CpuArguments $state
                    $row.RoutedToBackend | Should -BeTrue
                    $row.FellBack | Should -BeFalse -Because "$($row.FallbackError)"
                }
            } finally {
                Unregister-FlynnelWgpuDevice -Device $d
            }
            { Set-FlynnelAccelKernel -Name $name -Kind Wgpu -DeviceId $d.DeviceId -Entry hash -Text $script:Hash } |
                Should -Throw -ExpectedMessage '*unavailable*'
        }
    }

    It 'refuses an operation nobody registered' {
        { Set-FlynnelAccelKernel -Name (& $script:OpName 'absent') -Kind Wgpu -Entry hash -Text $script:Hash } |
            Should -Throw -ErrorId 'FlynnelUnknownAccelOp*'
    }
}
