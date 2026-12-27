# WebAssembly functions a script calls once, for every number of an array, and
# in a copy of their module with a memory of its own.

BeforeAll {
    . (Join-Path $PSScriptRoot 'Common.ps1')
    Import-FlynnelModule

    # A module that exports its memory and these functions:
    #   add     (i32, i32) -> i32
    #   divide  (i32, i32) -> i32, which fails for a division by zero
    #   square  (i64) -> i64
    #   half    (f64) -> f64
    #   both    (i64, f32) -> (i64, f32), which returns its arguments
    #   scale   (i32 at, i32 count, f64 factor), which multiplies the f64
    #           numbers from byte `at` by the factor
    #   wide    () -> v128
    $script:Module = [Convert]::FromBase64String((@'
AGFzbQEAAAABIgZgAn9/AX9gAX4BfmABfAF8YAJ+fQJ+fWADf398AGAAAXsDCAcAAAECAwQFBQMB
AAEHPwgGbWVtb3J5AgADYWRkAAAGZGl2aWRlAAEGc3F1YXJlAAIEaGFsZgADBGJvdGgABAVzY2Fs
ZQAFBHdpZGUABgpvBwcAIAAgAWoLBwAgACABbQsHACAAIAB+Cw4AIABEAAAAAAAA4D+iCwYAIAAg
AQsqAAJAA0AgAUUNASAAIAArAwAgAqI5AwAgAEEIaiEAIAFBAWshAQwACwsLFAD9DAEAAAAAAAAA
AgAAAAAAAAAL
'@ -replace '\s'))
    $script:File = Join-Path $TestDrive 'surface.wasm'
    [System.IO.File]::WriteAllBytes($script:File, $script:Module)

    $script:Wasm = New-FlynnelWasmBackend
    function New-Kernel {
        param([string]$Name)
        New-FlynnelWasmKernel -Backend $script:Wasm -Name $Name -Module $script:Module
    }
    $script:Add = New-Kernel add
    $script:Square = New-Kernel square
    $script:Half = New-Kernel half
    $script:Divide = New-Kernel divide
    $script:Both = New-Kernel both
    $script:Scale = New-Kernel scale
}

AfterAll {
    foreach ($object in $script:Add, $script:Square, $script:Half, $script:Divide, $script:Both, $script:Scale, $script:Wasm) {
        $object.Dispose()
    }
}

Describe 'a WebAssembly backend' {
    It 'starts with its id, and starts nothing under -WhatIf' {
        $backend = New-FlynnelWasmBackend -DeviceId 7
        try {
            $backend.DeviceId | Should -Be 7
            $backend.MaxThreadsInFlight | Should -BeGreaterThan 0
            $backend.Registered() | Should -BeFalse
        }
        finally { $backend.Dispose() }
        @(New-FlynnelWasmBackend -WhatIf).Count | Should -Be 0
    }

    It 'is in the registry from its registration to its removal' {
        $backend = New-FlynnelWasmBackend -DeviceId 7
        try {
            Register-FlynnelWasmBackend -Backend $backend -WhatIf
            $backend.Registered() | Should -BeFalse
            ($backend | Register-FlynnelWasmBackend -PassThru).DeviceId | Should -Be 7
            $backend.Registered() | Should -BeTrue
            $row = Get-FlynnelBackend | Where-Object { $_.Kind -eq 'Wasm' -and $_.DeviceId -eq 7 }
            $row.Registered | Should -BeTrue

            Unregister-FlynnelWasmBackend -Backend $backend -WhatIf
            $backend.Registered() | Should -BeTrue
            $backend | Unregister-FlynnelWasmBackend
            $backend.Registered() | Should -BeFalse
            Unregister-FlynnelWasmBackend -Backend $backend -PassThru -WarningVariable said | Should -Not -BeNullOrEmpty
            "$said" | Should -BeLike '*nothing changed*'
        }
        finally { $backend.Dispose() }
    }

    It 'leaves the registry when it is disposed' {
        $backend = New-FlynnelWasmBackend -DeviceId 7 | Register-FlynnelWasmBackend -PassThru
        $backend.Dispose()
        Get-FlynnelBackend | Where-Object { $_.Kind -eq 'Wasm' -and $_.DeviceId -eq 7 } | Should -BeNullOrEmpty
    }

    It 'compiles a kernel for an accelerator operation once it is registered' {
        $name = "wasm.test.$PID"
        $backend = New-FlynnelWasmBackend -DeviceId 7 | Register-FlynnelWasmBackend -PassThru
        $op = Register-FlynnelAccelOp -Name $name -BytesPerItem 4 -CpuScript {}
        try {
            Set-FlynnelAccelKernel -Name $name -Kind Wasm -DeviceId 7 -Entry add -Bytes $script:Module
            { Set-FlynnelAccelKernel -Name $name -Kind Wasm -DeviceId 7 -Entry missing -Bytes $script:Module } |
                Should -Throw -ExpectedMessage '*missing*'
        }
        finally {
            $op.Dispose()
            $backend.Dispose()
        }
    }
}

Describe 'a WebAssembly kernel' {
    It 'comes from a file or from bytes, and shows the types of its function' {
        $fromFile = New-FlynnelWasmKernel -Backend $script:Wasm -Name both -Path $script:File
        try {
            $fromFile.Name | Should -BeExactly 'both'
            $fromFile.Parameters | Should -Be ([Flynnel.WasmType]::I64, [Flynnel.WasmType]::F32)
            $fromFile.Results -join ' ' | Should -BeExactly 'I64 F32'
        }
        finally { $fromFile.Dispose() }
        $script:Scale.Parameters -join ' ' | Should -BeExactly 'I32 I32 F64'
        @($script:Scale.Results).Count | Should -Be 0
    }

    It 'resolves its file from the folder of the session, and takes a piped backend' {
        Push-Location $TestDrive
        try { $kernel = $script:Wasm | New-FlynnelWasmKernel -Name add -Path surface.wasm }
        finally { Pop-Location }
        try { Invoke-FlynnelWasmKernel -Kernel $kernel -Arguments 1, 2 | Should -Be 3 }
        finally { $kernel.Dispose() }
    }

    It 'compiles nothing under -WhatIf' {
        @(New-FlynnelWasmKernel -Backend $script:Wasm -Name add -Module $script:Module -WhatIf).Count | Should -Be 0
    }

    It 'gives the reason for a module or a function it cannot use' {
        $missing = Join-Path $TestDrive 'missing.wasm'
        { New-FlynnelWasmKernel -Backend $script:Wasm -Name add -Path $missing } |
            Should -Throw -ExpectedMessage '*missing.wasm could not be read*'
        { New-Kernel absent } | Should -Throw -ExpectedMessage '*absent*not found*'
        { New-Kernel wide } | Should -Throw -ExpectedMessage '*compiling the WebAssembly function wide*'
        { New-FlynnelWasmKernel -Backend $script:Wasm -Name add -Module ([byte[]](1, 2, 3)) } |
            Should -Throw -ExpectedMessage '*compile failed*'
    }
}

Describe 'one call of a WebAssembly function' {
    It 'writes what the function returns, in the type it returns' {
        $sum = Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments 3, 4
        $sum | Should -Be 7
        $sum | Should -BeOfType [int]
        $square = Invoke-FlynnelWasmKernel -Kernel $script:Square -Arguments 2147483648
        $square | Should -Be 4611686018427387904
        $square | Should -BeOfType [long]
        $half = Invoke-FlynnelWasmKernel $script:Half 5
        $half | Should -Be 2.5
        $half | Should -BeOfType [double]
        $first, $second = Invoke-FlynnelWasmKernel -Kernel $script:Both -Arguments -9, 0.5
        $first | Should -Be -9
        $first | Should -BeOfType [long]
        $second | Should -Be 0.5
        $second | Should -BeOfType [float]
        Invoke-FlynnelWasmKernel -Kernel $script:Scale -Arguments 0, 0, 1 | Should -BeNullOrEmpty
    }

    It 'takes a number of any type that fits the parameter' {
        foreach ($three in [byte]3, [sbyte]3, [int16]3, [uint16]3, [uint32]3, [long]3, [uint64]3, [float]3, 3.0) {
            Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments $three, 4 |
                Should -Be 7 -Because "3 is given as a $($three.GetType())"
        }
        Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments $true, 4 | Should -Be 5
        Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments 3d, 4 | Should -Be 7
    }

    It 'takes a number as text, as PowerShell passes a negative one' {
        Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments -9, 4 | Should -Be -5
        Invoke-FlynnelWasmKernel -Kernel $script:Half -Arguments '5' | Should -Be 2.5
        # A double cannot hold these two numbers.
        $first, $rest = Invoke-FlynnelWasmKernel -Kernel $script:Both -Arguments '9007199254740993', 0
        $first | Should -Be 9007199254740993
        $first, $rest = Invoke-FlynnelWasmKernel -Kernel $script:Both -Arguments '18446744073709551615', 0 -Unsigned
        $first | Should -Be ([uint64]::MaxValue)
    }

    It 'returns integers as unsigned with -Unsigned' {
        Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments ([uint32]::MaxValue), 0 | Should -Be -1
        $unsigned = Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments -1, 0 -Unsigned
        $unsigned | Should -Be 4294967295
        $unsigned | Should -BeOfType [uint32]
        $long = Invoke-FlynnelWasmKernel -Kernel $script:Both -Arguments -1, 0 -Unsigned | Select-Object -First 1
        $long | Should -Be ([uint64]::MaxValue)
        $long | Should -BeOfType [uint64]
    }

    It 'refuses arguments that do not fit the function' {
        { Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments 1, 2.5 } |
            Should -Throw -ExpectedMessage '-Arguments?1?: 2.5 does not fit into an i32'
        { Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments 1, '2.5' } |
            Should -Throw -ExpectedMessage '-Arguments?1?: 2.5 does not fit into an i32'
        { Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments 1, 'two' } |
            Should -Throw -ExpectedMessage "-Arguments?1?: 'two' is not a number*"
        { Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments 1, $null } |
            Should -Throw -ExpectedMessage '-Arguments?1? is $null'
        { Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments 1 } |
            Should -Throw -ExpectedMessage 'the function add takes 2 arguments, and was given 1.'
        { Invoke-FlynnelWasmKernel -Kernel $script:Square -Arguments (1..5) } |
            Should -Throw -ExpectedMessage 'the function square takes 1 argument, and was given 5.*-InputObject'
        { Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments 1, (1..5) } |
            Should -Throw -ExpectedMessage '-Arguments?1? is an array*-InputObject'
    }

    It 'gives the reason a function failed' {
        { Invoke-FlynnelWasmKernel -Kernel $script:Divide -Arguments 1, 0 } |
            Should -Throw -ExpectedMessage '*calling the WebAssembly function divide*divide by zero*'
    }
}

Describe 'a call for each number of an array' {
    It 'writes the results as one array in the order of the numbers' {
        $squares = Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject (1..20000)
        $squares.GetType() | Should -Be ([long[]])
        $squares.Count | Should -Be 20000
        $wrong = @(foreach ($i in 0..19999) { if ($squares[$i] -ne [long]($i + 1) * ($i + 1)) { $i } })
        $wrong.Count | Should -Be 0
    }

    It 'takes typed arrays, lists and untyped arrays' {
        $expected = '1 4 6.25'
        $list = [System.Collections.Generic.List[double]]::new()
        $list.AddRange([double[]](2, 8, 12.5))
        $old = [System.Collections.ArrayList]@(2.0, 8.0, 12.5)
        foreach ($numbers in $list, $old, [float[]](2, 8, 12.5), (2, 8, 12.5), ('2', 8, 12.5d), [decimal[]](2, 8, 12.5)) {
            $halves = Invoke-FlynnelWasmKernel -Kernel $script:Half -InputObject $numbers
            $halves -join ' ' | Should -BeExactly $expected -Because "the numbers are a $($numbers.GetType())"
        }
        foreach ($type in [byte[]], [sbyte[]], [int16[]], [uint16[]], [int[]], [uint32[]], [long[]], [uint64[]], [float[]], [double[]]) {
            $numbers = (3, 5) -as $type
            (Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject $numbers) -join ' ' |
                Should -BeExactly '9 25' -Because "the numbers are a $type"
        }
    }

    It 'takes a list of arrays, one for each of the first parameters' {
        $sums = Invoke-FlynnelWasmKernel -Kernel $script:Add -InputObject (1..3), ([long[]](10, 20, 30))
        $sums -join ' ' | Should -BeExactly '11 22 33'
        $sums.GetType() | Should -Be ([int[]])
        (Invoke-FlynnelWasmKernel -Kernel $script:Add -InputObject 5, (1..3)) -join ' ' | Should -BeExactly '6 7 8'
    }

    It 'takes from -Arguments what is the same in every call' {
        (Invoke-FlynnelWasmKernel -Kernel $script:Add -InputObject (1..3) -Arguments 10) -join ' ' |
            Should -BeExactly '11 12 13'
    }

    It 'takes a piped array in one step, and a piped number as one call' {
        $squares = , [long[]](1..4) | Invoke-FlynnelWasmKernel -Kernel $script:Square
        $squares.GetType() | Should -Be ([long[]])
        $squares -join ' ' | Should -BeExactly '1 4 9 16'
        $squares = 1..4 | Invoke-FlynnelWasmKernel -Kernel $script:Square
        $squares[3] | Should -BeOfType [long]
        $squares -join ' ' | Should -BeExactly '1 4 9 16'
        (1..3 | Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments 10) -join ' ' | Should -BeExactly '11 12 13'
        (Invoke-FlynnelWasmKernel -Kernel $script:Both -InputObject 3 -Arguments 0.5) -join ' ' | Should -BeExactly '3 0.5'
    }

    It 'returns an empty array for an empty one' {
        $none = Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject @()
        $none.GetType() | Should -Be ([long[]])
        $none.Count | Should -Be 0
    }

    It 'returns unsigned integers with -Unsigned' {
        $unsigned = Invoke-FlynnelWasmKernel -Kernel $script:Add -InputObject (-2, -1) -Arguments 0 -Unsigned
        $unsigned.GetType() | Should -Be ([uint32[]])
        $unsigned -join ' ' | Should -BeExactly '4294967294 4294967295'
    }

    It 'runs under a plan, and names the plan with -Verbose' {
        $plan = New-FlynnelPlan -KOuter 8 -BatchSize 1000 -PerItemNs 50000
        $said = Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject (1..1000) -Plan $plan -Verbose 4>&1
        "$($said | Where-Object { $_ -is [System.Management.Automation.VerboseRecord] })" |
            Should -BeLike '*Invoke-FlynnelWasmKernel: 1000 items, k_outer 8*'
        $squares = Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject (1..1000) -Plan $plan
        $squares[999] | Should -Be 1000000
    }

    It 'runs as a job, for one call and for many' {
        $job = Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject (1..1000) -AsJob
        try { ($job | Wait-Job | Receive-Job)[999] | Should -Be 1000000 }
        finally { Remove-Job $job -Force }
        $job = Invoke-FlynnelWasmKernel -Kernel $script:Add -Arguments 3, 4 -AsJob
        try { $job | Wait-Job | Receive-Job | Should -Be 7 }
        finally { Remove-Job $job -Force }
    }

    It 'writes the stop in place of its results when its plan is in the background' {
        # The second runspace keeps a foreground dispatch on the pool until it ends.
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
            (Get-FlynnelPool).ForegroundWaiting | Should -BeTrue
            $plan = New-FlynnelPlan -KOuter 8 -BatchSize 1000 | Update-FlynnelPlan -Background
            $squares = Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject (1..1000) -Plan $plan `
                -ErrorAction SilentlyContinue -ErrorVariable stops
            $stops.Count | Should -Be 1
            $stops[0].FullyQualifiedErrorId | Should -BeLike 'FlynnelBackgroundStopped*'
            $squares | Should -BeNullOrEmpty
        }
        finally {
            $null = $holder.EndInvoke($handle)
            $holder.Dispose()
        }
    }

    It 'ends the script of a background scope when the flag of the scope is raised' {
        $flag = [Flynnel.StopFlag]::new()
        $flag.Raise()
        $out = Invoke-FlynnelBackgroundScope -Until $flag {
            Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject (1..1000)
        } -ErrorAction SilentlyContinue -ErrorVariable stops
        $stops[0].FullyQualifiedErrorId | Should -BeLike 'FlynnelBackgroundStopped*'
        $out | Should -BeNullOrEmpty
    }

    It 'names the first call that failed' {
        $divisors = [int[]](, 1 * 1000)
        $divisors[400] = 0
        $divisors[700] = 0
        { Invoke-FlynnelWasmKernel -Kernel $script:Divide -InputObject (1..1000), $divisors } |
            Should -Throw -ExpectedMessage '*call 400:*divide by zero*'
    }

    It 'refuses arrays that do not fit the function' {
        { Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject ([double[]](1, 2.5)) } |
            Should -Throw -ExpectedMessage '-InputObject: 2.5, the number at position 1, does not fit into an i64'
        { Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject (1, 2.5) } |
            Should -Throw -ExpectedMessage '-InputObject?1?: 2.5 does not fit into an i64'
        { Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject (1, $null) } |
            Should -Throw -ExpectedMessage '-InputObject?1? is $null'
        { Invoke-FlynnelWasmKernel -Kernel $script:Square -InputObject (1, 2, (3, 4)) } |
            Should -Throw -ExpectedMessage '-InputObject?2? is an array inside an array'
        { Invoke-FlynnelWasmKernel -Kernel $script:Add -InputObject (1..3), (1.5, 2.5, 3.5) } |
            Should -Throw -ExpectedMessage '-InputObject?1?: 1.5, the number at position 0*'
        { Invoke-FlynnelWasmKernel -Kernel $script:Add -InputObject (1..3), (1..4) } |
            Should -Throw -ExpectedMessage '*different lengths*'
        { Invoke-FlynnelWasmKernel -Kernel $script:Add -InputObject (1..3) } |
            Should -Throw -ExpectedMessage 'the function add takes 2 arguments, and was given 1.'
        { Invoke-FlynnelWasmKernel -Kernel $script:Add -InputObject (1..3) -Arguments (, (1..3)) } |
            Should -Throw -ExpectedMessage '-Arguments?0? is an array*'
        { Invoke-FlynnelWasmKernel -Kernel $script:Both -InputObject (1..3) -Arguments 1 } |
            Should -Throw -ExpectedMessage '*returns (i64, f32)*needs one number*'
    }
}

Describe 'a copy of a WebAssembly module' {
    It 'passes an array through its memory' {
        $numbers = [double[]](1..1000)
        $copy = New-FlynnelWasmInstance -Kernel $script:Scale
        try {
            $copy.Kernel | Should -BeExactly 'scale'
            $copy.MemoryBytes() | Should -Be 65536
            Write-FlynnelWasmInstance -Instance $copy -Data $numbers -Offset 16
            Invoke-FlynnelWasmInstance -Instance $copy -Arguments 16, 1000, 2.5 | Should -BeNullOrEmpty
            $scaled = Read-FlynnelWasmInstance -Instance $copy -As Double -Offset 16 -Length 8000
            $scaled.GetType() | Should -Be ([double[]])
            $scaled.Count | Should -Be 1000
            $scaled[0] | Should -Be 2.5
            $scaled[999] | Should -Be 2500
        }
        finally { $copy.Dispose() }
    }

    It 'has a memory that no other copy uses, and is piped' {
        $copies = @($script:Scale, $script:Scale | New-FlynnelWasmInstance)
        try {
            Write-FlynnelWasmInstance -Instance $copies[0] -Data ([int[]](7))
            $firsts = $copies | Read-FlynnelWasmInstance -As Int32 -Length 4
            $firsts[0][0], $firsts[1][0] -join ' ' | Should -BeExactly '7 0'
            ($copies | Invoke-FlynnelWasmInstance -Name add -Arguments 1, 2) -join ' ' | Should -BeExactly '3 3'
        }
        finally { foreach ($copy in $copies) { $copy.Dispose() } }
    }

    It 'reads the rest of the memory without -Length' {
        $copy = New-FlynnelWasmInstance -Kernel $script:Scale
        try {
            (Read-FlynnelWasmInstance -Instance $copy).Count | Should -Be 65536
            (Read-FlynnelWasmInstance -Instance $copy -Offset 65532).Count | Should -Be 4
        }
        finally { $copy.Dispose() }
    }

    It 'returns integers as unsigned with -Unsigned' {
        $copy = New-FlynnelWasmInstance -Kernel $script:Add
        try { Invoke-FlynnelWasmInstance -Instance $copy -Arguments -1, 0 -Unsigned | Should -Be 4294967295 }
        finally { $copy.Dispose() }
    }

    It 'changes nothing under -WhatIf' {
        @(New-FlynnelWasmInstance -Kernel $script:Scale -WhatIf).Count | Should -Be 0
        $copy = New-FlynnelWasmInstance -Kernel $script:Scale
        try {
            Write-FlynnelWasmInstance -Instance $copy -Data ([int[]](7)) -WhatIf
            Read-FlynnelWasmInstance -Instance $copy -As Int32 -Length 4 | Should -Be 0
        }
        finally { $copy.Dispose() }
    }

    It 'gives the reason for a copy past its memory and for a function it does not have' {
        $copy = New-FlynnelWasmInstance -Kernel $script:Scale
        try {
            { Write-FlynnelWasmInstance -Instance $copy -Data ([double[]](1, 2)) -Offset 65528 } |
                Should -Throw -ExpectedMessage '*16 bytes from byte 65528 of a memory of 65536 bytes*'
            { Read-FlynnelWasmInstance -Instance $copy -Offset 65528 -Length 16 } |
                Should -Throw -ExpectedMessage '*16 bytes from byte 65528 of a memory of 65536 bytes*'
            { Read-FlynnelWasmInstance -Instance $copy -As Double -Length 12 } |
                Should -Throw -ExpectedMessage '*12 bytes are not a whole number*'
            { Read-FlynnelWasmInstance -Instance $copy -Length 1000000000000000 } |
                Should -Throw -ExpectedMessage '*no memory for 1000000000000000 bytes*'
            { Invoke-FlynnelWasmInstance -Instance $copy -Name absent } | Should -Throw -ExpectedMessage '*absent*not found*'
            { Invoke-FlynnelWasmInstance -Instance $copy -Arguments 0, (1..3), 2 } |
                Should -Throw -ExpectedMessage '-Arguments?1? is an array*Write-FlynnelWasmInstance*'
        }
        finally { $copy.Dispose() }
    }
}
