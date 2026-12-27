# JAX functions a script calls, where a Python on the PATH can import JAX, and
# the refusal where none can.

BeforeAll {
    . (Join-Path $PSScriptRoot 'Common.ps1')
    Import-FlynnelModule

    $script:Jax = $null
    $script:NoJax = ''
    try { $script:Jax = New-FlynnelJaxBackend -DeviceId 7 }
    catch { $script:NoJax = $_.Exception.Message }
    Write-Host ("JAX_SUITE devices={0} {1}" -f ($script:Jax.Devices -join ','), $script:NoJax)

    function New-Function {
        param([string]$Name, [string]$Source)
        New-FlynnelJaxKernel -Backend $script:Jax -Name $Name -Source $Source
    }
    if ($script:Jax) {
        $script:Same = New-Function same 'def same(count, a): return a'
        $script:Scale = New-Function scale 'def scale(count, numbers, factor): return numbers * factor'
    }
}

AfterAll {
    foreach ($object in $script:Same, $script:Scale, $script:Jax) {
        if ($object) { $object.Dispose() }
    }
}

Describe 'a JAX backend' {
    It 'starts Python with JAX and names its devices, or gives the reason it cannot' {
        if ($script:Jax) {
            $script:Jax.DeviceId | Should -Be 7
            $script:Jax.Devices.Count | Should -BeGreaterThan 0
            $script:Jax.RepliesUnclaimed() | Should -Be 0
        }
        else { $script:NoJax | Should -BeLike 'starting Python with JAX: *no Python with JAX on PATH*' }
        @(New-FlynnelJaxBackend -WhatIf).Count | Should -Be 0
    }

    It 'gives the reason when no Python is on the PATH' {
        if (-not ($PSVersionTable.PSEdition -eq 'Desktop' -or $IsWindows)) {
            Set-ItResult -Skipped -Because 'an $env: assignment changes the PATH that the module sees on Windows only'
            return
        }
        $path = $env:PATH
        try {
            $env:PATH = ''
            { New-FlynnelJaxBackend } | Should -Throw -ExpectedMessage 'starting Python with JAX: *no Python with JAX on PATH*'
        }
        finally { $env:PATH = $path }
    }

    It 'is in the registry from its registration to its removal' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        Register-FlynnelJaxBackend -Backend $script:Jax -WhatIf
        $script:Jax.Registered() | Should -BeFalse
        ($script:Jax | Register-FlynnelJaxBackend -PassThru).DeviceId | Should -Be 7
        $script:Jax.Registered() | Should -BeTrue
        (Get-FlynnelBackend | Where-Object { $_.Kind -eq 'Tpu' -and $_.DeviceId -eq 7 }).Registered | Should -BeTrue

        Unregister-FlynnelJaxBackend -Backend $script:Jax -WhatIf
        $script:Jax.Registered() | Should -BeTrue
        $script:Jax | Unregister-FlynnelJaxBackend
        $script:Jax.Registered() | Should -BeFalse
        Unregister-FlynnelJaxBackend -Backend $script:Jax -PassThru -WarningVariable said | Should -Not -BeNullOrEmpty
        "$said" | Should -BeLike '*nothing changed*'
    }
}

Describe 'a JAX kernel' {
    It 'comes from source or from a file, and takes a piped backend' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        Set-Content -LiteralPath (Join-Path $TestDrive 'triple.py') -Value 'def triple(count, a): return a * 3'
        Push-Location $TestDrive
        try { $triple = $script:Jax | New-FlynnelJaxKernel -Name triple -Path triple.py }
        finally { Pop-Location }
        try {
            $triple.Name | Should -BeExactly 'triple'
            Invoke-FlynnelJaxKernel -Kernel $triple -Arguments 4 | Should -Be 12
        }
        finally { $triple.Dispose() }
    }

    It 'registers nothing under -WhatIf' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        @(New-FlynnelJaxKernel -Backend $script:Jax -Name a -Source 'def a(count): return 1' -WhatIf).Count | Should -Be 0
    }

    It 'gives the reason for source it cannot use' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        { New-Function absent 'def other(count): return 1' } | Should -Throw -ExpectedMessage '*registering the Python function absent*absent*'
        { New-Function broken 'def broken(count) return 1' } | Should -Throw -ExpectedMessage '*SyntaxError*'
        $missing = Join-Path $TestDrive 'missing.py'
        { New-FlynnelJaxKernel -Backend $script:Jax -Name a -Path $missing } |
            Should -Throw -ExpectedMessage '*missing.py could not be read*'
    }
}

Describe 'a call of a JAX function' {
    It 'takes arrays and numbers and returns an array' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        $scaled = Invoke-FlynnelJaxKernel -Kernel $script:Scale -Arguments ([float[]](1, 2, 3)), 2.5
        $scaled.GetType() | Should -Be ([float[]])
        $scaled -join ' ' | Should -BeExactly '2.5 5 7.5'
        $doubled = $script:Scale | Invoke-FlynnelJaxKernel -Arguments (1..3), 2
        $doubled.GetType() | Should -Be ([int[]])
        $doubled -join ' ' | Should -BeExactly '2 4 6'
    }

    It 'returns each number type as it is' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        foreach ($type in [byte[]], [sbyte[]], [int16[]], [uint16[]], [int[]], [uint32[]], [float[]], [bool[]]) {
            $given = (1, 0, 1) -as $type
            $same = Invoke-FlynnelJaxKernel -Kernel $script:Same -Arguments (, $given)
            $same.GetType() | Should -Be $type
            $same -join ' ' | Should -BeExactly ($given -join ' ') -Because "the numbers are a $type"
        }
        Invoke-FlynnelJaxKernel -Kernel $script:Same -Arguments ([float]0.5) | Should -BeOfType [float]
        Invoke-FlynnelJaxKernel -Kernel $script:Same -Arguments $true | Should -BeOfType [bool]
        $list = [System.Collections.Generic.List[float]]::new()
        $list.Add(1.5)
        (Invoke-FlynnelJaxKernel -Kernel $script:Same -Arguments (, $list)).GetType() | Should -Be ([float[]])
    }

    It 'passes the count, and writes each result of a function with several' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        $two = New-Function two "def two(count, table):`n    return table.sum(axis=0), jnp.arange(count) > 1"
        try {
            $sums, $flags = Invoke-FlynnelJaxKernel -Kernel $two -Count 4 -Arguments (, ((1, 2, 3), (4, 5, 6)))
            $sums -join ' ' | Should -BeExactly '5 7 9'
            $flags.GetType() | Should -Be ([bool[]])
            $flags -join ' ' | Should -BeExactly 'False False True True'
        }
        finally { $two.Dispose() }
        $none = New-Function none 'def none(count): return None'
        try { Invoke-FlynnelJaxKernel -Kernel $none | Should -BeNullOrEmpty }
        finally { $none.Dispose() }
    }

    It 'takes and returns arrays with several dimensions' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        $turn = New-Function turn 'def turn(count, table): return table.T'
        try {
            $table = [float[, ]]::new(2, 3)
            $table[0, 2] = 5
            $table[1, 0] = 7
            $turned = Invoke-FlynnelJaxKernel -Kernel $turn -Arguments (, $table)
            $turned.GetType() | Should -Be ([float[, ]])
            $turned.GetLength(0) | Should -Be 3
            $turned.GetLength(1) | Should -Be 2
            $turned[2, 0] | Should -Be 5
            $turned[0, 1] | Should -Be 7

            $turned = Invoke-FlynnelJaxKernel -Kernel $turn -Arguments (, ((1, 2, 3), (4, 5, 6)))
            $turned.GetType() | Should -Be ([int[, ]])
            $turned[2, 1] | Should -Be 6
        }
        finally { $turn.Dispose() }
        $cube = New-Function cube 'def cube(count): return jnp.ones((2, 3, count))'
        try {
            $ones = Invoke-FlynnelJaxKernel -Kernel $cube -Count 4
            $ones.Rank | Should -Be 3
            $ones.Length | Should -Be 24
            $ones[1, 2, 3] | Should -Be 1
        }
        finally { $cube.Dispose() }
    }

    It 'runs as a job' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        $job = Invoke-FlynnelJaxKernel -Kernel $script:Scale -Arguments ([float[]](1, 2)), 3 -AsJob
        try { ($job | Wait-Job | Receive-Job) -join ' ' | Should -BeExactly '3 6' }
        finally { Remove-Job $job -Force }
    }

    It 'gives the reason for arguments it cannot pass' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        { Invoke-FlynnelJaxKernel -Kernel $script:Same -Arguments (, $null) } |
            Should -Throw -ExpectedMessage '-Arguments?0? is $null'
        { Invoke-FlynnelJaxKernel -Kernel $script:Same -Arguments 'text' } |
            Should -Throw -ExpectedMessage '-Arguments?0? is a System.String*'
        { Invoke-FlynnelJaxKernel -Kernel $script:Same -Arguments (, ('a', 'b')) } |
            Should -Throw -ExpectedMessage '-Arguments?0?: *not an array of numbers*'
        { Invoke-FlynnelJaxKernel -Kernel $script:Same -Arguments (, ((1, 2, 3), (4, 5))) } |
            Should -Throw -ExpectedMessage '-Arguments?0??1? has the shape ?2?*'
        { Invoke-FlynnelJaxKernel -Kernel $script:Same -Arguments (, [decimal[, ]]::new(2, 2)) } |
            Should -Throw -ExpectedMessage '-Arguments?0? is a System.Decimal*'
        { Invoke-FlynnelJaxKernel -Kernel $script:Same -Arguments (, [double[]](1, 2)) } |
            Should -Throw -ExpectedMessage '*float64*Pass an array of float32*jax_enable_x64*'
    }

    It 'gives the reason a function failed, and the next call runs' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        { Invoke-FlynnelJaxKernel -Kernel $script:Scale -Arguments (1..3), (1..4) } |
            Should -Throw -ExpectedMessage '*calling the JAX function scale*TypeError*'
        $half = New-Function half 'def half(count, a): return a.astype(jnp.bfloat16)'
        try {
            { Invoke-FlynnelJaxKernel -Kernel $half -Arguments ([float]1) } |
                Should -Throw -ExpectedMessage '*bfloat16*astype*'
        }
        finally { $half.Dispose() }
        Invoke-FlynnelJaxKernel -Kernel $script:Scale -Arguments 4, 5 | Should -Be 20
    }

    It 'uses 64-bit numbers once the source turns them on' {
        if (-not $script:Jax) { Set-ItResult -Skipped -Because $script:NoJax; return }
        # The setting holds for a whole Python process, so this one is the test's own.
        $wide = New-FlynnelJaxBackend
        try {
            $exact = New-FlynnelJaxKernel -Backend $wide -Name exact -Source (
                "jax.config.update('jax_enable_x64', True)`ndef exact(count, a): return a + a")
            $sum = Invoke-FlynnelJaxKernel -Kernel $exact -Arguments (, [double[]](0.1, 0.2))
            $sum.GetType() | Should -Be ([double[]])
            $sum[0] | Should -Be 0.2
            (Invoke-FlynnelJaxKernel -Kernel $exact -Arguments (, [long[]](4294967296))).GetType() | Should -Be ([long[]])
            $exact.Dispose()
        }
        finally { $wide.Dispose() }
    }
}
