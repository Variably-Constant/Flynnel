# Times the ways to pass many items to the module, in one process: one method
# call for each item, one call for all items, one pipeline record for each item,
# and many items packed into one array.
#
# An item is an array of 16 bytes, and a ring takes 1,000 of them. Filling and
# emptying the ring for the next measurement is not timed. Every round times
# each way once and starts with another one. The result is the middle time and
# the least time of the rounds for one item. The loop alone shows how much of a
# time is the loop.
#
# usage: pwsh -NoProfile -File CallShapes.ps1 [-Module <path of Flynnel.psd1>] [-Rounds 41]
param(
    [string] $Module = 'Flynnel',
    [int] $Rounds = 41
)
Import-Module $Module -ErrorAction Stop

$count = 1000
$producer, $consumer = New-FlynnelSpscRing -Capacity 1024
$items = [object[]]::new($count)
for ($i = 0; $i -lt $count; $i++) { $items[$i] = [byte[]]::new(16) }
$packed = [byte[]]::new(16 * $count)

$nothing = {}
$fill = { $null = $producer.PushMany($items) }
$empty = { $null = $consumer.PopMany($count) }
$ways = @(
    @{ Name = 'The loop alone'; Before = $nothing; After = $nothing
        Run = { foreach ($item in $items) { $null = $item } } }
    @{ Name = 'Read a property'; Before = $nothing; After = $nothing
        Run = { foreach ($item in $items) { $null = $producer.Id } } }
    @{ Name = 'Push, one call for each item'; Before = $nothing; After = $empty
        Run = { foreach ($item in $items) { $null = $producer.Push($item) } } }
    @{ Name = 'PushMany, one call for 1,000 items'; Before = $nothing; After = $empty
        Run = { $null = $producer.PushMany($items) } }
    @{ Name = 'Send-FlynnelItem, one record for each item'; Before = $nothing; After = $empty
        Run = { $null = $items | Send-FlynnelItem -To $producer } }
    @{ Name = 'Pop, one call for each item'; Before = $fill; After = $empty
        Run = { foreach ($item in $items) { $null = $consumer.Pop() } } }
    @{ Name = 'PopMany, one call for 1,000 items'; Before = $fill; After = $empty
        Run = { $null = $consumer.PopMany($count) } }
    @{ Name = 'Push and Pop, 1,000 items in one array'; Before = $nothing; After = $empty
        Run = { $null = $producer.Push($packed); $null = $consumer.Pop() } }
)
$times = @{}
foreach ($way in $ways) { $times[$way.Name] = [Collections.Generic.List[double]]::new() }
# The first rounds compile the script blocks and are not counted.
$warm = 5
foreach ($round in 1..($warm + $Rounds)) {
    foreach ($step in 0..($ways.Count - 1)) {
        $way = $ways[($round + $step) % $ways.Count]
        & $way.Before
        $watch = [Diagnostics.Stopwatch]::StartNew()
        & $way.Run
        $watch.Stop()
        & $way.After
        if ($round -gt $warm) { $times[$way.Name].Add($watch.Elapsed.TotalMilliseconds * 1e6 / $count) }
    }
}
$producer.Dispose()
$consumer.Dispose()

"PowerShell $($PSVersionTable.PSVersion), nanoseconds for each item, $Rounds rounds"
foreach ($way in $ways) {
    $sorted = $times[$way.Name] | Sort-Object
    '{0,-44} {1,9:F1} {2,9:F1}' -f $way.Name, $sorted[[int] ($sorted.Count / 2)], $sorted[0]
}
