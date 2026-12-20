# Run by GpuDevice.Tests.ps1 in a PowerShell of its own: a shared D3D12
# fence, made before any CUDA work in this process, imported into a GPU
# peer, set through Send-FlynnelGpuSignal, and read back from D3D12.
# Writes one line per finding for the parent to check.
param([Parameter(Mandatory)] [string] $ModulePath)

$ErrorActionPreference = 'Stop'
Import-Module $ModulePath

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public sealed class FlynnelTestD3D12Fence : IDisposable
{
    [DllImport("dxgi.dll")] static extern int CreateDXGIFactory2(uint flags, ref Guid riid, out IntPtr factory);
    [DllImport("d3d12.dll")] static extern int D3D12CreateDevice(IntPtr adapter, int level, ref Guid riid, out IntPtr device);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);

    [UnmanagedFunctionPointer(CallingConvention.StdCall)] delegate int EnumAdapterByLuid(IntPtr self, long luid, ref Guid riid, out IntPtr adapter);
    [UnmanagedFunctionPointer(CallingConvention.StdCall)] delegate int CreateFence(IntPtr self, ulong initial, int flags, ref Guid riid, out IntPtr fence);
    [UnmanagedFunctionPointer(CallingConvention.StdCall)] delegate int CreateSharedHandle(IntPtr self, IntPtr obj, IntPtr attributes, uint access, IntPtr name, out IntPtr handle);
    [UnmanagedFunctionPointer(CallingConvention.StdCall)] delegate ulong GetCompletedValue(IntPtr self);
    [UnmanagedFunctionPointer(CallingConvention.StdCall)] delegate uint Release(IntPtr self);

    public IntPtr Handle;
    IntPtr factory, adapter, device, fence;

    static object Slot(IntPtr obj, int index, Type type)
    {
        IntPtr vtable = Marshal.ReadIntPtr(obj);
        return Marshal.GetDelegateForFunctionPointer(Marshal.ReadIntPtr(vtable, index * IntPtr.Size), type);
    }

    static void Ok(int hr, string call)
    {
        if (hr < 0) throw new InvalidOperationException(call + ": HRESULT 0x" + hr.ToString("X8"));
    }

    // luid: the eight bytes of the adapter's LUID, LowPart first.
    public static FlynnelTestD3D12Fence Create(byte[] luid)
    {
        var f = new FlynnelTestD3D12Fence();
        var iidFactory = new Guid("1bc6ea02-ef36-464f-bf0c-21ca39e5168a");
        var iidAdapter = new Guid("2411e7e1-12ac-4ccf-bd14-9798e8534dc0");
        var iidDevice = new Guid("189819f1-1db6-4b57-be54-1821339b85f7");
        var iidFence = new Guid("0a753dcf-c4d8-4b91-adf6-be5a60d95a76");
        Ok(CreateDXGIFactory2(0, ref iidFactory, out f.factory), "CreateDXGIFactory2");
        var enumerate = (EnumAdapterByLuid)Slot(f.factory, 26, typeof(EnumAdapterByLuid));
        Ok(enumerate(f.factory, BitConverter.ToInt64(luid, 0), ref iidAdapter, out f.adapter), "EnumAdapterByLuid");
        Ok(D3D12CreateDevice(f.adapter, 0xb000, ref iidDevice, out f.device), "D3D12CreateDevice");
        var create = (CreateFence)Slot(f.device, 36, typeof(CreateFence));
        Ok(create(f.device, 0, 1, ref iidFence, out f.fence), "CreateFence");
        var share = (CreateSharedHandle)Slot(f.device, 31, typeof(CreateSharedHandle));
        Ok(share(f.device, f.fence, IntPtr.Zero, 0x10000000, IntPtr.Zero, out f.Handle), "CreateSharedHandle");
        return f;
    }

    public ulong Completed()
    {
        return ((GetCompletedValue)Slot(fence, 8, typeof(GetCompletedValue)))(fence);
    }

    public void Dispose()
    {
        if (Handle != IntPtr.Zero) { CloseHandle(Handle); Handle = IntPtr.Zero; }
        foreach (IntPtr p in new[] { fence, device, adapter, factory })
        {
            if (p != IntPtr.Zero) ((Release)Slot(p, 2, typeof(Release)))(p);
        }
        fence = device = adapter = factory = IntPtr.Zero;
    }
}
'@

$luid = (Get-FlynnelCudaDevice -DeviceId 0).Luid
$d3d = [FlynnelTestD3D12Fence]::Create([byte[]]$luid)
try {
    New-FlynnelGpuPeer -Config (New-FlynnelGpuPeerConfig -Lanes 1) | Out-Null
    $sem = Import-FlynnelGpuSemaphore -Handle $d3d.Handle.ToInt64() -Kind D3D12Fence
    "KIND {0}" -f $sem.Kind
    "BEFORE {0}" -f $d3d.Completed()
    Send-FlynnelGpuSignal -Semaphore $sem -Value 3
    $deadline = [DateTime]::UtcNow.AddSeconds(10)
    while ($d3d.Completed() -lt 3 -and [DateTime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 1 }
    "AFTER {0}" -f $d3d.Completed()
    # Piped, so the removal by name below shows the piped one took.
    $sem | Remove-FlynnelGpuSemaphore
    try {
        Remove-FlynnelGpuSemaphore -Semaphore $sem
        'SECOND_REMOVAL accepted'
    } catch {
        'SECOND_REMOVAL refused: {0}' -f $_.Exception.Message
    }
    Remove-FlynnelGpuPeer -WarningAction SilentlyContinue | Out-Null
} finally {
    $d3d.Dispose()
}
'DONE'
