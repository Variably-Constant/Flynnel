@echo off
rem Regenerate the checked-in PTX (gpu_peer, gpu_peer_linked, linalg_f64,
rem ozaki_f64, linalg_bisect_f64, linalg_lu_f64) from their .cu sources.
rem Requires CUDA 12.0's nvcc and MSVC build tools. CUDA 12.0 writes PTX
rem ISA 8.0, which NVIDIA drivers from the 525 series on load; a later
rem nvcc writes a later ISA version and raises that floor with no change
rem to the kernels. Crate CONSUMERS never
rem run this, because src/gpu_peer embeds each .ptx with include_str!
rem and the driver JITs that embedded text to SASS at load.
rem
rem So a .ptx edit reaches a consumer only through a REBUILD of the
rem crate they resolved. Replacing the file on a host changes nothing
rem for a binary already built, and a consumer pinned to a published
rem version does not see an unreleased regeneration at all.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0"
set NVCC="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\nvcc.exe"
%NVCC% -ptx -arch=compute_75 gpu_peer.cu -o gpu_peer.ptx || exit /b %errorlevel%
%NVCC% -ptx -rdc=true -arch=compute_75 gpu_peer_linked.cu -o gpu_peer_linked.ptx || exit /b %errorlevel%
%NVCC% -ptx -arch=compute_75 -O3 -Werror all-warnings linalg_f64.cu -o linalg_f64.ptx || exit /b %errorlevel%
%NVCC% -ptx -arch=compute_75 -O3 -Werror all-warnings ozaki_f64.cu -o ozaki_f64.ptx || exit /b %errorlevel%
%NVCC% -ptx -arch=compute_75 -O3 -Werror all-warnings linalg_bisect_f64.cu -o linalg_bisect_f64.ptx || exit /b %errorlevel%
%NVCC% -ptx -arch=compute_75 -O3 -Werror all-warnings linalg_lu_f64.cu -o linalg_lu_f64.ptx
exit /b %errorlevel%
