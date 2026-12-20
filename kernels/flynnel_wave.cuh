// The segmented-wave helpers for a user op compiled apart from Flynnel,
// such as one built by nvcc into PTX for GpuPeerConfig::user_ops_ptx.
// Include it ahead of the op and compile with -rdc=true:
//
//   #include "flynnel_wave.cuh"
//   extern "C" __device__ unsigned flynnel_user_op(
//       unsigned op, unsigned char* block, unsigned count,
//       volatile unsigned char* payload,
//       unsigned team_rank, unsigned team_size) { ... }
//
// The helpers compile into the caller's PTX and inline there, as they do
// for user_ops_cuda; the poller's module keeps its own copy for Flynnel's
// calibration op. This file brings the poller's typedefs, its globaltimer
// read and its yield value, which a test holds equal to kernels/gpu_peer.cu,
// then gpu_peer_wave.cu without the calibration op, so both files sit on
// the include path together.

#ifndef FLYNNEL_WAVE_CUH
#define FLYNNEL_WAVE_CUH

typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

__device__ __forceinline__ u64 gtimer() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

#define FLYNNEL_USER_YIELD 0x59494C44u

#define FLYNNEL_WAVE_HELPERS_ONLY 1
#include "gpu_peer_wave.cu"

#endif
