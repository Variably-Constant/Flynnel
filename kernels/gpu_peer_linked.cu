// The poller as a relocatable module for GpuPeerConfig::user_ops_ptx:
// gpu_peer.cu with flynnel_user_op declared and not defined, and the wave
// helpers with Flynnel's calibration op. The driver's linker joins this
// module's `PTX` with the caller's, which defines flynnel_user_op.
//
// Source of record for kernels/gpu_peer_linked.ptx, regenerated with the
// plain `PTX` whenever gpu_peer.cu or gpu_peer_wave.cu changes:
//
//   nvcc -ptx -rdc=true -arch=compute_75 gpu_peer_linked.cu -o gpu_peer_linked.ptx

#define FLYNNEL_USER_OPS 1
#include "gpu_peer.cu"
#include "gpu_peer_wave.cu"
