// GPU-peer substrate kernels.
//
// Source of record for kernels/gpu_peer.ptx, which is the artifact the
// crate embeds (include_str!) and the driver JIT-compiles at runtime.
// Consumers of the crate never need the CUDA toolkit; regenerating the
// PTX after editing this file requires CUDA 12.0's nvcc, which writes PTX
// ISA 8.0 for drivers from the 525 series on (kernels/build_ptx.bat):
//
//   nvcc -ptx -arch=compute_75 gpu_peer.cu -o gpu_peer.ptx
//
// compute_75 (Turing) is the oldest target the supported CUDA driver
// line JIT-compiles; every newer GPU accepts the same PTX.
//
// Shared-layout contract: byte offsets below MUST stay in lockstep with
// src/gpu_peer/layout.rs (LAYOUT_* constants). The layout unit tests on
// the Rust side pin these values.
//
// Concurrency contract (mirrors the Rust side):
//   - Lane indices are single-writer: `head` is written only by the CPU
//     producer, `tail` only by the consuming GPU block. Release order
//     is store-payload, __threadfence_system(), store-index.
//   - No system-scope atomics anywhere: they lose claims over PCIe hosts
//     without native atomics, so every word the CPU and the GPU share
//     has one writer.
//   - Device-scope atomics on the mapped region are exact among GPU
//     threads and are used only off the per-message hot path (the
//     kernel-exit counter).
//   - A lane served by a block team keeps its team's words in device
//     memory. Rank 0 alone reads the ring and retires slots; the other
//     ranks take each slot from rank 0's hand-off and report their
//     arrival there, and write to host memory only what their op writes.

// No standard-header includes: this source is ALSO compiled by NVRTC
// at runtime (header-less) when user opcodes are registered.
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

// ---------------------------------------------------------------- layout

#define HDR_MAGIC_OFF        0x000ULL
#define HDR_VERSION_OFF      0x008ULL
#define HDR_LANES_OFF        0x00CULL
#define HDR_SLOT_BYTES_OFF   0x010ULL
#define HDR_SLOTS_PER_OFF    0x014ULL
#define HDR_STOP_OFF         0x058ULL
#define HDR_EXITS_OFF        0x05CULL
#define HDR_ACTIVE_GEN_OFF   0x060ULL
#define HDR_CALIB_PING_OFF   0x064ULL
#define HDR_CALIB_PONG_OFF   0x068ULL
#define HDR_STALL_COUNT_OFF      0x150ULL
#define HDR_STALL_MAX_DEPTH_OFF  0x154ULL
#define HDR_BARRIER_WAIT_MAX_OFF 0x158ULL
#define HDR_BARRIER_PAUSES_OFF   0x15CULL
#define HDR_GTS_OFF          0x180ULL   // u64[400]
#define HDR_LANE_EXITS_OFF   0xE00ULL   // u32[64], one per lane
#define HDR_LANE_GEN_OFF     0xF00ULL   // u32[64], one per lane
#define HDR_BYTES            0x1000ULL

#define LANE_STRIDE          0x100ULL
#define LANE_HEAD_OFF        0x00ULL
#define LANE_TAIL_OFF        0x40ULL

// Team record: device memory, one record of team_stride bytes per lane
// from team_base, zeroed before the first launch. Used by lanes served by
// more than one block.
#define TEAM_HANDOFF_OFF     0x00ULL  // u64: generation (low word), hand-off count (high word)
#define TEAM_HALT_OFF        0x08ULL  // u32: a generation whose rank 0 has left its quantum
#define TEAM_FILL_OFF        0x10ULL  // u64: the hand-off the descriptor below belongs to
#define TEAM_DESC_OFF        0x18ULL  // u32 slot, op, length, param0, param1 of the hand-off
#define TEAM_EXT_OFF         0x30ULL  // u64 address, u64 byte count of an imported target
#define TEAM_ARRIVE_OFF      0x40ULL  // u64 per rank: the last hand-off that rank finished

#define SLOT_OP_OFF          0x00
#define SLOT_LEN_OFF         0x04
#define SLOT_SEQ_OFF         0x08
#define SLOT_STATUS_OFF      0x0C
#define SLOT_PAYLOAD_OFF     0x10

// One entry per slot in the side array, which follows every lane's slab
// at the next 16-byte boundary: the u64 device address and u64 length
// of a target outside the resident pool, written by the host before it
// publishes a slot whose params name EXTERNAL_BLOCK.
#define SIDE_ENTRY_BYTES     16ULL

#define OP_NOP       0u
#define OP_ADD1_F32  1u
#define OP_SUM_U32   2u
// Resident-block ops: the slot payload starts with an 8-byte param
// header (u32 vram block index, u32 byte count); bulk data - when the
// op moves any - follows at payload+8. Compute ops touch ONLY the
// 8-byte params per task; the data stays in the VRAM pool.
#define OP_H2V         3u
#define OP_V2H         4u
#define OP_ADD1_F32_V  5u
#define OP_SUM_U32_V   6u
// Copy a resident span into the target the slot's side entry names.
// Params as above (u32 first block, u32 byte count), then at payload+8
// the u64 byte offset into the target, low word first.
#define OP_V2X         7u

// A block index naming the target in the slot's side entry instead of
// a pool block. ~0u names no block at all.
#define EXTERNAL_BLOCK 0xFFFFFFFEu

#define STATUS_DONE  1u
#define STATUS_ERR   2u
// A block team that did not fully arrive before rank 0's deadline. Kept
// distinct from STATUS_ERR so a caller can tell a lost rank, which a
// retry or a smaller team may fix, from its own op reporting failure,
// which neither will.
#define STATUS_TEAM_INCOMPLETE 3u

// User opcodes start here. When the host registers user CUDA source,
// this file is NVRTC-compiled together with it (-DFLYNNEL_USER_OPS)
// and the poller routes op >= OP_USER_BASE through the hook below.
// The hook is called by ALL threads of the lane's block
// (cooperative; __syncthreads is allowed inside). `block` is the
// resident VRAM block, or the imported buffer when the params name
// EXTERNAL_BLOCK (0 when the descriptor named no valid block),
// `count` the param-declared byte count, `payload` the slot payload
// AFTER the 8-byte param header (user argument/result space).
// Return 0 for success, nonzero to mark the slot STATUS_ERR.
#define OP_USER_BASE 100u

// A user op returning this leaves its slot in the ring instead of
// retiring it. The poller runs the same slot again on its next pass,
// after the stop, generation and quantum checks at the top of its loop,
// so an op can pace itself across passes and across quanta while its
// state stays in VRAM. Rank 0's thread 0 decides for the whole team; an
// op that fails, or a team that does not assemble, retires as before.
#define FLYNNEL_USER_YIELD 0x59494C44u

#ifdef FLYNNEL_USER_OPS
extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size);
// Flynnel's own wave calibration op, defined in gpu_peer_wave.cu and
// dispatched ahead of the user hook. The opcode lies in the user range so
// every rank of a team runs it, and a user op must not take this value.
#define FLW_OP_CALIBRATE 0xFFFFFF00u
__device__ unsigned flw_calibration_op(
    unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size);
#else
// Precompiled-PTX default: user ops are not linked; reject them.
extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    (void)op; (void)block; (void)count; (void)payload;
    (void)team_rank; (void)team_size;
    return 1u;
}
#endif

__device__ __forceinline__ u64 gtimer() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ u32 ld_vol(const volatile u32* p) { return *p; }
__device__ __forceinline__ void st_vol(volatile u32* p, u32 v) { *p = v; }

// A wait's clock in the waiter's own running time. The step since the
// waiter's previous read counts only when it is shorter than the pause
// cutoff; a longer one is a pause of the whole context (the display's or
// another process's time slice), during which no awaited block could run
// either, and is counted in `pauses` instead.
struct wait_clock {
    u64 last;    // the waiter's previous clock read
    u64 spent;   // the steps shorter than the cutoff, summed
    u32 pauses;  // the steps left out
};

__device__ __forceinline__ void wait_start(wait_clock* c, u64 now)
{
    c->last = now;
    c->spent = 0ULL;
    c->pauses = 0u;
}

// The wait so far in the waiter's running time, with the clock read at
// `now`. A `pause_ns` of zero counts every step.
__device__ __forceinline__ u64 wait_step(wait_clock* c, u64 now, u64 pause_ns)
{
    const u64 step = now - c->last;
    c->last = now;
    if (pause_ns == 0ULL || step < pause_ns) {
        c->spent += step;
    } else {
        c->pauses += 1u;
    }
    return c->spent;
}

// The wait so far in the waiter's running time, read at the global timer.
__device__ __forceinline__ u64 wait_spent(wait_clock* c, u64 pause_ns)
{
    return wait_step(c, gtimer(), pause_ns);
}

// ---------------------------------------------------------------- poller
//
// Bounded-quantum persistent consumer. One block per lane, or a team of
// blocks; thread 0 of rank 0 owns the lane's `tail`, the whole block
// cooperates on payloads. Rank 0 exits when: stop flag set, generation
// superseded, quantum elapsed, or idle for longer than idle_exit_ns, and
// the rest of its team exits with it. The host relaunches while a backlog
// exists; an exit is counted so the host can distinguish "parked" from
// "running" without stream queries.
extern "C" __global__ void flynnel_peer_poller(
    unsigned char* base,
    u32 lanes,
    u32 slot_bytes,
    u32 slots_per_lane,
    u64 quantum_ns,
    u64 idle_exit_ns,
    u32 my_gen,
    unsigned char* vram_base,      // 0 when no resident pool
    u32 vram_block_bytes,
    u32 vram_blocks,
    u64 barrier_deadline_ns,       // how long rank 0 waits for its team
    u32 blocks_per_lane,           // >1 gives each lane a block team
    u32 lane_base,                 // first lane this grid serves
    unsigned char* team_base,      // team records in device memory, 0 when no lane has a team
    u64 team_stride,               // bytes from one lane's team record to the next
    u64 pause_cutoff_ns)           // a step of rank 0's team wait this long or longer is a pause
{
    if (blocks_per_lane == 0u) blocks_per_lane = 1u;
    // Consecutive blocks form one lane's team: rank 0 owns the
    // descriptor and the ring, every rank runs the user op. A grid
    // sized to one team serves the single lane at lane_base; a grid
    // sized to every team serves lanes from lane_base upward.
    const u32 my_lane = lane_base + blockIdx.x / blocks_per_lane;
    const u32 team_rank = blockIdx.x % blocks_per_lane;
    if (my_lane >= lanes) return;
    volatile u32* stop = (volatile u32*)(base + HDR_STOP_OFF);
    volatile u32* active_gen = (volatile u32*)(base + HDR_LANE_GEN_OFF + my_lane * 4ULL);
    volatile u32* head = (volatile u32*)(base + HDR_BYTES + my_lane * LANE_STRIDE + LANE_HEAD_OFF);
    volatile u32* tail = (volatile u32*)(base + HDR_BYTES + my_lane * LANE_STRIDE + LANE_TAIL_OFF);
    unsigned char* slab = base + HDR_BYTES + (u64)lanes * LANE_STRIDE
                        + (u64)my_lane * slots_per_lane * slot_bytes;
    // This lane's side entries, one per slot, in the array after every
    // lane's slab.
    unsigned char* side = base + ((HDR_BYTES + (u64)lanes * LANE_STRIDE
                                   + (u64)lanes * slots_per_lane * slot_bytes + 15ULL) & ~15ULL)
                        + (u64)my_lane * slots_per_lane * SIDE_ENTRY_BYTES;

    const bool on_team = blocks_per_lane > 1u;
    unsigned char* team = on_team ? team_base + (u64)my_lane * team_stride : (unsigned char*)0;
    volatile u64* handoff = (volatile u64*)(team + TEAM_HANDOFF_OFF);
    volatile u32* team_halt = (volatile u32*)(team + TEAM_HALT_OFF);
    volatile u64* team_fill = (volatile u64*)(team + TEAM_FILL_OFF);
    volatile u32* team_desc = (volatile u32*)(team + TEAM_DESC_OFF);
    volatile u64* team_ext = (volatile u64*)(team + TEAM_EXT_OFF);
    volatile u64* arrive = (volatile u64*)(team + TEAM_ARRIVE_OFF);
    __shared__ u32 s_run;      // 0 keep running, 1 exit
    __shared__ u32 s_slot;     // slot index to process this round, ~0u = none
    __shared__ u32 s_desc[4];  // the slot's op, length, param0 and param1
    __shared__ u64 s_ext[2];   // address and byte count of an imported target
    __shared__ u32 s_solo;     // 1 when rank 0 runs the slot without its team
    __shared__ u64 s_handoff;  // the hand-off that carried the slot to the team
    __shared__ u32 s_expired;  // rank 0's wait for its team passed the deadline
    // The pause cutoff for rank 0's team wait, read from shared memory so
    // the wait holds no register for it across the poll loop.
    __shared__ u64 s_pause_cutoff;
    if (threadIdx.x == 0) s_pause_cutoff = pause_cutoff_ns;
    const u64 t_start = gtimer();
    u64 t_last_work = t_start;
    // Thread 0 of rank 0 is the only writer of tail while this launch
    // runs, so it reads tail once and counts from there.
    u32 ring_tail = (team_rank == 0u && threadIdx.x == 0) ? ld_vol(tail) : 0u;
    u32 handoffs = 0u;         // rank 0: slots handed to the team in this launch
    u64 last_handoff = 0ULL;   // ranks above 0: the last hand-off taken
    u32 wait_reported = 0u;    // rank 0: the longest barrier wait it has published
    // The other ranks end their quantum a barrier deadline after rank 0
    // does, so rank 0, which tells them when it leaves, leaves first.
    const u64 late_quantum_ns = quantum_ns + barrier_deadline_ns;
    const u64 my_quantum_ns = team_rank == 0u ? quantum_ns
                            : (late_quantum_ns < quantum_ns ? ~0ULL : late_quantum_ns);

    for (;;) {
        if (threadIdx.x == 0) {
            s_run = 0u;
            s_slot = ~0u;
            const u64 now = gtimer();
            // Every rank ends its own quantum. The host counts a lane's
            // quantum complete only when that lane's exit counter
            // reaches its team size (Poller::completed_launches divides
            // HDR_LANE_EXITS_OFF[lane] by blocks_per_lane), and it will
            // not relaunch the lane until then, so a rank that outlives
            // its quantum holds up its own lane and no other.
            const bool quantum_spent = now - t_start > my_quantum_ns;
            if (team_rank == 0u) {
                // The three words are loaded before any is tested, so a
                // poll is one round trip to host memory.
                const u32 halt_req = ld_vol(stop);
                const u32 gen_now = ld_vol(active_gen);
                const u32 h = ld_vol(head);
                if (halt_req != 0u || gen_now != my_gen || quantum_spent
                    || now - t_last_work > idle_exit_ns) {
                    s_run = 1u;
                    if (on_team) {
                        st_vol(team_halt, my_gen);
                        __threadfence();
                    }
                } else if (h != ring_tail) {
                    const u32 slot_index = ring_tail % slots_per_lane;
                    unsigned char* in_slot = slab + (u64)slot_index * slot_bytes;
                    // The descriptor in one round trip.
                    const u32 d_op = ld_vol((volatile u32*)(in_slot + SLOT_OP_OFF));
                    const u32 d_len = ld_vol((volatile u32*)(in_slot + SLOT_LEN_OFF));
                    const u32 d_p0 = ld_vol((volatile u32*)(in_slot + SLOT_PAYLOAD_OFF));
                    const u32 d_p1 = ld_vol((volatile u32*)(in_slot + SLOT_PAYLOAD_OFF + 4));
                    u64 ext_addr = 0ULL;
                    u64 ext_bytes = 0ULL;
                    if (d_op >= OP_USER_BASE && d_p0 == EXTERNAL_BLOCK) {
                        volatile u64* ext = (volatile u64*)(side + (u64)slot_index * SIDE_ENTRY_BYTES);
                        ext_addr = ext[0];
                        ext_bytes = ext[1];
                    }
                    // Only user ops are written to spread across a team;
                    // rank 0 runs every other op alone.
                    const u32 solo = (!on_team || d_op < OP_USER_BASE || d_op == ~0u
                                      || d_len > slot_bytes - (u32)SLOT_PAYLOAD_OFF) ? 1u : 0u;
                    s_slot = slot_index;
                    s_desc[0] = d_op;
                    s_desc[1] = d_len;
                    s_desc[2] = d_p0;
                    s_desc[3] = d_p1;
                    s_ext[0] = ext_addr;
                    s_ext[1] = ext_bytes;
                    s_solo = solo;
                    t_last_work = now;
                    if (solo == 0u) {
                        handoffs += 1u;
                        const u64 word = (u64)my_gen | ((u64)handoffs << 32);
                        // The fill word goes first and the hand-off word
                        // last, so a rank that reads the descriptor while
                        // it is rewritten finds the fill word changed.
                        *team_fill = word;
                        __threadfence();
                        team_desc[0] = slot_index;
                        team_desc[1] = d_op;
                        team_desc[2] = d_len;
                        team_desc[3] = d_p0;
                        team_desc[4] = d_p1;
                        team_ext[0] = ext_addr;
                        team_ext[1] = ext_bytes;
                        __threadfence();
                        *handoff = word;
                        s_handoff = word;
                    }
                }
            } else {
                // A rank above 0 takes its slots from rank 0's hand-off
                // and leaves when rank 0 does. Both words are loaded
                // before either is tested.
                const u32 halted = ld_vol(team_halt);
                const u64 word = *handoff;
                if (halted == my_gen || quantum_spent) {
                    s_run = 1u;
                } else if ((u32)word == my_gen && word != last_handoff) {
                    __threadfence();
                    const u32 slot_index = team_desc[0];
                    const u32 d_op = team_desc[1];
                    const u32 d_len = team_desc[2];
                    const u32 d_p0 = team_desc[3];
                    const u32 d_p1 = team_desc[4];
                    const u64 ext_addr = team_ext[0];
                    const u64 ext_bytes = team_ext[1];
                    __threadfence();
                    // A descriptor rewritten under the reads is taken
                    // again at the next poll.
                    if (*team_fill == word) {
                        last_handoff = word;
                        s_slot = slot_index;
                        s_desc[0] = d_op;
                        s_desc[1] = d_len;
                        s_desc[2] = d_p0;
                        s_desc[3] = d_p1;
                        s_ext[0] = ext_addr;
                        s_ext[1] = ext_bytes;
                        s_solo = 0u;
                        s_handoff = word;
                    }
                }
            }
        }
        __syncthreads();
        if (s_run) break;
        if (s_slot == ~0u) continue;

        unsigned char* slot = slab + (u64)s_slot * slot_bytes;
        volatile u32* d_status = (volatile u32*)(slot + SLOT_STATUS_OFF);
        u32 op = s_desc[0];
        const u32 len = s_desc[1];
        const u32 param0 = s_desc[2];
        const u32 param1 = s_desc[3];
        const u32 solo = s_solo;
        const u64 my_handoff = s_handoff;
        u32 payload_max = slot_bytes - (u32)SLOT_PAYLOAD_OFF;
        if (len > payload_max) { op = ~0u; }
        u32 yielded = 0u;

        if (op == OP_ADD1_F32) {
            volatile float* p = (volatile float*)(slot + SLOT_PAYLOAD_OFF);
            u32 n = len / 4;
            for (u32 i = threadIdx.x; i < n; i += blockDim.x)
                p[i] = p[i] + 1.0f;
        } else if (op == OP_SUM_U32) {
            volatile u32* p = (volatile u32*)(slot + SLOT_PAYLOAD_OFF);
            u32 n = len / 4;
            __shared__ u64 partial[256];
            u64 acc = 0;
            for (u32 i = threadIdx.x; i < n; i += blockDim.x)
                acc += p[i];
            partial[threadIdx.x] = acc;
            __syncthreads();
            for (u32 s = blockDim.x / 2; s > 0; s >>= 1) {
                if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                volatile u64* out = (volatile u64*)(slot + SLOT_PAYLOAD_OFF);
                *out = partial[0];
            }
        }
        else if (op >= OP_H2V && op <= OP_SUM_U32_V) {
            // Resident-block ops: params at payload+0, data at +8.
            u32 bidx = param0;
            u32 count = param1;
            if (vram_base == 0 || bidx >= vram_blocks || count > vram_block_bytes
                || (op == OP_H2V && count + 8u > payload_max)
                || (op == OP_V2H && count + 8u > payload_max)) {
                op = ~0u;
            } else {
                unsigned char* blk = vram_base + (u64)bidx * vram_block_bytes;
                if (op == OP_H2V) {
                    volatile u32* src = (volatile u32*)(slot + SLOT_PAYLOAD_OFF + 8);
                    u32* dst = (u32*)blk;
                    for (u32 i = threadIdx.x; i < count / 4; i += blockDim.x)
                        dst[i] = src[i];
                } else if (op == OP_V2H) {
                    const u32* src = (const u32*)blk;
                    volatile u32* dst = (volatile u32*)(slot + SLOT_PAYLOAD_OFF + 8);
                    for (u32 i = threadIdx.x; i < count / 4; i += blockDim.x)
                        dst[i] = src[i];
                } else if (op == OP_ADD1_F32_V) {
                    float* p = (float*)blk;
                    for (u32 i = threadIdx.x; i < count / 4; i += blockDim.x)
                        p[i] = p[i] + 1.0f;
                } else { // OP_SUM_U32_V
                    const u32* p = (const u32*)blk;
                    __shared__ u64 vpartial[256];
                    u64 acc = 0;
                    for (u32 i = threadIdx.x; i < count / 4; i += blockDim.x)
                        acc += p[i];
                    vpartial[threadIdx.x] = acc;
                    __syncthreads();
                    for (u32 s = blockDim.x / 2; s > 0; s >>= 1) {
                        if (threadIdx.x < s) vpartial[threadIdx.x] += vpartial[threadIdx.x + s];
                        __syncthreads();
                    }
                    if (threadIdx.x == 0) {
                        volatile u64* out = (volatile u64*)(slot + SLOT_PAYLOAD_OFF + 8);
                        *out = vpartial[0];
                    }
                }
            }
        }
        else if (op == OP_V2X) {
            // A resident span, bounded by the end of the pool, copied to
            // an offset in the target the slot's side entry names.
            u32 bidx = param0;
            u32 count = param1;
            // Thread 0 loads the offset and the side entry; the block
            // reads them from shared memory.
            __shared__ u64 s_copy[3];
            if (threadIdx.x == 0) {
                volatile u32* params = (volatile u32*)(slot + SLOT_PAYLOAD_OFF);
                volatile u64* ext = (volatile u64*)(side + (u64)s_slot * SIDE_ENTRY_BYTES);
                const u32 off_lo = params[2];
                const u32 off_hi = params[3];
                const u64 ext_addr = ext[0];
                const u64 ext_bytes = ext[1];
                s_copy[0] = (u64)off_lo | ((u64)off_hi << 32);
                s_copy[1] = ext_addr;
                s_copy[2] = ext_bytes;
            }
            __syncthreads();
            u64 dst_off = s_copy[0];
            u64 addr = s_copy[1];
            u64 ext_len = s_copy[2];
            if (len < 16u || vram_base == 0 || bidx >= vram_blocks
                || (u64)count > (u64)(vram_blocks - bidx) * (u64)vram_block_bytes
                || addr == 0ULL || dst_off > ext_len || (u64)count > ext_len - dst_off) {
                op = ~0u;
            } else {
                const unsigned char* src = vram_base + (u64)bidx * vram_block_bytes;
                unsigned char* dst = (unsigned char*)(addr + dst_off);
                // Eight bytes a thread where both ends allow it, then the
                // remainder a byte a thread.
                u32 done = 0u;
                if ((((u64)src | (u64)dst) & 7ULL) == 0ULL) {
                    const u64* s = (const u64*)src;
                    u64* d = (u64*)dst;
                    u32 words = count >> 3;
                    for (u32 i = threadIdx.x; i < words; i += blockDim.x) d[i] = s[i];
                    done = words << 3;
                }
                for (u32 i = done + threadIdx.x; i < count; i += blockDim.x) dst[i] = src[i];
            }
        }
        else if (op >= OP_USER_BASE && op != ~0u) {
            // User opcode: params name an OPTIONAL resident block
            // (index ~0u = none), or EXTERNAL_BLOCK for an imported
            // buffer, plus a byte count; payload+8 is the user's
            // argument/result space.
            u32 bidx = param0;
            u32 count = param1;
            unsigned char* blk = (unsigned char*)0;
            if (bidx == EXTERNAL_BLOCK) {
                u64 addr = s_ext[0];
                if (addr == 0ULL || (u64)count > s_ext[1]) {
                    op = ~0u;
                } else {
                    blk = (unsigned char*)addr;
                }
            } else if (bidx != ~0u) {
                // A user op may address a contiguous span that starts at
                // its block, so its byte count is bounded by the end of
                // the pool rather than by one block.
                if (vram_base == 0 || bidx >= vram_blocks
                    || (u64)count > (u64)(vram_blocks - bidx) * (u64)vram_block_bytes) {
                    op = ~0u;
                } else {
                    blk = vram_base + (u64)bidx * vram_block_bytes;
                }
            }
            if (op != ~0u) {
                __shared__ u32 s_user_err;
                __shared__ u32 s_user_yield;
                if (threadIdx.x == 0) { s_user_err = 0u; s_user_yield = 0u; }
                __syncthreads();
#ifdef FLYNNEL_USER_OPS
                u32 e = op == FLW_OP_CALIBRATE
                    ? flw_calibration_op(blk, count,
                                         (volatile unsigned char*)(slot + SLOT_PAYLOAD_OFF + 8),
                                         team_rank, blocks_per_lane)
                    : flynnel_user_op(op, blk, count,
                                      (volatile unsigned char*)(slot + SLOT_PAYLOAD_OFF + 8),
                                      team_rank, blocks_per_lane);
#else
                u32 e = flynnel_user_op(op, blk, count,
                                        (volatile unsigned char*)(slot + SLOT_PAYLOAD_OFF + 8),
                                        team_rank, blocks_per_lane);
#endif
                if (threadIdx.x == 0) {
                    if (e == FLYNNEL_USER_YIELD) s_user_yield = 1u;
                    else if (e != 0u) s_user_err = 1u;
                }
                __syncthreads();
                if (s_user_err) op = ~0u;
                if (s_user_yield) yielded = 1u;
            }
        }
        else if (op != OP_NOP) {
            // Anything the chain did not recognize. Without this a
            // mistyped or out-of-range opcode completes as done and
            // the caller reads the payload it submitted back as a
            // result.
            op = ~0u;
        }
        // OP_NOP does no work and completes.

        __syncthreads();
        __threadfence_system();
        u32 whole_team = 1u;
        if (team_rank != 0u) {
            // This rank's writes are fenced; rank 0 retires the slot once
            // every rank's arrival word carries the hand-off. The next
            // slot comes only from rank 0's next hand-off, so this rank
            // cannot take the same slot twice.
            if (threadIdx.x == 0) arrive[team_rank] = my_handoff;
        } else {
            if (solo == 0u) {
                // Every thread of rank 0 reads a share of the arrival
                // words. Bounded: a rank the driver never scheduled, or
                // one that left on its quantum, must degrade this call to
                // an error rather than hold the lane forever. The deadline
                // is spent in rank 0's own running time, so a pause of the
                // whole context does not retire a slot its team is still
                // running.
                const u64 t_barrier = gtimer();
                wait_clock team_wait;
                wait_start(&team_wait, t_barrier);
                for (;;) {
                    u32 mine = 1u;
                    for (u32 r = 1u + threadIdx.x; r < blocks_per_lane; r += blockDim.x) {
                        if (arrive[r] != my_handoff) mine = 0u;
                    }
                    if (__syncthreads_and(mine)) break;
                    if (threadIdx.x == 0) {
                        s_expired = (wait_spent(&team_wait, s_pause_cutoff) > barrier_deadline_ns) ? 1u : 0u;
                    }
                    __syncthreads();
                    if (s_expired) { whole_team = 0u; break; }
                }
                if (threadIdx.x == 0) {
                    if (team_wait.pauses != 0u) {
                        atomicAdd((u32*)(base + HDR_BARRIER_PAUSES_OFF), team_wait.pauses);
                    }
                    if (whole_team) {
                        // What a healthy team actually costs at this
                        // barrier, the margin the deadline is spending.
                        // Published when it exceeds what this launch has
                        // already published.
                        const u64 waited = gtimer() - t_barrier;
                        const u32 w = (u32)(waited > 0xFFFFFFFFull ? 0xFFFFFFFFull : waited);
                        if (w > wait_reported) {
                            wait_reported = w;
                            atomicMax((u32*)(base + HDR_BARRIER_WAIT_MAX_OFF), w);
                        }
                    } else {
                        // Ring depth at the moment the deadline was
                        // spent. A boundary landing on a trickle shows
                        // one or two; a lane draining a backlog shows a
                        // depth near the ring size. Recorded here
                        // because the host cannot see the ring as it
                        // was once the slot has retired.
                        const u32 h = ld_vol(head);
                        atomicAdd((u32*)(base + HDR_STALL_COUNT_OFF), 1u);
                        atomicMax((u32*)(base + HDR_STALL_MAX_DEPTH_OFF), h - ring_tail);
                    }
                    // Each rank fenced its writes before its arrival
                    // word; this orders the status after all of them.
                    __threadfence_system();
                }
            }
            // A failing op outranks an incomplete team: the op ran and
            // reported, which is the more specific fact. A yielding op
            // keeps its slot: no status and no tail advance, so rank 0
            // takes and hands off the same slot on its next pass.
            if (threadIdx.x == 0 && !(yielded && op != ~0u && whole_team)) {
                st_vol(d_status,
                       (op == ~0u)   ? STATUS_ERR :
                       (!whole_team) ? STATUS_TEAM_INCOMPLETE :
                                       STATUS_DONE);
                __threadfence_system();
                ring_tail += 1u;
                st_vol(tail, ring_tail);
                __threadfence_system();
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // Device-scope atomic on mapped memory: exact among GPU threads
        // (one increment per exiting block; the host divides a lane's
        // count by its team size to know that lane has drained).
        atomicAdd((u32*)(base + HDR_LANE_EXITS_OFF + my_lane * 4ULL), 1u);
        __threadfence_system();
    }
}

// ------------------------------------------------------------- calibration

// Doorbell ping-pong + globaltimer sampling. Round i: wait ping == i,
// record globaltimer into gts[i], answer pong = i. Spin-capped so a
// broken handshake exits long before any watchdog fires.
extern "C" __global__ void flynnel_peer_calib_pong(unsigned char* base, u32 rounds)
{
    volatile u32* ping = (volatile u32*)(base + HDR_CALIB_PING_OFF);
    volatile u32* pong = (volatile u32*)(base + HDR_CALIB_PONG_OFF);
    volatile u64* gts = (volatile u64*)(base + HDR_GTS_OFF);
    u64 spins = 0;
    for (u32 i = 1; i <= rounds; ++i) {
        while (ld_vol(ping) != i)
            if (++spins > 4000000ULL) return;
        gts[i] = gtimer();
        __threadfence_system();
        st_vol(pong, i);
        __threadfence_system();
    }
}

// L2-persistence demonstrator. Every outer pass re-reads the whole HOT
// working set (the same addresses each time, which a persisting
// access-policy window can pin in the set-aside L2) and then streams a
// POLLUTER buffer sized at or above L2, which evicts HOT unless it is
// pinned. The kernel is identical whether or not the stream carries an
// access-policy window; the window is the only variable, so the two
// timings are a fair A/B on L2 persistence. atomicAdd keeps the reads
// from being optimized away.
extern "C" __global__ void flynnel_l2_hammer(
    const unsigned* hot, unsigned hot_len,
    const unsigned* pol, unsigned pol_len,
    unsigned iters, unsigned long long* out)
{
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned stride = gridDim.x * blockDim.x;
    unsigned long long acc = 0;
    for (unsigned it = 0; it < iters; ++it) {
        for (unsigned i = tid; i < hot_len; i += stride) {
            acc += hot[i];
        }
        for (unsigned j = tid; j < pol_len; j += stride) {
            acc += pol[j];
        }
    }
    atomicAdd(out, acc);
}
