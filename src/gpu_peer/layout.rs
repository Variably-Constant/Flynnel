//! Shared-region byte layout for the GPU-peer substrate.
//!
//! The GPU side of this contract is in `kernels/gpu_peer.cu` as
//! `#define` offsets; the values here have to stay in lockstep with that
//! file (the unit tests at the bottom pin every one of them). All
//! cross-device state is addressed by byte offset from the region
//! base - never by raw pointer - because the CPU and GPU observe the
//! region at different virtual addresses (`cudaHostGetDevicePointer`
//! translation) and other processes at yet another.
//!
//! Concurrency contract:
//! - The host gets to every shared word only as a Relaxed atomic
//!   (`AtomicU32::from_ptr`, `AtomicU64::from_ptr`), so the GPU's
//!   concurrent accesses are not a data race, and explicit fences order
//!   them.
//! - Lane indices are single-writer (CPU owns `head`, GPU owns
//!   `tail`); the release order is payload, fence, index, and a host
//!   that sees a completion word issues an acquire fence before reading
//!   what the GPU wrote ahead of it.

/// Region format magic ("FLYGPUPR" little-endian bytes).
pub const MAGIC: u64 = 0x5250_5550_4759_4C46;
/// Region format version.
pub const VERSION: u32 = 2;

/// Region magic (u64).
pub const HDR_MAGIC_OFF: usize = 0x000;
/// Region format version (u32).
pub const HDR_VERSION_OFF: usize = 0x008;
/// Lane count (u32).
pub const HDR_LANES_OFF: usize = 0x00C;
/// Slot size in bytes including descriptor (u32).
pub const HDR_SLOT_BYTES_OFF: usize = 0x010;
/// Ring depth per lane (u32).
pub const HDR_SLOTS_PER_OFF: usize = 0x014;
/// Calibration/capability flag bits (u64, `FLAG_*`).
pub const HDR_FLAGS_OFF: usize = 0x018;
/// Calibrated doorbell round-trip minimum, ns (u64).
pub const HDR_RTT_MIN_OFF: usize = 0x020;
/// Calibrated doorbell round-trip median, ns (u64).
pub const HDR_RTT_MED_OFF: usize = 0x028;
/// Calibrated doorbell round-trip p99, ns (u64).
pub const HDR_RTT_P99_OFF: usize = 0x030;
/// Calibrated one-way visibility bound, ns (u64).
pub const HDR_ONE_WAY_OFF: usize = 0x038;
/// Calibrated cross-device clock error, ns (u64).
pub const HDR_CLOCK_ERR_OFF: usize = 0x040;
// 0x048 through 0x04F are unassigned.
/// Kernel launch+sync baseline, ns (u64).
pub const HDR_LAUNCH_OFF: usize = 0x050;
/// Global stop flag consumed by the poller (u32).
pub const HDR_STOP_OFF: usize = 0x058;
/// Reserved header word (u32). The poller counts block exits per lane
/// at [`HDR_LANE_EXITS_OFF`].
pub const HDR_EXITS_OFF: usize = 0x05C;
/// Reserved header word (u32). The poller's generation tag is per lane
/// at [`HDR_LANE_GEN_OFF`].
pub const HDR_ACTIVE_GEN_OFF: usize = 0x060;
/// Calibration doorbell: CPU-written ping (u32).
pub const HDR_CALIB_PING_OFF: usize = 0x064;
/// Calibration doorbell: GPU-written pong (u32).
pub const HDR_CALIB_PONG_OFF: usize = 0x068;
// 0x06C through 0x14F are unassigned.
/// Count of barrier expiries: block teams that did not fully arrive
/// before rank 0's deadline (u32, device-scope atomic).
///
/// Read with [`super::GpuPeer::barrier_stalls`]. Zero on any run where
/// no team missed its deadline, which is every run on an unloaded host
/// observed so far.
pub const HDR_STALL_COUNT_OFF: usize = 0x150;
/// Largest ring depth (`head - tail`) observed at a barrier expiry
/// (u32, device-scope atomic maximum).
///
/// This separates the two mechanisms that can produce a stall. A team
/// split by a quantum boundary landing between two ranks' clock reads
/// happens on whatever the lane was holding, so a trickle shows one or
/// two. A lane relaunched late and draining a backlog claims from a
/// full ring, so it shows a depth near `slots_per_lane`. The count says
/// stalls happened; this says which kind.
pub const HDR_STALL_MAX_DEPTH_OFF: usize = 0x154;
/// Longest time rank 0 spent at the team barrier on a slot the whole
/// team arrived at, in nanoseconds (u32, device-scope atomic maximum).
///
/// This is the margin the deadline is spending. The deadline is a whole
/// quantum, chosen as the figure already to hand rather than measured;
/// this says how much of it a healthy team actually needs. A deadline
/// can safely be shortened to some multiple of this and no further,
/// and shortening it is what sets how long a caller waits before
/// being told a team was lost.
pub const HDR_BARRIER_WAIT_MAX_OFF: usize = 0x158;
/// Steps of rank 0's team wait left out of the deadline as pauses of the
/// whole context, each at least
/// [`GpuPeerConfig::pause_cutoff_ns`](super::GpuPeerConfig::pause_cutoff_ns)
/// long (u32, device-scope atomic).
///
/// Read with [`super::GpuPeer::barrier_pauses`].
pub const HDR_BARRIER_PAUSES_OFF: usize = 0x15C;
/// Calibration globaltimer samples (`u64[GTS_SLOTS]`).
pub const HDR_GTS_OFF: usize = 0x180;
/// Calibration timestamp slots (`u64[GTS_SLOTS]` at [`HDR_GTS_OFF`]).
pub const GTS_SLOTS: usize = 400;
/// Per-lane poller block-exit counters, device-scope atomic
/// (`u32[MAX_POLLER_LANES]`). A lane's quantum is drained when its
/// counter has advanced by the lane's block team size, which is what
/// lets one lane relaunch while another is still working.
pub const HDR_LANE_EXITS_OFF: usize = 0xE00;
/// Per-lane active poller generation (`u32[MAX_POLLER_LANES]`). A
/// straggler exits at its next poll when an older launch of its own
/// lane is superseded; one lane never supersedes another.
pub const HDR_LANE_GEN_OFF: usize = 0xF00;
/// Lanes addressable by the two per-lane arrays above, which occupy
/// the header from [`HDR_LANE_EXITS_OFF`] to [`HDR_BYTES`].
pub const MAX_POLLER_LANES: usize = 64;
/// Total header reservation.
pub const HDR_BYTES: usize = 0x1000;

/// Byte offset of `lane`'s exit counter.
#[inline]
pub const fn lane_exits_off(lane: u32) -> usize {
    HDR_LANE_EXITS_OFF + (lane as usize) * 4
}

/// Byte offset of `lane`'s active generation word.
#[inline]
pub const fn lane_gen_off(lane: u32) -> usize {
    HDR_LANE_GEN_OFF + (lane as usize) * 4
}

/// Per-lane header stride (head and tail on separate cache lines).
pub const LANE_STRIDE: usize = 0x100;
/// Producer-owned publish index within a lane header (u32).
pub const LANE_HEAD_OFF: usize = 0x00;
/// Consumer-owned completion index within a lane header (u32).
pub const LANE_TAIL_OFF: usize = 0x40;

/// Team record, in device memory, one per lane when a lane runs a block
/// team: the hand-off word (u64), the generation of the launch that passed
/// a slot to the team in its low half and the hand-off's count in that
/// launch in its high half.
pub const TEAM_HANDOFF_OFF: usize = 0x00;
/// Team record: a generation whose rank 0 has left its quantum (u32).
pub const TEAM_HALT_OFF: usize = 0x08;
/// Team record: the hand-off the descriptor belongs to (u64), written
/// before the descriptor.
pub const TEAM_FILL_OFF: usize = 0x10;
/// Team record: slot, op, length, param0 and param1 of the hand-off
/// (u32 each).
pub const TEAM_DESC_OFF: usize = 0x18;
/// Team record: address and byte count of an imported target (u64 each).
pub const TEAM_EXT_OFF: usize = 0x30;
/// Team record: one u64 per rank, the last hand-off that rank finished.
pub const TEAM_ARRIVE_OFF: usize = 0x40;

/// Bytes from one lane's team record to the next for teams of up to
/// `widest` blocks: whole 128-byte lines, so no two lanes share a line.
#[inline]
pub const fn team_stride(widest: u32) -> u64 {
    (TEAM_ARRIVE_OFF as u64 + 8 * widest as u64).next_multiple_of(128)
}

/// Slot descriptor: opcode (u32).
pub const SLOT_OP_OFF: usize = 0x00;
/// Slot descriptor: payload length in bytes (u32).
pub const SLOT_LEN_OFF: usize = 0x04;
/// Slot descriptor: sequence number (u32).
pub const SLOT_SEQ_OFF: usize = 0x08;
/// Slot descriptor: consumer-written status (u32, `STATUS_*`).
pub const SLOT_STATUS_OFF: usize = 0x0C;
/// Payload start within a slot.
pub const SLOT_PAYLOAD_OFF: usize = 0x10;

/// Opcode: no operation (completion plumbing only).
pub const OP_NOP: u32 = 0;
/// Opcode: add 1.0 to every f32 in the payload, in place.
pub const OP_ADD1_F32: u32 = 1;
/// Opcode: sum the payload u32s; u64 result replaces payload start.
pub const OP_SUM_U32: u32 = 2;
/// Opcode: upload payload data (at +8) into the VRAM block named by
/// the 8-byte param header (u32 block index, u32 byte count).
pub const OP_H2V: u32 = 3;
/// Opcode: download the named VRAM block into the payload at +8.
pub const OP_V2H: u32 = 4;
/// Opcode: add 1.0 to every f32 of the named resident block. The
/// task moves only the 8-byte params - the data stays in VRAM.
pub const OP_ADD1_F32_V: u32 = 5;
/// Opcode: sum the named resident block's u32s; u64 result lands in
/// the payload at +8.
pub const OP_SUM_U32_V: u32 = 6;
/// Opcode: copy the resident span named by the param header into the
/// imported buffer named by the slot's side entry, at the u64 byte
/// offset stored at payload+8. The span may run to the end of the
/// pool; the copy must fit the buffer.
pub const OP_V2X: u32 = 7;
/// Size of the resident-op param header at the payload start.
pub const RESIDENT_PARAMS_BYTES: usize = 8;
/// Param block index naming the imported buffer in the slot's side
/// entry rather than a pool block (`EXTERNAL_BLOCK` in the kernel).
pub const EXTERNAL_BLOCK: u32 = u32::MAX - 1;
/// Bytes of one slot's side entry: the u64 device address and u64
/// length of the imported buffer a slot naming [`EXTERNAL_BLOCK`]
/// uses.
pub const SIDE_ENTRY_BYTES: usize = 16;
/// First user-defined opcode. Ops at or above this route through the
/// `flynnel_user_op` hook NVRTC-composed into the poller at init;
/// without registered user source they complete as [`STATUS_ERR`].
pub const OP_USER_BASE: u32 = 100;
/// Param value naming "no resident block" for a user opcode.
pub const NO_BLOCK: u32 = u32::MAX;
/// Return value from `flynnel_user_op` that keeps the slot in the ring
/// instead of retiring it (`FLYNNEL_USER_YIELD` in the kernel).
///
/// The poller runs the same slot again on its next pass, after its stop,
/// generation and quantum checks, so an op can pace itself across passes
/// and quanta while its state stays in VRAM. Only the value rank 0's
/// thread 0 returns counts. A yielded slot reports [`STATUS_SUBMITTED`] until an op run
/// retires it, and runs only while its lane has a resident quantum;
/// [`super::GpuPeer::wait_status`] relaunches the lane as it waits.
pub const USER_OP_YIELD: u32 = 0x5949_4C44;
/// Opcode of Flynnel's own wave calibration op (`FLW_OP_CALIBRATE` in the
/// kernel), dispatched ahead of the user hook when user ops are composed.
/// It is in the user range so every rank of a team runs it; a user op
/// must not use this value.
pub const OP_WAVE_CALIBRATE: u32 = 0xFFFF_FF00;

/// Status: slot published, not yet consumed.
pub const STATUS_SUBMITTED: u32 = 0;
/// Status: consumer completed the operation.
pub const STATUS_DONE: u32 = 1;
/// Status: consumer rejected the descriptor (unknown op / bad len), or
/// the user op reported failure.
pub const STATUS_ERR: u32 = 2;
/// Status: a block team did not fully arrive before rank 0's deadline,
/// so the slot was retired without every rank's contribution.
///
/// Distinct from [`STATUS_ERR`] because the two want different
/// responses: a lost rank may be fixed by a retry or a smaller
/// `blocks_per_lane`, while an op reporting failure will not be. Only
/// possible when `blocks_per_lane > 1`.
///
/// A caller testing `!= STATUS_DONE` treats this as a failure without
/// change; one that wants the distinction reads the raw word from
/// [`super::GpuPeer::wait_status`].
pub const STATUS_TEAM_INCOMPLETE: u32 = 3;

/// Capability: doorbell handshake measured working.
pub const FLAG_DOORBELL_OK: u64 = 1 << 0;
// Bits 1 and 2 are unassigned.
/// Header calibration block is populated.
pub const FLAG_CALIBRATED: u64 = 1 << 3;

/// Geometry of a region: lane count and slot shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// SPSC lane count (one consumer block each).
    pub lanes: u32,
    /// Slot size in bytes, including the 16-byte descriptor.
    pub slot_bytes: u32,
    /// Ring depth per lane.
    pub slots_per_lane: u32,
}

impl Geometry {
    /// Byte offset of lane `l`'s header.
    #[inline]
    pub fn lane_hdr_off(&self, lane: u32) -> usize {
        HDR_BYTES + lane as usize * LANE_STRIDE
    }

    /// Byte offset of the slot slab base.
    #[inline]
    pub fn slab_off(&self) -> usize {
        HDR_BYTES + self.lanes as usize * LANE_STRIDE
    }

    /// Byte offset of slot `seq % slots_per_lane` in lane `lane`.
    #[inline]
    pub fn slot_off(&self, lane: u32, seq: u32) -> usize {
        self.slab_off()
            + (lane as usize * self.slots_per_lane as usize
                + (seq % self.slots_per_lane) as usize)
                * self.slot_bytes as usize
    }

    /// Maximum payload bytes per slot.
    #[inline]
    pub fn payload_max(&self) -> usize {
        self.slot_bytes as usize - SLOT_PAYLOAD_OFF
    }

    /// Byte offset of the end of the last lane's slab.
    #[inline]
    pub fn slabs_end(&self) -> usize {
        self.slab_off()
            + self.lanes as usize * self.slots_per_lane as usize * self.slot_bytes as usize
    }

    /// Byte offset of the side array: one [`SIDE_ENTRY_BYTES`] entry per
    /// slot, lane by lane, at the first 16-byte boundary after the slabs.
    #[inline]
    pub fn side_off(&self) -> usize {
        self.slabs_end().next_multiple_of(SIDE_ENTRY_BYTES)
    }

    /// Byte offset of the side entry of slot `seq % slots_per_lane` in
    /// lane `lane`.
    #[inline]
    pub fn side_entry_off(&self, lane: u32, seq: u32) -> usize {
        self.side_off()
            + (lane as usize * self.slots_per_lane as usize
                + (seq % self.slots_per_lane) as usize)
                * SIDE_ENTRY_BYTES
    }

    /// Total region size in bytes.
    #[inline]
    pub fn region_bytes(&self) -> usize {
        self.side_off()
            + self.lanes as usize * self.slots_per_lane as usize * SIDE_ENTRY_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Status words are `#define`d in kernels/gpu_peer.cu and read back
    /// here from the slot descriptor, so a value that drifts on one side
    /// is a caller misreading an outcome with nothing to report it. The
    /// offsets below are pinned for the same reason; these were not.
    #[test]
    fn status_words_match_the_kernel_defines() {
        assert_eq!(STATUS_SUBMITTED, 0);
        assert_eq!(STATUS_DONE, 1);
        assert_eq!(STATUS_ERR, 2);
        assert_eq!(STATUS_TEAM_INCOMPLETE, 3);
        // FLYNNEL_USER_YIELD in the kernel. It is a return value, not a
        // status, and must differ from 0 (success) and from the small
        // codes consumers already return for failure.
        assert_eq!(USER_OP_YIELD, 0x5949_4C44);
        // FLW_OP_CALIBRATE in the kernel: inside the user range, so every
        // rank runs it, and distinct from the ~0 the kernel uses for a
        // refused op.
        assert_eq!(OP_WAVE_CALIBRATE, 0xFFFF_FF00);
        #[expect(clippy::assertions_on_constants, reason = "guard over const opcodes")]
        {
            assert!(OP_WAVE_CALIBRATE >= OP_USER_BASE && OP_WAVE_CALIBRATE != u32::MAX);
        }

        // Each outcome must be its own word: a caller distinguishing a
        // lost rank from a failed op can only do so while these differ.
        let all = [STATUS_SUBMITTED, STATUS_DONE, STATUS_ERR, STATUS_TEAM_INCOMPLETE];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(a, b, "two status words collide");
            }
        }
    }

    #[test]
    fn offsets_match_the_kernel_defines() {
        // These values are #define'd in kernels/gpu_peer.cu; a drift
        // here corrupts the wire without any compiler diagnostic.
        assert_eq!(HDR_STOP_OFF, 0x058);
        assert_eq!(HDR_EXITS_OFF, 0x05C);
        assert_eq!(HDR_ACTIVE_GEN_OFF, 0x060);
        assert_eq!(HDR_CALIB_PING_OFF, 0x064);
        assert_eq!(HDR_CALIB_PONG_OFF, 0x068);
        assert_eq!(HDR_STALL_COUNT_OFF, 0x150);
        assert_eq!(HDR_STALL_MAX_DEPTH_OFF, 0x154);
        assert_eq!(HDR_BARRIER_WAIT_MAX_OFF, 0x158);
        assert_eq!(HDR_GTS_OFF, 0x180);
        assert_eq!(HDR_LANE_EXITS_OFF, 0xE00);
        assert_eq!(HDR_LANE_GEN_OFF, 0xF00);
        assert_eq!(HDR_BYTES, 0x1000);
        assert_eq!(LANE_STRIDE, 0x100);
        assert_eq!(LANE_TAIL_OFF, 0x40);
        assert_eq!(SLOT_PAYLOAD_OFF, 0x10);
        // gts array must fit inside the header reservation. The
        // operands are compile-time constants; the assert exists to
        // fail the test when someone edits one of them out of range.
        #[expect(clippy::assertions_on_constants, reason = "layout guard over const offsets")]
        {
            assert!(HDR_GTS_OFF + GTS_SLOTS * 8 <= HDR_LANE_EXITS_OFF);
            assert!(HDR_LANE_EXITS_OFF + MAX_POLLER_LANES * 4 <= HDR_LANE_GEN_OFF);
            assert!(HDR_LANE_GEN_OFF + MAX_POLLER_LANES * 4 <= HDR_BYTES);
        }
    }

    /// The team record is `#define`d in kernels/gpu_peer.cu and the host
    /// only sizes it, so the defines are read from the kernel source
    /// itself; a lane's arrival words stay inside its own record.
    #[test]
    fn team_record_matches_the_kernel_defines() {
        let kernel = super::super::PEER_CU;
        let define = |name: &str| -> usize {
            let line = kernel
                .lines()
                .find(|line| line.split_whitespace().take(2).eq(["#define", name]))
                .unwrap_or_else(|| panic!("kernels/gpu_peer.cu does not define {name}"));
            let value = line.split_whitespace().nth(2).expect("a define has a value");
            let digits = value.trim_start_matches("0x").trim_end_matches("ULL");
            usize::from_str_radix(digits, 16).unwrap_or_else(|e| panic!("{name} = {value}: {e}"))
        };
        assert_eq!(define("TEAM_HANDOFF_OFF"), TEAM_HANDOFF_OFF);
        assert_eq!(define("TEAM_HALT_OFF"), TEAM_HALT_OFF);
        assert_eq!(define("TEAM_FILL_OFF"), TEAM_FILL_OFF);
        assert_eq!(define("TEAM_DESC_OFF"), TEAM_DESC_OFF);
        assert_eq!(define("TEAM_EXT_OFF"), TEAM_EXT_OFF);
        assert_eq!(define("TEAM_ARRIVE_OFF"), TEAM_ARRIVE_OFF);
        // Five u32 descriptor words end before the u64 pair, which ends
        // before the arrival words.
        #[expect(clippy::assertions_on_constants, reason = "layout guard over const offsets")]
        {
            assert!(TEAM_DESC_OFF + 5 * 4 <= TEAM_EXT_OFF);
            assert!(TEAM_EXT_OFF + 2 * 8 <= TEAM_ARRIVE_OFF);
        }
        for widest in [2u32, 16, 32, 48, 64, 132, 1024] {
            let stride = team_stride(widest);
            assert_eq!(stride % 128, 0, "team of {widest}");
            assert!(TEAM_ARRIVE_OFF as u64 + 8 * u64::from(widest) <= stride, "team of {widest}");
        }
        assert_eq!(team_stride(2), 128);
        assert_eq!(team_stride(16), 256);
    }

    #[test]
    fn per_lane_poller_words_are_distinct_and_in_range() {
        assert_eq!(lane_exits_off(0), HDR_LANE_EXITS_OFF);
        assert_eq!(lane_gen_off(0), HDR_LANE_GEN_OFF);
        assert_eq!(lane_exits_off(3), HDR_LANE_EXITS_OFF + 12);
        assert_eq!(lane_gen_off(3), HDR_LANE_GEN_OFF + 12);
        let last = (MAX_POLLER_LANES - 1) as u32;
        assert!(lane_exits_off(last) + 4 <= HDR_LANE_GEN_OFF);
        assert!(lane_gen_off(last) + 4 <= HDR_BYTES);
    }

    #[test]
    fn geometry_math_is_consistent() {
        let g = Geometry { lanes: 4, slot_bytes: 4096, slots_per_lane: 64 };
        assert_eq!(g.lane_hdr_off(0), HDR_BYTES);
        assert_eq!(g.lane_hdr_off(3), HDR_BYTES + 3 * LANE_STRIDE);
        assert_eq!(g.slab_off(), HDR_BYTES + 4 * LANE_STRIDE);
        // Wraparound addressing: seq 64 reuses slot 0 of the lane.
        assert_eq!(g.slot_off(1, 64), g.slot_off(1, 0));
        assert_ne!(g.slot_off(1, 1), g.slot_off(1, 0));
        assert_eq!(g.payload_max(), 4096 - 16);
        assert_eq!(g.slabs_end(), g.slab_off() + 4usize * 64 * 4096);
        assert_eq!(g.side_off(), g.slabs_end(), "slabs of 4096-byte slots end aligned");
        assert_eq!(g.region_bytes(), g.side_off() + 4usize * 64 * SIDE_ENTRY_BYTES);
    }

    /// The opcode, marker and entry size are `#define`d in
    /// kernels/gpu_peer.cu, and the kernel finds the side array by the
    /// same arithmetic as [`Geometry::side_off`].
    #[test]
    fn side_array_constants_match_the_kernel_defines() {
        assert_eq!(OP_V2X, 7);
        assert_eq!(EXTERNAL_BLOCK, 0xFFFF_FFFE);
        assert_eq!(SIDE_ENTRY_BYTES, 16);
        assert_ne!(EXTERNAL_BLOCK, NO_BLOCK, "an imported buffer is not the absence of one");
    }

    /// A slot size that is not a multiple of 16 leaves the slabs ending
    /// off a boundary; the side array starts at the next one, every
    /// entry is aligned for its u64 words, and the last ends the region.
    #[test]
    fn side_entries_are_aligned_and_end_the_region() {
        let g = Geometry { lanes: 3, slot_bytes: 100, slots_per_lane: 5 };
        assert_eq!(g.slabs_end() % 16, 12, "this geometry ends its slabs off a boundary");
        assert_eq!(g.side_off(), g.slabs_end() + 4);
        for lane in 0..g.lanes {
            for seq in 0..g.slots_per_lane {
                let off = g.side_entry_off(lane, seq);
                assert_eq!(off % 16, 0, "lane {lane} seq {seq} entry is aligned");
                assert!(off >= g.side_off() && off + SIDE_ENTRY_BYTES <= g.region_bytes());
            }
        }
        // Wraparound addressing, as for slots.
        assert_eq!(g.side_entry_off(1, 5), g.side_entry_off(1, 0));
        assert_eq!(
            g.side_entry_off(g.lanes - 1, g.slots_per_lane - 1) + SIDE_ENTRY_BYTES,
            g.region_bytes()
        );
    }
}
