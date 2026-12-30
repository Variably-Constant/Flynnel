//! Work on the running GPU peer: ops on its lanes, memory resident on the
//! device, the poller, L2 persistence and the device's memory.
//!
//! Everything here acts on the one peer New-FlynnelGpuPeer started. A
//! ticket and a resident buffer have the epoch of the peer that made
//! them, and a call naming one from a peer since removed is refused,
//! because the crate's handles have no peer of their own and a block
//! index read against another peer's pool is another caller's memory.
//!
//! Tickets on a lane are reaped in the order they were submitted, which
//! is the crate's rule, so Wait-FlynnelGpuOp waits on a lane's oldest
//! ticket and names it when given another. The slot-path copies
//! (-ThroughSlot) submit and reap a ticket of their own, so they are
//! refused while any ticket is outstanding or the poller is paused,
//! either of which would leave that ticket unreaped and the lane unable
//! to reap again.

use pwrs::prelude::*;

use flynnel::gpu_peer::layout::{
    OP_ADD1_F32, OP_ADD1_F32_V, OP_NOP, OP_SUM_U32, OP_SUM_U32_V, STATUS_DONE, STATUS_ERR,
    STATUS_TEAM_INCOMPLETE,
};
use flynnel::gpu_peer::{GpuPeerError, RecipeHostWork, RecipePin, RecipeStep, ResidentHandle, Ticket};

use crate::gpupeer::{Running, peer_err, with_running};
use crate::host::arg_err;
use crate::numbers::{NumberType, bytes_of, bytes_when_given, write_numbers};
use crate::validate::{above_zero_u32, above_zero_u64};

// ---------------------------------------------------------------------
// Ops on the lanes
// ---------------------------------------------------------------------

/// The built-in ops a payload can be submitted to.
#[psenum(name = "Flynnel.GpuOp")]
#[derive(Clone, Copy, Default)]
pub enum GpuOpKind {
    /// Does nothing and completes: the round trip alone.
    #[default]
    Nop,
    /// Adds one to every 32-bit float in the payload, in place.
    Add1F32,
    /// Sums the payload as 32-bit unsigned integers; the 64-bit sum
    /// lands in the first eight bytes of the result.
    SumU32,
}

impl GpuOpKind {
    fn code(self) -> u32 {
        match self {
            GpuOpKind::Nop => OP_NOP,
            GpuOpKind::Add1F32 => OP_ADD1_F32,
            GpuOpKind::SumU32 => OP_SUM_U32,
        }
    }

    /// The op's name as PowerShell spells the enum value.
    fn name(self) -> &'static str {
        match self {
            GpuOpKind::Nop => "Nop",
            GpuOpKind::Add1F32 => "Add1F32",
            GpuOpKind::SumU32 => "SumU32",
        }
    }
}

/// The built-in ops that work on a resident buffer in place.
#[psenum(name = "Flynnel.GpuResidentOp")]
#[derive(Clone, Copy, Default)]
pub enum GpuResidentOpKind {
    /// Adds one to every 32-bit float in the buffer.
    #[default]
    Add1F32,
    /// Sums the buffer as 32-bit unsigned integers; the 64-bit sum
    /// lands at bytes 8 to 16 of the result.
    SumU32,
}

impl GpuResidentOpKind {
    fn code(self) -> u32 {
        match self {
            GpuResidentOpKind::Add1F32 => OP_ADD1_F32_V,
            GpuResidentOpKind::SumU32 => OP_SUM_U32_V,
        }
    }

    /// The op's name as PowerShell spells the enum value.
    fn name(self) -> &'static str {
        match self {
            GpuResidentOpKind::Add1F32 => "Add1F32",
            GpuResidentOpKind::SumU32 => "SumU32",
        }
    }
}

/// How a slot ended.
#[psenum(name = "Flynnel.GpuOpStatus")]
#[derive(Clone, Copy, Default)]
pub enum GpuOpStatusKind {
    /// The op ran and wrote its result.
    #[default]
    Done,
    /// The op refused its payload or failed; its result is not valid.
    Failed,
    /// A lane served by a team of blocks did not assemble the whole team
    /// at its barrier before the deadline.
    TeamIncomplete,
}

/// One submitted op, which a wait names.
#[psclass(name = "Flynnel.GpuTicket")]
#[derive(Clone, Default)]
pub struct GpuTicket {
    /// The peer it belongs to. A ticket from a peer since removed is
    /// refused.
    pub epoch: u64,
    /// The lane it is on.
    pub lane: u32,
    /// Its place on that lane, in submission order.
    pub seq: u32,
}

/// What a waited-on op produced.
#[psclass(name = "Flynnel.GpuOpResult")]
#[derive(Clone, Default)]
pub struct GpuOpResult {
    /// The lane it ran on.
    pub lane: u32,
    /// Its place on that lane.
    pub seq: u32,
    /// How its slot ended.
    pub status: GpuOpStatusKind,
    /// The first ResultBytes of the slot's payload as the op left it,
    /// empty when none were asked for. Not a valid result unless Status
    /// is Done.
    pub result: Vec<u8>,
}

/// Refuses a ticket from another peer.
pub(crate) fn check_epoch(run: &Running, epoch: u64, what: &str) -> PsResult<()> {
    if epoch == run.epoch {
        return Ok(());
    }
    Err(arg_err(format!(
        "this {what} belongs to GPU peer {epoch} and the running peer is {}; it was made by a \
         peer since removed, and its block or slot means nothing to this one",
        run.epoch
    ))
    .terminating())
}

/// The handle of a resident buffer a resident op may run on: one of the
/// running peer's, no longer than the one block the device kernel takes.
fn resident_for_op(
    run: &Running,
    id: u64,
    epoch: u64,
) -> PsResult<flynnel::gpu_peer::ResidentHandle> {
    check_epoch(run, epoch, "resident buffer")?;
    let handle = run.resident(id)?;
    if handle.len() > run.block_bytes() {
        return Err(arg_err(format!(
            "a resident op works on one block of {} bytes and this buffer has {}; the device \
             kernel refuses a longer one",
            run.block_bytes(),
            handle.len()
        ))
        .terminating());
    }
    Ok(handle)
}

/// The handle of one of the running peer's resident buffers.
pub(crate) fn resident_of(run: &Running, id: u64, epoch: u64) -> PsResult<ResidentHandle> {
    check_epoch(run, epoch, "resident buffer")?;
    run.resident(id)
}

/// Submits a payload to one of the peer's built-in ops, or a built-in
/// op to a resident buffer, and returns the ticket a wait names.
///
/// Only the built-in ops that read nothing but their own payload are
/// offered. The copy ops get to any block of the resident pool by index,
/// so they are what New-, Write- and Read-FlynnelGpuResident do, under
/// the checks those make.
///
/// A payload goes to the next lane with a free slot; an op on a resident
/// buffer goes on that buffer's lane, after everything already queued
/// there. The ticket must be waited on with Wait-FlynnelGpuOp, which
/// also frees its slot.
///
/// -UserOp runs an op from the source or PTX the peer's config gave it, with
/// the payload as its arguments. With -Resident the op receives that buffer
/// as its block and its length as its count, and runs on its lane unless -Lane
/// names another; with neither, it takes the next free lane and no block. A
/// result the op writes at its payload's byte 0 is at byte 8 of what
/// Wait-FlynnelGpuOp -ResultBytes reads.
///
/// # Examples
///
/// `$t = Submit-FlynnelGpuOp -Op SumU32 -Payload ([uint32[]](1, 2))`
///
/// `Submit-FlynnelGpuOp -Resident $buf -ResidentOp Add1F32 | Wait-FlynnelGpuOp`
///
/// `Submit-FlynnelGpuOp -UserOp 100 -Resident $buf -Payload $args | Wait-FlynnelGpuOp`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Submit",
    noun = "FlynnelGpuOp",
    alias = "Submit-FlyGpuOp",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuTicket"]
)]
#[derive(Default)]
pub struct SubmitFlynnelGpuOp {
    /// The op a payload goes to.
    #[param(position = 0)]
    pub op: GpuOpKind,
    /// The array of numbers the op reads and writes in place, all of one
    /// type. At most the slot's payload size in bytes, which is SlotBytes
    /// less sixteen. Unset for Nop.
    #[param(position = 1)]
    pub payload: PsObject,
    /// A resident buffer to run ResidentOp on without moving it, in place
    /// of a payload. With UserOp, the buffer the op receives as its block.
    #[param]
    pub resident: Option<GpuResident>,
    /// The op a resident buffer goes to.
    #[param]
    pub resident_op: Option<GpuResidentOpKind>,
    /// A user op the peer's config composed, in place of Op, with the
    /// payload as its arguments.
    #[param]
    pub user_op: Option<u32>,
    /// The lane a user op runs on, in place of its buffer's lane or the next
    /// free one, taken modulo the lane count.
    #[param]
    pub lane: Option<u32>,
}

/// Refuses a call that needs user ops on a peer that composed none, whose
/// ticket could only fail.
fn check_user_ops(run: &Running) -> PsResult<()> {
    if run.peer.user_ops_composed() {
        return Ok(());
    }
    Err(arg_err(
        "this peer composed no user ops; start it from a config with -UserOpsCuda, -UserOpsPtx or \
         -UserOpsNative",
    )
    .terminating())
}

/// Submits to a user op and writes its ticket.
fn submit_user_op(
    ps: &Pipeline<'_>,
    op: u32,
    resident: Option<GpuResident>,
    lane: Option<u32>,
    args: &[u8],
) -> PsResult<()> {
    with_running(|run| check_user_ops(run))?;
    let target = match &resident {
        Some(r) => format!("resident buffer {}", r.id),
        None => String::from("the GPU peer's lanes"),
    };
    if !ps.should_process(&target, &format!("submit {} bytes of arguments to user op {op}", args.len()))? {
        return Ok(());
    }
    let ticket = with_running(|run| {
        check_user_ops(run)?;
        let handle = match &resident {
            Some(r) => Some(resident_of(run, r.id, r.epoch)?),
            None => None,
        };
        let ticket = match lane {
            Some(chosen) => run.peer.submit_user_on_lane(op, handle.as_ref(), args, chosen),
            None => run.peer.submit_user(op, handle.as_ref(), args),
        }
        .map_err(peer_err)?;
        run.outstanding_push(ticket);
        Ok(GpuTicket { epoch: run.epoch, lane: ticket.lane, seq: ticket.seq })
    })?;
    ps.write(ticket)
}

impl Cmdlet for SubmitFlynnelGpuOp {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let payload = bytes_when_given(&self.payload, "-Payload")?;
        let op = self.op;
        if let Some(user_op) = self.user_op {
            if self.resident_op.is_some() {
                return Err(arg_err("UserOp and ResidentOp each name the op to run, so give one").terminating());
            }
            return submit_user_op(ps, user_op, self.resident.take(), self.lane, &payload);
        }
        if self.lane.is_some() {
            return Err(arg_err("Lane goes with UserOp; a built-in op's lane follows its buffer or its free slot").terminating());
        }
        let on_resident = match (self.resident.take(), self.resident_op) {
            (Some(r), Some(rop)) => Some((r, rop)),
            (None, None) => None,
            _ => {
                return Err(arg_err(
                    "Resident and ResidentOp go together: one names the buffer and the other \
                     the op to run on it",
                )
                .terminating());
            }
        };
        let (target, action) = match &on_resident {
            Some((r, rop)) => {
                let (id, epoch) = (r.id, r.epoch);
                with_running(|run| {
                    resident_for_op(run, id, epoch)?;
                    Ok(())
                })?;
                (
                    format!("resident buffer {id}"),
                    format!("run {} on it in place", rop.name()),
                )
            }
            None => {
                with_running(|_run| Ok(()))?;
                (
                    String::from("the GPU peer's next free lane"),
                    format!("submit {} bytes to {}", payload.len(), op.name()),
                )
            }
        };
        if !ps.should_process(&target, &action)? {
            return Ok(());
        }
        let ticket = with_running(|run| {
            let ticket = match on_resident {
                Some((r, rop)) => {
                    let handle = resident_for_op(run, r.id, r.epoch)?;
                    run.peer.submit_resident(rop.code(), &handle).map_err(peer_err)?
                }
                None => run.peer.submit(op.code(), &payload).map_err(peer_err)?,
            };
            run.outstanding_push(ticket);
            Ok(GpuTicket {
                epoch: run.epoch,
                lane: ticket.lane,
                seq: ticket.seq,
            })
        })?;
        ps.write(ticket)
    }
}

/// Waits for a submitted op, reads its result and frees its slot.
///
/// Tickets on a lane are freed in submission order, so the ticket waited
/// on must be its lane's oldest outstanding one; a later one is refused
/// and the refusal names the one to wait on first. The wait spins one
/// processor until the slot completes or the timeout passes.
///
/// ResultBytes reads that many bytes of the slot's payload as the op
/// left it, before the slot is freed. A failed slot is still freed: it
/// completed, and keeping it would stop the lane.
///
/// # Examples
///
/// `$t | Wait-FlynnelGpuOp -ResultBytes 8`
///
/// `Wait-FlynnelGpuOp -Ticket $t -TimeoutMs 500`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Wait",
    noun = "FlynnelGpuOp",
    alias = "Wait-FlyGpuOp",
    output = ["Flynnel.GpuOpResult"]
)]
#[derive(Default)]
pub struct WaitFlynnelGpuOp {
    /// The ticket to wait on.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub ticket: GpuTicket,
    /// How long to wait. Five seconds when unset.
    #[param]
    pub timeout_ms: Option<u32>,
    /// Bytes of the result to read. None when unset.
    #[param]
    pub result_bytes: Option<u32>,
}

impl Cmdlet for WaitFlynnelGpuOp {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let t = self.ticket.clone();
        let timeout = std::time::Duration::from_millis(u64::from(self.timeout_ms.unwrap_or(5000)));
        let want = self.result_bytes.unwrap_or(0) as usize;
        let row = with_running(|run| {
            check_epoch(run, t.epoch, "ticket")?;
            let ticket = Ticket {
                lane: t.lane,
                seq: t.seq,
            };
            run.check_oldest(ticket)?;
            let status = run.peer.wait_status(ticket, timeout).map_err(peer_err)?;
            let mut result = vec![0u8; want];
            if want > 0 {
                run.peer.read_result(ticket, &mut result).map_err(peer_err)?;
            }
            run.peer.reap(ticket).map_err(peer_err)?;
            run.outstanding_pop(ticket);
            Ok(GpuOpResult {
                lane: t.lane,
                seq: t.seq,
                status: match status {
                    STATUS_DONE => GpuOpStatusKind::Done,
                    STATUS_TEAM_INCOMPLETE => GpuOpStatusKind::TeamIncomplete,
                    STATUS_ERR => GpuOpStatusKind::Failed,
                    other => {
                        return Err(PsError::new(
                            ErrorCategory::InvalidResult,
                            "FlynnelGpuPeer",
                            format!(
                                "the slot ended with status word {other}, which this module does \
                                 not know; the slot was freed"
                            ),
                        )
                        .terminating());
                    }
                },
                result,
            })
        })?;
        ps.write(row)
    }
}

/// Whether a submitted op has completed, without waiting.
///
/// This only reads: a lane whose poller has gone idle is not relaunched
/// by it, so polling this alone can wait forever. Wait-FlynnelGpuOp
/// relaunches the lane as it waits.
///
/// # Examples
///
/// `Test-FlynnelGpuOp -Ticket $t`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Test",
    noun = "FlynnelGpuOp",
    alias = "Test-FlyGpuOp",
    output = ["System.Boolean"]
)]
#[derive(Default)]
pub struct TestFlynnelGpuOp {
    /// The ticket to look at.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub ticket: GpuTicket,
}

impl Cmdlet for TestFlynnelGpuOp {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let t = self.ticket.clone();
        let done = with_running(|run| {
            check_epoch(run, t.epoch, "ticket")?;
            Ok(run.peer.is_done(Ticket {
                lane: t.lane,
                seq: t.seq,
            }))
        })?;
        ps.write(done)
    }
}

/// One lane of the running peer.
#[psclass(name = "Flynnel.GpuLane")]
#[derive(Clone, Default)]
pub struct GpuLane {
    /// The lane.
    pub lane: u32,
    /// Blocks serving it, after the peer clamped the width it was asked
    /// for to the device's multiprocessor count.
    pub team_size: u32,
    /// Tickets submitted on it through this module and not yet waited on.
    pub outstanding: u32,
    /// The oldest of them, which is the one a wait has to name next.
    pub oldest_seq: Option<u32>,
}

/// The running peer's lanes: the team serving each, and the tickets
/// waiting on it.
///
/// # Examples
///
/// `Get-FlynnelGpuLane`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelGpuLane",
    alias = "Get-FlyGpuLane",
    supports_paging,
    output = ["Flynnel.GpuLane"]
)]
#[derive(Default)]
pub struct GetFlynnelGpuLane {}

impl Cmdlet for GetFlynnelGpuLane {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let rows = with_running(|run| Ok(run.lane_rows()))?;
        crate::paging::write_paged(ps, rows)
    }
}

// ---------------------------------------------------------------------
// Memory resident on the device
// ---------------------------------------------------------------------

/// A buffer stored in the peer's resident pool.
#[psclass(name = "Flynnel.GpuResident")]
#[derive(Clone, Default)]
pub struct GpuResident {
    /// The peer it belongs to.
    pub epoch: u64,
    /// Its name in this module's registry.
    pub id: u64,
    /// The lane every op on it runs on, so ops on one buffer run in the
    /// order they were submitted.
    pub lane: u32,
    /// Bytes stored.
    pub bytes: u64,
    /// Whether it was copied in through a slot, one block at most, or in
    /// bulk.
    pub through_slot: bool,
    /// Whether it is a buffer another API exported, mapped by
    /// Import-FlynnelGpuBuffer, rather than blocks of the pool.
    pub imported: bool,
    /// Whether it was made with -Shared, so every other shared buffer of
    /// the same bytes on this peer is the same blocks.
    pub shared: bool,
    /// The user op New-FlynnelGpuRecipe computed it with. Null for a buffer
    /// that was copied in.
    pub recipe_op: Option<u32>,
}

/// Refuses a slot-path copy the lane could not reap after.
fn check_slot_path(run: &Running, len: usize) -> PsResult<()> {
    if run.peer.poller_paused() {
        return Err(arg_err(
            "the poller is paused, and a slot copy waits on a slot only the poller retires; \
             Resume-FlynnelGpuPoller first",
        )
        .terminating());
    }
    let pending = run.outstanding_total();
    if pending > 0 {
        return Err(arg_err(format!(
            "{pending} ticket(s) are outstanding; a slot copy reaps a ticket of its own and a lane \
             reaps only in order, so wait on them first"
        ))
        .terminating());
    }
    if !len.is_multiple_of(4) {
        return Err(arg_err(format!(
            "a slot copy moves whole 32-bit words and {len} bytes is not a multiple of four; pad \
             it, or leave out -ThroughSlot for a byte-exact bulk copy"
        ))
        .terminating());
    }
    let cap = run.slot_copy_max();
    if len > cap {
        return Err(arg_err(format!(
            "a slot copy takes at most {cap} bytes, the smaller of one block and a slot's \
             payload less its eight-byte header; leave out -ThroughSlot for a bulk copy"
        ))
        .terminating());
    }
    Ok(())
}

/// Copies bytes into the peer's resident pool and returns the buffer.
///
/// By default the copy is bulk: as many contiguous blocks as the data
/// needs, byte-exact, on the peer's wide stream. -Lane puts the buffer on
/// a lane of your choosing; otherwise its lane follows its first block.
///
/// -ThroughSlot copies through a lane's slot instead, one block at most,
/// in whole 32-bit words. It is refused while any ticket is outstanding
/// or the poller is paused, because it reaps a ticket of its own.
/// -NoWait with it returns before the copy lands: the buffer is written
/// first and then the copy's ticket, which has to be waited on before any
/// other ticket on that lane, and ops submitted on the buffer after it
/// run after the copy.
///
/// The buffer holds its blocks until Remove-FlynnelGpuResident frees them
/// or the peer is removed.
///
/// # Examples
///
/// `$buf = New-FlynnelGpuResident -Data ([float[]](1.5, 2.5, 3.5))`
///
/// `New-FlynnelGpuResident -Data $bytes -Lane 2`
///
/// `$buf, $copy = New-FlynnelGpuResident -Data $bytes -ThroughSlot -NoWait`
///
/// `$a = New-FlynnelGpuResident -Data $matrix -Shared`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelGpuResident",
    alias = "New-FlyGpuResident",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuResident", "Flynnel.GpuTicket"]
)]
#[derive(Default)]
pub struct NewFlynnelGpuResident {
    /// The array of numbers to store, all of one type.
    #[param(mandatory, position = 0)]
    pub data: PsObject,
    /// The lane ops on the buffer run on. A bulk copy only.
    #[param]
    pub lane: Option<u32>,
    /// Copy through a slot rather than in bulk.
    #[param]
    pub through_slot: bool,
    /// With -ThroughSlot, return before the copy lands, writing its
    /// ticket after the buffer.
    #[param]
    pub no_wait: bool,
    /// Share the blocks with every other -Shared buffer of the same bytes
    /// on this peer, so only the first copy crosses the bus. Each buffer
    /// is removed on its own, and the blocks go back with the last;
    /// Write-FlynnelGpuResident refuses the blocks while another buffer
    /// shares them.
    #[param]
    pub shared: bool,
}

impl Cmdlet for NewFlynnelGpuResident {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let data = bytes_of(&self.data, "-Data")?;
        let lane = self.lane;
        let through_slot = self.through_slot;
        let no_wait = self.no_wait;
        let shared = self.shared;
        if shared && (no_wait || lane.is_some()) {
            return Err(arg_err(
                "a shared buffer copies before it returns and runs on the lane its first copy used, \
                 so -NoWait and -Lane do not go with -Shared",
            )
            .terminating());
        }
        if no_wait && !through_slot {
            return Err(arg_err("-NoWait goes with -ThroughSlot; a bulk copy completes before it returns").terminating());
        }
        if through_slot && lane.is_some() {
            return Err(arg_err(
                "a slot copy's lane follows the block it lands in, so -Lane goes with a bulk copy \
                 only",
            )
            .terminating());
        }
        let len = data.len();
        with_running(|run| {
            if through_slot {
                check_slot_path(run, len)
            } else {
                Ok(())
            }
        })?;
        let how = if through_slot {
            "through a slot"
        } else {
            "in bulk"
        };
        let action = if shared {
            format!("share {} bytes, copying them {how} unless a shared buffer already has them", data.len())
        } else {
            format!("copy {} bytes into it {how}", data.len())
        };
        if !ps.should_process("the GPU peer's resident pool", &action)? {
            return Ok(());
        }
        let (row, ticket) = with_running(|run| {
            let mut copy = None;
            let handle: ResidentHandle = if shared && through_slot {
                check_slot_path(run, data.len())?;
                run.peer.pin_shared(&data).map_err(peer_err)?
            } else if shared {
                run.peer.pin_bulk_shared(&data).map_err(peer_err)?
            } else if through_slot {
                check_slot_path(run, data.len())?;
                if no_wait {
                    let (handle, t) = run.peer.pin_prefetch(&data).map_err(peer_err)?;
                    run.outstanding_push(t);
                    copy = Some(GpuTicket {
                        epoch: run.epoch,
                        lane: t.lane,
                        seq: t.seq,
                    });
                    handle
                } else {
                    run.peer.pin(&data).map_err(peer_err)?
                }
            } else {
                match lane {
                    Some(l) => run.peer.pin_bulk_on_lane(&data, l).map_err(peer_err)?,
                    None => run.peer.pin_bulk(&data).map_err(peer_err)?,
                }
            };
            Ok((run.register_resident(handle, through_slot, shared), copy))
        })?;
        ps.write(row)?;
        if let Some(t) = ticket {
            ps.write(t)?;
        }
        Ok(())
    }
}

/// The handle of a resident buffer a host write may land in: one of the
/// running peer's and, for a slot write, one the bytes fit that the slot
/// path allows.
fn resident_for_write(
    run: &Running,
    id: u64,
    epoch: u64,
    len: usize,
    through_slot: bool,
) -> PsResult<ResidentHandle> {
    check_epoch(run, epoch, "resident buffer")?;
    let handle = run.resident(id)?;
    if through_slot {
        if len > handle.len() {
            return Err(arg_err(format!(
                "{len} bytes do not fit a buffer of {}",
                handle.len()
            ))
            .terminating());
        }
        check_slot_path(run, len)?;
    }
    Ok(handle)
}

/// Overwrites bytes of a resident buffer from the host.
///
/// A bulk write lands at -Offset and is refused if it runs past the
/// buffer. -ThroughSlot writes from the start through a slot, in whole
/// 32-bit words, under the same refusals New-FlynnelGpuResident makes.
///
/// # Examples
///
/// `Write-FlynnelGpuResident -Resident $buf -Data $bytes -Offset 256`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Write",
    noun = "FlynnelGpuResident",
    alias = "Write-FlyGpuResident",
    supports_should_process,
    confirm_impact = "Low",
    output = []
)]
#[derive(Default)]
pub struct WriteFlynnelGpuResident {
    /// The buffer to write into.
    #[param(mandatory, position = 0)]
    pub resident: GpuResident,
    /// The array of numbers to write, all of one type.
    #[param(mandatory, position = 1)]
    pub data: PsObject,
    /// The byte in the buffer to start at. Zero when unset; a slot write
    /// always starts at zero.
    #[param]
    pub offset: Option<u64>,
    /// Write through a slot rather than in bulk.
    #[param]
    pub through_slot: bool,
}

impl Cmdlet for WriteFlynnelGpuResident {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let r = self.resident.clone();
        let data = bytes_of(&self.data, "-Data")?;
        let offset = self.offset.unwrap_or(0) as usize;
        let through_slot = self.through_slot;
        if through_slot && offset != 0 {
            return Err(arg_err("a slot write starts at the buffer's first byte").terminating());
        }
        let (id, epoch, len) = (r.id, r.epoch, data.len());
        with_running(|run| {
            resident_for_write(run, id, epoch, len, through_slot)?;
            Ok(())
        })?;
        let action = if through_slot {
            format!("overwrite its first {len} bytes through a slot")
        } else {
            format!("overwrite {len} bytes of it at offset {offset}")
        };
        if !ps.should_process(&format!("resident buffer {id}"), &action)? {
            return Ok(());
        }
        with_running(|run| {
            let handle = resident_for_write(run, id, epoch, len, through_slot)?;
            if through_slot {
                run.settle_wide()?;
                run.peer.write_resident(&handle, &data).map_err(peer_err)
            } else {
                run.peer
                    .write_resident_bulk_at(&handle, offset, &data)
                    .map_err(peer_err)
            }
        })
    }
}

/// Reads bytes of a resident buffer back to the host.
///
/// A bulk read takes -Length bytes from -Offset, the whole buffer when
/// both are unset, and is refused if it runs past the buffer.
/// -ThroughSlot reads from the start through a slot, in whole 32-bit
/// words, under the same refusals New-FlynnelGpuResident makes.
///
/// -As names the type of the numbers. Without it the array is a byte[].
///
/// # Examples
///
/// `$results = Read-FlynnelGpuResident -Resident $buf -As Single`
///
/// `Read-FlynnelGpuResident -Resident $buf -Offset 8 -Length 8`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Read",
    noun = "FlynnelGpuResident",
    alias = "Read-FlyGpuResident",
    output = ["System.Byte[]"]
)]
#[derive(Default)]
pub struct ReadFlynnelGpuResident {
    /// The buffer to read.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub resident: GpuResident,
    /// The type of the numbers to return. Byte when unset.
    #[param(position = 1)]
    pub r#as: NumberType,
    /// The byte to start at. Zero when unset.
    #[param]
    pub offset: Option<u64>,
    /// How many bytes. The rest of the buffer when unset.
    #[param]
    pub length: Option<u64>,
    /// Read through a slot rather than in bulk.
    #[param]
    pub through_slot: bool,
}

impl Cmdlet for ReadFlynnelGpuResident {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let r = self.resident.clone();
        let offset = self.offset.unwrap_or(0) as usize;
        let length = self.length;
        let through_slot = self.through_slot;
        let len = match length {
            Some(l) => l as usize,
            None => with_running(|run| Ok(resident_of(run, r.id, r.epoch)?.len().saturating_sub(offset)))?,
        };
        write_numbers(ps, self.r#as, len, |out| {
            with_running(|run| {
                let handle = resident_of(run, r.id, r.epoch)?;
                if through_slot {
                    if offset != 0 {
                        return Err(arg_err("a slot read starts at the buffer's first byte").terminating());
                    }
                    check_slot_path(run, handle.len())?;
                    run.settle_wide()?;
                    run.peer.fetch(&handle, out).map_err(peer_err)
                } else {
                    run.peer.fetch_bulk_at(&handle, offset, out).map_err(peer_err)
                }
            })
        })
    }
}

/// Frees a resident buffer's blocks back to the pool, or releases a
/// buffer Import-FlynnelGpuBuffer mapped.
///
/// The buffer is gone from this module's registry once freed, so a
/// second removal, or one naming a buffer of a peer since removed, is
/// refused rather than freeing blocks twice. An imported buffer that an
/// op submitted on it has not finished with is refused and stays held, so
/// the removal can be made again once that op has been waited on.
///
/// # Examples
///
/// `Remove-FlynnelGpuResident -Resident $buf`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Remove",
    noun = "FlynnelGpuResident",
    alias = "Remove-FlyGpuResident",
    supports_should_process,
    confirm_impact = "Medium",
    output = []
)]
#[derive(Default)]
pub struct RemoveFlynnelGpuResident {
    /// The buffer to free.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub resident: GpuResident,
}

impl Cmdlet for RemoveFlynnelGpuResident {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (id, epoch) = (self.resident.id, self.resident.epoch);
        with_running(|run| {
            check_epoch(run, epoch, "resident buffer")?;
            run.resident(id).map(drop)
        })?;
        if !ps.should_process(
            &format!("resident buffer {id}"),
            "free its blocks back to the pool",
        )? {
            return Ok(());
        }
        with_running(|run| {
            check_epoch(run, epoch, "resident buffer")?;
            let handle = run.resident(id)?;
            run.settle_wide()?;
            run.peer.unpin(handle).map_err(peer_err)?;
            run.take_resident(id).map(drop)
        })
    }
}

// ---------------------------------------------------------------------
// Recipes: resident bytes a user op computes on the device
// ---------------------------------------------------------------------

/// What a recipe's op has shown and what its calls of one size route by.
#[psclass(name = "Flynnel.GpuRecipe")]
#[derive(Clone, Default)]
pub struct GpuRecipe {
    /// The user op.
    pub op: u32,
    /// Bytes its device output differed from its host script's on its first
    /// call. Null before that call. Zero is the op admitted; anything else
    /// is the op refused until Remove-FlynnelGpuRecipe clears it.
    pub residual_bytes: Option<u64>,
    /// The output length asked about, and any other in its power of two.
    /// Null when none was asked about or no such call has run.
    pub bytes: Option<u64>,
    /// The best of the device route's newest timed runs, from submit to
    /// done, in gigabytes per second.
    pub device_gb_per_s: Option<f64>,
    /// The best of the host route's newest timed runs, from the first fetch
    /// of an input to the end of the ship. Null while it has not been timed.
    pub host_gb_per_s: Option<f64>,
    /// The rate of a ship of this size alone.
    pub bus_gb_per_s: Option<f64>,
    /// Whether calls of this size run on the device.
    pub on_device: Option<bool>,
}

/// Runs a host script over a call's inputs and returns what it left in its
/// output array.
fn run_host_script(
    ps: &Pipeline<'_>,
    script: &PsScriptBlock,
    work: &mut RecipeHostWork,
    params: &[u8],
) -> PsResult<Vec<u8>> {
    let inputs = std::mem::take(&mut work.inputs).into_ps()?;
    let params = params.to_vec().into_ps()?;
    let output = vec![0u8; work.bytes()].into_ps()?;
    script.call(ps, &[inputs, params, output.clone()])?;
    <Vec<u8> as FromPs>::from_ps(&output)
}

/// Puts a recipe's output in the registry and writes its row, with its
/// ticket after it when the op has not finished.
fn write_recipe_pin(ps: &Pipeline<'_>, pin: RecipePin, op: u32, epoch: u64) -> PsResult<()> {
    let (row, ticket) = with_running(|run| {
        check_epoch(run, epoch, "recipe call")?;
        let mut row = run.register_resident(pin.handle, false, false);
        row.recipe_op = Some(op);
        let ticket = pin.ticket.map(|t| {
            run.outstanding_push(t);
            GpuTicket { epoch: run.epoch, lane: t.lane, seq: t.seq }
        });
        Ok((row, ticket))
    })?;
    ps.write(row)?;
    if let Some(t) = ticket {
        ps.write(t)?;
    }
    Ok(())
}

/// Pins bytes a user op computes on the device from resident buffers, so
/// that none of them cross the bus, and returns the buffer.
///
/// HostScript computes the same bytes on the host, with the same IEEE add,
/// multiply, divide and square root in the same order, and the op needs
/// --fmad=false in UserOpsNvrtcOption to keep from fusing multiply-adds. It
/// receives three arguments on the pipeline thread: the inputs' bytes as an
/// array of byte arrays, the params, and a byte array to fill in place.
/// Anything it writes to its output stream is dropped.
///
/// The op receives the output's first block as its block, Bytes as its
/// count, and at its payload, little-endian: a u32 count of inputs, a u32
/// count of params, then for each input an i64 offset from the block and a
/// u64 length, then the params. Every input must have finished, so a pin must
/// have returned and a ticket been waited on, and an imported buffer is
/// refused. The output is on the first input's lane, so that lane's team runs
/// the op.
///
/// An op's first call runs the op, then the script, and compares every byte,
/// so make it a small one. On any difference the op is refused until
/// Remove-FlynnelGpuRecipe clears it, and Get-FlynnelGpuRecipe says how many
/// bytes differed; later calls are not compared. That call waits for its own
/// ticket, so it is refused while its lane has one outstanding.
///
/// Later calls route per op and per power of two of Bytes. The first three of
/// a size wait for the device and time it, and so does every 256th. A device
/// at the bus rate or better continues to take the calls. Below that the script
/// is timed once, fetch and ship included, and the faster route takes them.
/// When the op has not finished as the call returns, its ticket is written after
/// the buffer and has to be waited on before reading the buffer. A caller that
/// already has the bytes uses New-FlynnelGpuResident.
///
/// # Examples
///
/// `$y, $t = New-FlynnelGpuRecipe -Op 100 -Bytes $x.Bytes -InputBuffer $x -HostScript $twin`
///
/// `$twin = { param($inputs, $params, $output) for ($i = 0; $i -lt $output.Length; $i += 8) { $v = [BitConverter]::ToDouble($inputs[0], $i); [Array]::Copy([BitConverter]::GetBytes($v * $v), 0, $output, $i, 8) } }`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelGpuRecipe",
    alias = "New-FlyGpuRecipe",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuResident", "Flynnel.GpuTicket"]
)]
#[derive(Default)]
pub struct NewFlynnelGpuRecipe {
    /// The user op that computes the bytes.
    #[param(mandatory, position = 0)]
    pub op: u32,
    /// The output's length.
    #[param(mandatory, position = 1, validate_with = above_zero_u64)]
    pub bytes: u64,
    /// The script that computes the same bytes on the host.
    #[param(mandatory, position = 2)]
    pub host_script: PsScriptBlock,
    /// The resident buffers the op reads, in the order its arguments list them.
    #[param]
    pub input_buffer: Vec<GpuResident>,
    /// The parameters the op and the script read, as an array of numbers of
    /// one type. The script receives their bytes.
    #[param]
    pub params: PsObject,
}

impl Cmdlet for NewFlynnelGpuRecipe {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let op = self.op;
        let bytes = self.bytes as usize;
        let buffers = std::mem::take(&mut self.input_buffer);
        let params = bytes_when_given(&self.params, "-Params")?;
        with_running(|run| check_user_ops(run))?;
        if !ps.should_process(
            "the GPU peer's resident pool",
            &format!("pin {bytes} bytes that user op {op} computes"),
        )? {
            return Ok(());
        }
        let (step, epoch) = with_running(|run| {
            check_user_ops(run)?;
            let mut handles = Vec::with_capacity(buffers.len());
            for buffer in &buffers {
                handles.push(resident_of(run, buffer.id, buffer.epoch)?);
            }
            run.peer.declare_recipe(op).map_err(peer_err)?;
            let inputs: Vec<&ResidentHandle> = handles.iter().collect();
            let step = run.peer.begin_recipe(op, &inputs, &params, bytes).map_err(peer_err)?;
            Ok((step, run.epoch))
        })?;
        let mut work = match step {
            RecipeStep::Pinned(pin) => return write_recipe_pin(ps, pin, op, epoch),
            RecipeStep::NeedsHost(work) => work,
        };
        // The script runs here, with the peer free for other calls: only the
        // pipeline thread can run it, and it may get to the peer itself.
        match run_host_script(ps, &self.host_script, &mut work, &params) {
            Ok(output) => {
                let pin = with_running(|run| {
                    check_epoch(run, epoch, "recipe call")?;
                    run.peer.finish_recipe(work, &output).map_err(peer_err)
                })?;
                write_recipe_pin(ps, pin, op, epoch)
            }
            Err(script_failed) => {
                let kept = with_running(|run| {
                    check_epoch(run, epoch, "recipe call")?;
                    run.peer.abandon_recipe(work).map_err(peer_err)
                })?;
                if let Some(pin) = kept {
                    write_recipe_pin(ps, pin, op, epoch)?;
                }
                Err(script_failed)
            }
        }
    }
}

/// What a recipe's op has shown: how many bytes its first call differed by,
/// and with -Bytes what calls of that size route by.
///
/// # Examples
///
/// `Get-FlynnelGpuRecipe -Op 100`
///
/// `Get-FlynnelGpuRecipe -Op 100 -Bytes 1048576`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelGpuRecipe",
    alias = "Get-FlyGpuRecipe",
    output = ["Flynnel.GpuRecipe"]
)]
#[derive(Default)]
pub struct GetFlynnelGpuRecipe {
    /// The user op.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub op: u32,
    /// An output length, whose power of two's measurements to read.
    #[param(position = 1, validate_with = above_zero_u64)]
    pub bytes: Option<u64>,
}

impl Cmdlet for GetFlynnelGpuRecipe {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (op, bytes) = (self.op, self.bytes);
        let row = with_running(|run| {
            let mut row = GpuRecipe { op, residual_bytes: run.peer.recipe_residual(op), ..GpuRecipe::default() };
            if let Some(asked) = bytes
                && let Some(rates) = run.peer.recipe_rates(op, asked as usize)
            {
                row.bytes = Some(asked);
                row.device_gb_per_s = Some(rates.device_gb_per_s);
                row.host_gb_per_s = rates.host_gb_per_s;
                row.bus_gb_per_s = Some(rates.bus_gb_per_s);
                row.on_device = Some(rates.on_device);
            }
            Ok(row)
        })?;
        ps.write(row)
    }
}

/// Clears a recipe's op and everything measured for it, a refusal included,
/// so its next New-FlynnelGpuRecipe compares its bytes afresh. The buffers it
/// computed stay.
///
/// # Examples
///
/// `Remove-FlynnelGpuRecipe -Op 100`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Remove",
    noun = "FlynnelGpuRecipe",
    alias = "Remove-FlyGpuRecipe",
    supports_should_process,
    confirm_impact = "Low",
    output = []
)]
#[derive(Default)]
pub struct RemoveFlynnelGpuRecipe {
    /// The user op.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub op: u32,
}

impl Cmdlet for RemoveFlynnelGpuRecipe {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let op = self.op;
        with_running(|_run| Ok(()))?;
        if !ps.should_process(&format!("recipe op {op}"), "clear what was measured for it")? {
            return Ok(());
        }
        with_running(|run| {
            run.peer.forget_recipe(op);
            Ok(())
        })
    }
}

// ---------------------------------------------------------------------
// Buffers and semaphores another API exported
// ---------------------------------------------------------------------

/// How an exported memory object gets to this process.
#[psenum(name = "Flynnel.GpuMemoryHandle")]
#[derive(Clone, Copy, Default)]
pub enum GpuMemoryHandleKind {
    /// A D3D12 heap shared through an NT handle.
    #[default]
    D3D12Heap,
    /// A committed D3D12 resource shared through an NT handle.
    D3D12Resource,
    /// Vulkan device memory exported as an opaque Win32 handle.
    OpaqueWin32,
    /// Vulkan device memory exported as an opaque file descriptor.
    OpaqueFd,
}

/// How an exported semaphore gets to this process.
#[psenum(name = "Flynnel.GpuSemaphoreHandle")]
#[derive(Clone, Copy, Default)]
pub enum GpuSemaphoreHandleKind {
    /// A D3D12 fence shared through an NT handle.
    #[default]
    D3D12Fence,
    /// A Vulkan timeline semaphore exported as an opaque Win32 handle.
    TimelineWin32,
    /// A Vulkan timeline semaphore exported as an opaque file descriptor.
    TimelineFd,
}

/// A semaphore another API exported, imported into the running peer.
#[psclass(name = "Flynnel.GpuSemaphore")]
#[derive(Clone, Default)]
pub struct GpuSemaphore {
    /// The peer it belongs to.
    pub epoch: u64,
    /// Its name in this module's registry.
    pub id: u64,
    /// How it was shared.
    pub kind: GpuSemaphoreHandleKind,
}

/// A Windows handle value from a script, refused unless it names a
/// handle open in this process.
#[cfg(windows)]
fn open_handle(value: u64) -> PsResult<std::os::windows::io::RawHandle> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetHandleInformation(handle: std::os::windows::io::RawHandle, flags: *mut u32) -> i32;
    }
    let raw = value as usize as std::os::windows::io::RawHandle;
    let mut flags = 0u32;
    // SAFETY: the call reads this process's handle table and writes the
    // flags word.
    if value == 0 || unsafe { GetHandleInformation(raw, &mut flags) } == 0 {
        return Err(arg_err(format!(
            "handle {value:#x} is not open in this process; pass the value of a handle duplicated \
             into it"
        ))
        .terminating());
    }
    Ok(raw)
}

/// A file descriptor from a script, refused unless it is open in this
/// process.
#[cfg(unix)]
fn open_fd(value: u64) -> PsResult<std::os::fd::RawFd> {
    unsafe extern "C" {
        fn fcntl(fd: core::ffi::c_int, cmd: core::ffi::c_int, ...) -> core::ffi::c_int;
    }
    /// F_GETFD, 1 on Linux and on FreeBSD.
    const F_GETFD: core::ffi::c_int = 1;
    if value > i32::MAX as u64 {
        return Err(arg_err(format!("{value} is not a file descriptor")).terminating());
    }
    let fd = value as std::os::fd::RawFd;
    // SAFETY: F_GETFD reads the descriptor's flags and changes nothing.
    if unsafe { fcntl(fd, F_GETFD) } == -1 {
        return Err(arg_err(format!("file descriptor {fd} is not open in this process")).terminating());
    }
    Ok(fd)
}

/// What Import-FlynnelGpuBuffer was asked to map.
#[derive(Clone, Copy)]
struct BufferRequest {
    value: u64,
    kind: GpuMemoryHandleKind,
    size: u64,
    offset: u64,
    length: u64,
    dedicated: bool,
    lane: Option<u32>,
}

#[cfg(windows)]
fn import_buffer(
    peer: &mut flynnel::gpu_peer::GpuPeer,
    req: BufferRequest,
) -> PsResult<ResidentHandle> {
    use flynnel::gpu_peer::{ExternalBufferDesc, ExternalMemoryHandle};
    let raw = open_handle(req.value)?;
    // SAFETY: the handle is open in this process, checked above, and the
    // borrow ends with this call.
    let borrowed = unsafe { std::os::windows::io::BorrowedHandle::borrow_raw(raw) };
    let handle = match req.kind {
        GpuMemoryHandleKind::D3D12Heap => ExternalMemoryHandle::D3D12Heap(borrowed),
        GpuMemoryHandleKind::D3D12Resource => ExternalMemoryHandle::D3D12Resource(borrowed),
        GpuMemoryHandleKind::OpaqueWin32 => ExternalMemoryHandle::OpaqueWin32(borrowed),
        GpuMemoryHandleKind::OpaqueFd => {
            return Err(arg_err(
                "a file descriptor is a Linux and FreeBSD handle; on Windows -Kind is D3D12Heap, \
                 D3D12Resource or OpaqueWin32",
            )
            .terminating());
        }
    };
    peer.import_external_buffer(ExternalBufferDesc {
        handle,
        size: req.size,
        dedicated: req.dedicated,
        offset: req.offset,
        len: req.length,
        lane: req.lane,
    })
    .map_err(peer_err)
}

#[cfg(unix)]
fn import_buffer(
    peer: &mut flynnel::gpu_peer::GpuPeer,
    req: BufferRequest,
) -> PsResult<ResidentHandle> {
    use flynnel::gpu_peer::{ExternalBufferDesc, ExternalMemoryHandle};
    let GpuMemoryHandleKind::OpaqueFd = req.kind else {
        return Err(arg_err(
            "D3D12 and opaque Win32 handles are Windows handles; here -Kind is OpaqueFd",
        )
        .terminating());
    };
    let fd = open_fd(req.value)?;
    // SAFETY: the descriptor is open in this process, checked above, and
    // the borrow ends with this call.
    let borrowed = unsafe { std::os::fd::BorrowedFd::borrow_raw(fd) };
    peer.import_external_buffer(ExternalBufferDesc {
        handle: ExternalMemoryHandle::OpaqueFd(borrowed),
        size: req.size,
        dedicated: req.dedicated,
        offset: req.offset,
        len: req.length,
        lane: req.lane,
    })
    .map_err(peer_err)
}

#[cfg(windows)]
fn import_semaphore(
    peer: &flynnel::gpu_peer::GpuPeer,
    value: u64,
    kind: GpuSemaphoreHandleKind,
) -> PsResult<flynnel::gpu_peer::ExternalSemaphore> {
    use flynnel::gpu_peer::ExternalSemaphoreHandle;
    let raw = open_handle(value)?;
    // SAFETY: as in import_buffer.
    let borrowed = unsafe { std::os::windows::io::BorrowedHandle::borrow_raw(raw) };
    let handle = match kind {
        GpuSemaphoreHandleKind::D3D12Fence => ExternalSemaphoreHandle::D3D12Fence(borrowed),
        GpuSemaphoreHandleKind::TimelineWin32 => ExternalSemaphoreHandle::TimelineWin32(borrowed),
        GpuSemaphoreHandleKind::TimelineFd => {
            return Err(arg_err(
                "a file descriptor is a Linux and FreeBSD handle; on Windows -Kind is D3D12Fence or \
                 TimelineWin32",
            )
            .terminating());
        }
    };
    peer.import_external_semaphore(handle).map_err(peer_err)
}

#[cfg(unix)]
fn import_semaphore(
    peer: &flynnel::gpu_peer::GpuPeer,
    value: u64,
    kind: GpuSemaphoreHandleKind,
) -> PsResult<flynnel::gpu_peer::ExternalSemaphore> {
    use flynnel::gpu_peer::ExternalSemaphoreHandle;
    let GpuSemaphoreHandleKind::TimelineFd = kind else {
        return Err(arg_err(
            "D3D12 fences and opaque Win32 handles are Windows handles; here -Kind is TimelineFd",
        )
        .terminating());
    };
    let fd = open_fd(value)?;
    // SAFETY: as in import_buffer.
    let borrowed = unsafe { std::os::fd::BorrowedFd::borrow_raw(fd) };
    peer.import_external_semaphore(ExternalSemaphoreHandle::TimelineFd(borrowed)).map_err(peer_err)
}

/// Maps a buffer another graphics or compute API exported into the
/// running peer's device memory: a D3D12 heap or committed resource
/// shared through an NT handle, or Vulkan memory exported as an opaque
/// Win32 handle or file descriptor, made on the peer's device.
///
/// -Handle is the handle's or descriptor's value in this process, and is
/// refused unless it is open here. It stays the caller's: the import takes
/// its own reference, so it may be closed once this returns. -Size is the
/// whole memory object as it was allocated, and the buffer is -Length
/// bytes from -Offset in it. -Dedicated marks Vulkan memory made as a
/// dedicated allocation; a committed D3D12 resource is imported as one
/// whatever it says. Get-FlynnelCudaDevice's Uuid and Luid name the
/// device the exporter made it on.
///
/// The buffer is a Flynnel.GpuResident with Imported set. Write- and
/// Read-FlynnelGpuResident copy into and out of it in bulk,
/// Copy-FlynnelGpuResident moves a pool buffer's bytes into it, and
/// Remove-FlynnelGpuResident releases it. The slot path does not get to it.
///
/// # Examples
///
/// `$shared = Import-FlynnelGpuBuffer -Handle $h -Kind D3D12Resource -Size $size -Length 65536`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Import",
    noun = "FlynnelGpuBuffer",
    alias = "Import-FlyGpuBuffer",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuResident"]
)]
#[derive(Default)]
pub struct ImportFlynnelGpuBuffer {
    /// The handle's or descriptor's value in this process.
    #[param(mandatory, position = 0)]
    pub handle: u64,
    /// How the memory was shared.
    #[param(mandatory, position = 1)]
    pub kind: GpuMemoryHandleKind,
    /// Bytes of the whole memory object as it was allocated.
    #[param(mandatory)]
    pub size: u64,
    /// Bytes of the buffer.
    #[param(mandatory)]
    pub length: u64,
    /// Where the buffer starts in the memory object. Zero when unset.
    #[param]
    pub offset: Option<u64>,
    /// The memory is a dedicated allocation.
    #[param]
    pub dedicated: bool,
    /// The lane ops on the buffer run on. The peer assigns one when unset.
    #[param]
    pub lane: Option<u32>,
}

impl Cmdlet for ImportFlynnelGpuBuffer {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let req = BufferRequest {
            value: self.handle,
            kind: self.kind,
            size: self.size,
            offset: self.offset.unwrap_or(0),
            length: self.length,
            dedicated: self.dedicated,
            lane: self.lane,
        };
        with_running(|_| Ok(()))?;
        let target = format!("handle {:#x}", req.value);
        let action = format!(
            "map {} bytes of it into the GPU peer's device memory",
            req.length
        );
        if !ps.should_process(&target, &action)? {
            return Ok(());
        }
        let row = with_running(|run| {
            let handle = import_buffer(&mut run.peer, req)?;
            Ok(run.register_resident(handle, false, false))
        })?;
        ps.write(row)
    }
}

/// Imports a semaphore another API exported, for Send-FlynnelGpuSignal:
/// a D3D12 fence shared through an NT handle, or a Vulkan timeline
/// semaphore exported as an opaque Win32 handle or file descriptor.
///
/// -Handle is refused unless it is open in this process, and stays the
/// caller's, as with Import-FlynnelGpuBuffer. The semaphore is held until
/// Remove-FlynnelGpuSemaphore or the peer's removal.
///
/// # Examples
///
/// `$fence = Import-FlynnelGpuSemaphore -Handle $h -Kind D3D12Fence`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Import",
    noun = "FlynnelGpuSemaphore",
    alias = "Import-FlyGpuSemaphore",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuSemaphore"]
)]
#[derive(Default)]
pub struct ImportFlynnelGpuSemaphore {
    /// The handle's or descriptor's value in this process.
    #[param(mandatory, position = 0)]
    pub handle: u64,
    /// How the semaphore was shared.
    #[param(mandatory, position = 1)]
    pub kind: GpuSemaphoreHandleKind,
}

impl Cmdlet for ImportFlynnelGpuSemaphore {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (value, kind) = (self.handle, self.kind);
        with_running(|_| Ok(()))?;
        let target = format!("handle {value:#x}");
        if !ps.should_process(&target, "import it as a semaphore the GPU peer can signal")? {
            return Ok(());
        }
        let row = with_running(|run| {
            let semaphore = import_semaphore(&run.peer, value, kind)?;
            Ok(run.register_semaphore(semaphore, kind))
        })?;
        ps.write(row)
    }
}

/// Copies a pool buffer's bytes into a buffer Import-FlynnelGpuBuffer
/// mapped, -Offset bytes in, as an op on the pool buffer's lane: it runs
/// after every op submitted on the pool buffer before it, so what those
/// ops left there is what arrives. The whole pool buffer is copied and
/// has to fit from -Offset.
///
/// Writes the op's ticket. Wait on it with Wait-FlynnelGpuOp; then
/// Send-FlynnelGpuSignal tells the other API.
///
/// # Examples
///
/// `$t = Copy-FlynnelGpuResident -From $result -To $shared; Wait-FlynnelGpuOp $t`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Copy",
    noun = "FlynnelGpuResident",
    alias = "Copy-FlyGpuResident",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuTicket"]
)]
#[derive(Default)]
pub struct CopyFlynnelGpuResident {
    /// The pool buffer to copy.
    #[param(mandatory, position = 0)]
    pub from: GpuResident,
    /// The imported buffer to copy into.
    #[param(mandatory, position = 1)]
    pub to: GpuResident,
    /// Where in the imported buffer the copy lands. Zero when unset.
    #[param]
    pub offset: Option<u64>,
}

impl Cmdlet for CopyFlynnelGpuResident {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (from, to, offset) = (self.from.clone(), self.to.clone(), self.offset.unwrap_or(0));
        with_running(|run| {
            resident_of(run, from.id, from.epoch)?;
            resident_of(run, to.id, to.epoch)?;
            Ok(())
        })?;
        let what = format!("resident buffer {}", to.id);
        let action = format!(
            "copy resident buffer {} into it at offset {offset}",
            from.id
        );
        if !ps.should_process(&what, &action)? {
            return Ok(());
        }
        let ticket = with_running(|run| {
            let source = resident_of(run, from.id, from.epoch)?;
            let target = resident_of(run, to.id, to.epoch)?;
            let t = run.peer.submit_copy(&source, &target, offset).map_err(peer_err)?;
            run.outstanding_push(t);
            Ok(GpuTicket { epoch: run.epoch, lane: t.lane, seq: t.seq })
        })?;
        ps.write(ticket)
    }
}

/// Sets an imported semaphore to a value, for the other API to wait on.
///
/// The signal is queued on the peer's wide stream behind the work queued
/// there, so send it after waiting on the tickets of the ops that wrote
/// what the other API will read. The values must rise past any the other
/// API has itself queued a signal of on the same semaphore, which the
/// driver refuses otherwise.
///
/// # Examples
///
/// `Send-FlynnelGpuSignal -Semaphore $fence -Value 1`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Send",
    noun = "FlynnelGpuSignal",
    alias = "Send-FlyGpuSignal",
    supports_should_process,
    confirm_impact = "Low",
    output = []
)]
#[derive(Default)]
pub struct SendFlynnelGpuSignal {
    /// The semaphore to set.
    #[param(mandatory, position = 0)]
    pub semaphore: GpuSemaphore,
    /// The value to set it to.
    #[param(mandatory, position = 1)]
    pub value: u64,
}

impl Cmdlet for SendFlynnelGpuSignal {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (s, value) = (self.semaphore.clone(), self.value);
        with_running(|run| {
            check_epoch(run, s.epoch, "semaphore")?;
            run.peer_and_semaphore(s.id).map(drop)
        })?;
        let action = format!("set it to {value}");
        if !ps.should_process(&format!("semaphore {}", s.id), &action)? {
            return Ok(());
        }
        with_running(|run| {
            check_epoch(run, s.epoch, "semaphore")?;
            let (peer, semaphore) = run.peer_and_semaphore(s.id)?;
            peer.signal_external(semaphore, value).map_err(peer_err)
        })
    }
}

/// Releases a semaphore Import-FlynnelGpuSemaphore imported, once the
/// signals already sent on it have run.
///
/// # Examples
///
/// `Remove-FlynnelGpuSemaphore -Semaphore $fence`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Remove",
    noun = "FlynnelGpuSemaphore",
    alias = "Remove-FlyGpuSemaphore",
    supports_should_process,
    confirm_impact = "Medium",
    output = []
)]
#[derive(Default)]
pub struct RemoveFlynnelGpuSemaphore {
    /// The semaphore to release.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub semaphore: GpuSemaphore,
}

impl Cmdlet for RemoveFlynnelGpuSemaphore {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let s = self.semaphore.clone();
        with_running(|run| {
            check_epoch(run, s.epoch, "semaphore")?;
            run.peer_and_semaphore(s.id).map(drop)
        })?;
        if !ps.should_process(
            &format!("semaphore {}", s.id),
            "release it once its sent signals have run",
        )? {
            return Ok(());
        }
        with_running(|run| {
            check_epoch(run, s.epoch, "semaphore")?;
            run.take_semaphore(s.id).map(drop)
        })
    }
}

// ---------------------------------------------------------------------
// The poller
// ---------------------------------------------------------------------

/// Stops the peer's resident poller after its lanes drain, and keeps it
/// from relaunching until Resume-FlynnelGpuPoller.
///
/// While paused nothing consumes a slot, so a wait times out and a slot
/// copy is refused. Pausing twice is not an error.
///
/// # Examples
///
/// `Suspend-FlynnelGpuPoller`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Suspend",
    noun = "FlynnelGpuPoller",
    alias = "Suspend-FlyGpuPoller",
    supports_should_process,
    confirm_impact = "Low",
    output = ["System.Boolean"]
)]
#[derive(Default)]
pub struct SuspendFlynnelGpuPoller {}

impl Cmdlet for SuspendFlynnelGpuPoller {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        with_running(|_| Ok(()))?;
        let action = "stop it once its lanes drain, until Resume-FlynnelGpuPoller";
        if !ps.should_process("the GPU peer's resident poller", action)? {
            return Ok(());
        }
        let paused = with_running(|run| {
            run.peer.pause_poller().map_err(peer_err)?;
            Ok(run.peer.poller_paused())
        })?;
        ps.write(paused)
    }
}

/// Lets the peer's poller relaunch; the next submit or wait starts it.
///
/// # Examples
///
/// `Resume-FlynnelGpuPoller`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Resume",
    noun = "FlynnelGpuPoller",
    alias = "Resume-FlyGpuPoller",
    supports_should_process,
    confirm_impact = "Low",
    output = ["System.Boolean"]
)]
#[derive(Default)]
pub struct ResumeFlynnelGpuPoller {}

impl Cmdlet for ResumeFlynnelGpuPoller {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        with_running(|_| Ok(()))?;
        if !ps.should_process(
            "the GPU peer's resident poller",
            "let it relaunch at the next submit or wait",
        )? {
            return Ok(());
        }
        let paused = with_running(|run| {
            run.peer.resume_poller();
            Ok(run.peer.poller_paused())
        })?;
        ps.write(paused)
    }
}

// ---------------------------------------------------------------------
// L2 persistence and device memory
// ---------------------------------------------------------------------

/// How much of the device's L2 cache can be set aside to persist.
#[psclass(name = "Flynnel.GpuL2")]
#[derive(Clone, Default)]
pub struct GpuL2 {
    /// Largest persisting set-aside, in bytes. Zero below compute
    /// capability 8.0.
    pub max_persisting_bytes: u64,
    /// Largest access window one stream can mark persisting, in bytes.
    pub max_access_window_bytes: u64,
    /// Whether both are above zero.
    pub supported: bool,
}

/// Reads the running peer's device's L2-persistence ceilings.
///
/// # Examples
///
/// `Get-FlynnelGpuL2`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelGpuL2",
    alias = "Get-FlyGpuL2",
    output = ["Flynnel.GpuL2"]
)]
#[derive(Default)]
pub struct GetFlynnelGpuL2 {}

impl Cmdlet for GetFlynnelGpuL2 {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let cap = with_running(|run| run.peer.l2_capability().map_err(peer_err))?;
        ps.write(GpuL2 {
            max_persisting_bytes: cap.max_persisting_l2 as u64,
            max_access_window_bytes: cap.max_access_window as u64,
            supported: cap.supported(),
        })
    }
}

/// One L2-persistence benchmark.
#[psclass(name = "Flynnel.GpuL2Benchmark")]
#[derive(Clone, Default)]
pub struct GpuL2Benchmark {
    /// L2 bytes actually set aside.
    pub reserved_bytes: u64,
    /// The hot set the kernel re-reads, as used: clamped to what was set
    /// aside and to whole words.
    pub hot_bytes: u64,
    /// Bytes streamed between re-reads to evict what does not persist.
    pub pollution_bytes: u64,
    /// Best run with the hot set persisting, microseconds.
    pub persist_us: f64,
    /// Best run without it, microseconds.
    pub stream_us: f64,
    /// StreamUs over PersistUs.
    pub speedup: f64,
}

/// Times one kernel re-reading a hot set with that set persisting in L2
/// and without, on the running peer's device.
///
/// This is heavy device work, and it ends by resetting the persisting L2
/// lines across the whole context, which clears any window another user
/// of the context had set.
///
/// # Examples
///
/// `Measure-FlynnelGpuL2 -HotBytes 4MB -PollutionBytes 64MB`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Measure",
    noun = "FlynnelGpuL2",
    alias = "Measure-FlyGpuL2",
    output = ["Flynnel.GpuL2Benchmark"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct MeasureFlynnelGpuL2 {
    /// The hot set's size in bytes.
    #[param(mandatory, position = 0)]
    pub hot_bytes: u64,
    /// Bytes streamed between re-reads; at least the L2's size to evict
    /// what does not persist.
    #[param(mandatory, position = 1, validate_with = above_zero_u64)]
    pub pollution_bytes: u64,
    /// Re-reads per run. 64 when unset.
    #[param]
    pub iterations: Option<u32>,
    /// Runs per arm; the best is reported. 5 when unset.
    #[param]
    pub runs: Option<u32>,
}

impl Cmdlet for MeasureFlynnelGpuL2 {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for MeasureFlynnelGpuL2 {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl MeasureFlynnelGpuL2 {
    /// Times both arms on the running peer's device and writes the
    /// benchmark to `out`: the pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let (hot, pol) = (self.hot_bytes as usize, self.pollution_bytes as usize);
        let (iters, runs) = (self.iterations.unwrap_or(64), self.runs.unwrap_or(5));
        let r = with_running(|run| run.peer.l2_benchmark(hot, pol, iters, runs).map_err(peer_err))?;
        out.write(GpuL2Benchmark {
            reserved_bytes: r.reserved as u64,
            hot_bytes: r.hot_bytes as u64,
            pollution_bytes: r.pol_bytes as u64,
            persist_us: r.persist_us,
            stream_us: r.stream_us,
            speedup: r.speedup,
        })
    }
}

/// Memory on the running peer's device, across every process using it.
#[psclass(name = "Flynnel.GpuMemory")]
#[derive(Clone, Default)]
pub struct GpuMemory {
    /// Bytes in use on the device by every process.
    pub used_bytes: u64,
    /// The device's bytes.
    pub total_bytes: u64,
    /// TotalBytes less UsedBytes.
    pub free_bytes: u64,
}

/// Reads how much of the running peer's device memory is in use, by
/// every process on the device rather than this one.
///
/// # Examples
///
/// `Get-FlynnelGpuMemory`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelGpuMemory",
    alias = "Get-FlyGpuMemory",
    output = ["Flynnel.GpuMemory"]
)]
#[derive(Default)]
pub struct GetFlynnelGpuMemory {}

impl Cmdlet for GetFlynnelGpuMemory {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let reading = with_running(|_run| {
            flynnel::gpu_peer::device_memory_in_use().ok_or_else(|| {
                peer_err(GpuPeerError::Unavailable(
                    "the driver did not report the device's memory",
                ))
            })
        })?;
        let (used, total) = reading;
        ps.write(GpuMemory {
            used_bytes: used,
            total_bytes: total,
            free_bytes: total.saturating_sub(used),
        })
    }
}

// ---------------------------------------------------------------------
// Waves
// ---------------------------------------------------------------------
//
// A wave runs a set of segments in generations on every block of a
// lane's team, with its state in one resident span. Running one takes a
// device op written against the wave loop, which is a user op, and this
// module compiles none: so a wave here is created, fed, read and freed,
// and its slices are submitted by whatever owns the op.

/// What a wave slice that stops early does.
#[psenum(name = "Flynnel.WaveResume")]
#[derive(Clone, Copy, Default)]
pub enum WaveResumeKind {
    /// Yields its slot, so the poller runs the next slice with no host
    /// round trip.
    #[default]
    Device,
    /// Retires its slot, so the host submits the next slice.
    Host,
}

/// Where a wave's slice budget comes from.
#[psenum(name = "Flynnel.WaveSliceBudget")]
#[derive(Clone, Copy, Default)]
pub enum WaveSliceBudgetKind {
    /// The device's watchdog, less the poller quantum and the kernel's
    /// barrier deadline.
    #[default]
    Detected,
    /// No budget: a slice runs until the wave finishes or fails.
    Unbounded,
    /// SliceBudgetNs, chosen by the caller.
    Fixed,
}

/// How a wave's last slice ended.
#[psenum(name = "Flynnel.WaveSliceState")]
#[derive(Clone, Copy, Default)]
pub enum WaveSliceStateKind {
    /// A slice is running.
    #[default]
    Running,
    /// It yielded its slot to run on.
    Yielded,
    /// It retired its slot for the host to submit the next.
    Continue,
    /// The wave finished.
    Finished,
    /// The wave failed; the stats row names how.
    Failed,
}

/// What a host-run segment reports into a wave's reorder buffer.
#[psenum(name = "Flynnel.WaveSegmentReport")]
#[derive(Clone, Copy, Default)]
pub enum WaveSegmentReportKind {
    /// It expanded into the children pushed for it.
    #[default]
    Expanded,
    /// It refused to run.
    Refused,
    /// It ran and has no children.
    Retired,
}

/// A wave on the running peer.
#[psclass(name = "Flynnel.GpuWave")]
#[derive(Clone, Default)]
pub struct GpuWave {
    /// The peer it belongs to.
    pub epoch: u64,
    /// Its name in this module's registry.
    pub id: u64,
    /// The lane its span is on.
    pub lane: u32,
    /// Blocks in its team.
    pub width: u32,
    /// Segment ids it has room for over its run, as laid out.
    pub id_capacity: u32,
    /// Records in its reorder buffer; zero for a wave that has none.
    pub rob_capacity: u32,
    /// Bytes of arena for segment state created on the device.
    pub arena_bytes: u32,
    /// Bytes of its whole span.
    pub total_bytes: u32,
    /// Its slice budget in nanoseconds; zero for no budget.
    pub budget_ns: u64,
    /// What a detected budget was read from; null for any other.
    pub watchdog_basis: Option<String>,
}

/// Creates a wave in a resident span on the running peer.
///
/// The team is lane zero's, or -Lane's: a wave spans every block of the
/// team serving its lane. A detected slice budget reads the device's
/// watchdog, and a wave whose watchdog leaves no time for a slice is
/// refused.
///
/// The barrier deadline and the generation seed have no default,
/// because the right ones depend on the op the wave will run.
///
/// # Examples
///
/// `New-FlynnelGpuWave -Roots 0,1,2,3 -IdCapacity 4096 -BarrierDeadlineNs 50000000 -LongestGenerationSeedNs 1000000`
///
/// `New-FlynnelGpuWave -Roots 0 -IdCapacity 1024 -RobCapacity 1024 -Frontier Partition -RebalanceEvery 8 -BarrierDeadlineNs 50000000 -LongestGenerationSeedNs 1000000`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelGpuWave",
    alias = "New-FlyGpuWave",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuWave"]
)]
#[derive(Default)]
pub struct NewFlynnelGpuWave {
    /// Segment ids of the first generation.
    #[param(mandatory, position = 0)]
    pub roots: Vec<u32>,
    /// Segment ids the wave has room for over its whole run, roots included.
    #[param(mandatory, position = 1)]
    pub id_capacity: u32,
    /// How long a block waits at a barrier before the wave fails.
    #[param(mandatory)]
    pub barrier_deadline_ns: u64,
    /// The longest generation to assume before one has been measured.
    #[param(mandatory)]
    pub longest_generation_seed_ns: u64,
    /// Bytes of arena for segment state created on the device. None when
    /// unset.
    #[param]
    pub arena_bytes: Option<u32>,
    /// How the frontier is maintained across blocks. Global when unset.
    #[param]
    pub frontier: FrontierKindParam,
    /// With a Partition frontier, the generations between rebalances.
    /// Never when unset.
    #[param(validate_with = above_zero_u32)]
    pub rebalance_every: Option<u32>,
    /// What a slice that stops early does. Device when unset.
    #[param]
    pub resume: WaveResumeKind,
    /// Where the slice budget comes from. Detected when unset.
    #[param]
    pub slice_budget: WaveSliceBudgetKind,
    /// The budget, in nanoseconds, when SliceBudget is Fixed.
    #[param(validate_with = above_zero_u64)]
    pub slice_budget_ns: Option<u64>,
    /// How long block zero waits for every block at the end of a slice.
    /// No limit when unset.
    #[param]
    pub done_deadline_ns: Option<u64>,
    /// Records in the wave's reorder buffer, one per segment id. None
    /// when unset.
    #[param]
    pub rob_capacity: Option<u32>,
    /// The lane whose team runs the wave. Lane zero's team when unset.
    #[param]
    pub lane: Option<u32>,
}

/// The frontier a wave is created with, as the planner's enum.
pub type FrontierKindParam = crate::gpupeer::FrontierKind;

impl Cmdlet for NewFlynnelGpuWave {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        use flynnel::gpu_peer::wave::{Frontier, Resume, RobSpec, SliceBudget, WaveSpec};
        use std::time::Duration;
        let frontier = match self.frontier {
            crate::gpupeer::FrontierKind::Global => {
                if self.rebalance_every.is_some() {
                    return Err(arg_err(
                        "RebalanceEvery applies to a Partition frontier; a Global one meets every \
                         generation",
                    )
                    .terminating());
                }
                Frontier::Global
            }
            crate::gpupeer::FrontierKind::Partition => Frontier::Partition {
                rebalance_every: match self.rebalance_every {
                    None => None,
                    Some(n) => Some(std::num::NonZeroU32::new(n).ok_or_else(|| {
                        arg_err("RebalanceEvery must be above zero; leave it unset for never")
                            .terminating()
                    })?),
                },
            },
        };
        let slice_budget = match (self.slice_budget, self.slice_budget_ns) {
            (WaveSliceBudgetKind::Fixed, Some(ns)) if ns > 0 => SliceBudget::Fixed(Duration::from_nanos(ns)),
            (WaveSliceBudgetKind::Fixed, _) => {
                return Err(arg_err("a Fixed slice budget needs SliceBudgetNs above zero").terminating());
            }
            (_, Some(_)) => {
                return Err(arg_err("SliceBudgetNs goes with SliceBudget Fixed").terminating());
            }
            (WaveSliceBudgetKind::Detected, None) => SliceBudget::Detected,
            (WaveSliceBudgetKind::Unbounded, None) => SliceBudget::Unbounded,
        };
        let spec = WaveSpec {
            roots: std::mem::take(&mut self.roots),
            id_capacity: self.id_capacity,
            arena_bytes: self.arena_bytes.unwrap_or(0),
            frontier,
            resume: match self.resume {
                WaveResumeKind::Device => Resume::Device,
                WaveResumeKind::Host => Resume::Host,
            },
            slice_budget,
            barrier_deadline: Duration::from_nanos(self.barrier_deadline_ns),
            done_deadline: self.done_deadline_ns.map(Duration::from_nanos),
            longest_generation_seed: Duration::from_nanos(self.longest_generation_seed_ns),
            rob: self.rob_capacity.map(|capacity| RobSpec { capacity }),
        };
        with_running(|_| Ok(()))?;
        let action = format!(
            "create a wave with {} roots and room for {} segment ids",
            spec.roots.len(),
            spec.id_capacity
        );
        if !ps.should_process("the GPU peer", &action)? {
            return Ok(());
        }
        let lane = self.lane;
        let row = with_running(|run| {
            let wave = match lane {
                Some(l) => run.peer.create_wave_on_lane(&spec, l).map_err(peer_err)?,
                None => run.peer.create_wave(&spec).map_err(peer_err)?,
            };
            Ok(run.register_wave(wave))
        })?;
        ps.write(row)
    }
}

/// What a wave's header records about its run so far.
#[psclass(name = "Flynnel.GpuWaveStats")]
#[derive(Clone, Default)]
pub struct GpuWaveStats {
    /// How its last slice ended.
    pub slice_state: WaveSliceStateKind,
    /// Slices run.
    pub slices: u32,
    /// Slices that yielded their slot.
    pub yields: u32,
    /// Generations completed.
    pub generations: u32,
    /// Longest wait at a generation barrier, nanoseconds.
    pub barrier_wait_max_ns: u32,
    /// Every barrier wait summed, nanoseconds, recorded in 1024 ns units.
    pub barrier_wait_sum_ns: u64,
    /// Barriers whose deadline passed.
    pub barrier_timeouts: u32,
    /// Gaps in the wave's barrier and slice-end waits that their
    /// deadlines left out as pauses of the whole context.
    pub barrier_pauses: u32,
    /// Largest skew between blocks starting a slice, nanoseconds.
    pub start_skew_max_ns: u32,
    /// Longest generation, nanoseconds.
    pub longest_generation_ns: u32,
    /// How uneven the blocks' frontiers were, parts per thousand.
    pub imbalance_per_mille: u32,
    /// Rebalances run.
    pub rebalances: u32,
    /// Segment ids moved between blocks by rebalances.
    pub moved_ids: u32,
    /// Device time across every slice, nanoseconds.
    pub elapsed_ns: u64,
    /// Device time spent rebalancing, nanoseconds.
    pub rebalance_ns: u64,
    /// Arena bytes segment state has used.
    pub arena_used_bytes: u32,
    /// Segment ids pushed into the frontier.
    pub pushed: u32,
    /// Segments the reorder buffer has committed.
    pub rob_committed: u32,
    /// Whether the wave failed.
    pub failed: bool,
    /// The lowest failing segment; null when the failure is not tied to
    /// one, or nothing failed.
    pub failure_segment: Option<u32>,
    /// The largest failure code: below 0xF000 the op's own, and the wave's
    /// from 0xF001 (ids) to 0xF006 (reorder buffer). Null when nothing
    /// failed.
    pub failure_code: Option<u32>,
    /// Blocks in the team; Get-FlynnelGpuWaveBlock reads each.
    pub blocks: u32,
}

/// Looks a wave up in the registry, refusing one from another peer.
fn wave_of(run: &Running, w: &GpuWave) -> PsResult<flynnel::gpu_peer::wave::Wave> {
    check_epoch(run, w.epoch, "wave")?;
    run.wave(w.id)
}

/// Reads what a wave's header records about its run, between slices.
///
/// # Examples
///
/// `Get-FlynnelGpuWave -Wave $w`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelGpuWave",
    alias = "Get-FlyGpuWave",
    output = ["Flynnel.GpuWaveStats"]
)]
#[derive(Default)]
pub struct GetFlynnelGpuWave {
    /// The wave, as New-FlynnelGpuWave wrote it.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub wave: GpuWave,
}

impl Cmdlet for GetFlynnelGpuWave {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        use flynnel::gpu_peer::wave::SliceState;
        let w = self.wave.clone();
        let s = with_running(|run| {
            let wave = wave_of(run, &w)?;
            run.peer.wave_stats(&wave).map_err(peer_err)
        })?;
        ps.write(GpuWaveStats {
            slice_state: match s.slice_state {
                SliceState::Running => WaveSliceStateKind::Running,
                SliceState::Yielded => WaveSliceStateKind::Yielded,
                SliceState::Continue => WaveSliceStateKind::Continue,
                SliceState::Finished => WaveSliceStateKind::Finished,
                SliceState::Failed => WaveSliceStateKind::Failed,
            },
            slices: s.slices,
            yields: s.yields,
            generations: s.generations,
            barrier_wait_max_ns: s.barrier_wait_max_ns,
            barrier_wait_sum_ns: s.barrier_wait_sum_ns,
            barrier_timeouts: s.barrier_timeouts,
            barrier_pauses: s.barrier_pauses,
            start_skew_max_ns: s.start_skew_max_ns,
            longest_generation_ns: s.longest_generation_ns,
            imbalance_per_mille: s.imbalance_per_mille,
            rebalances: s.rebalances,
            moved_ids: s.moved_ids,
            elapsed_ns: s.elapsed_ns,
            rebalance_ns: s.rebalance_ns,
            arena_used_bytes: s.arena_used_bytes,
            pushed: s.pushed,
            rob_committed: s.rob_committed,
            failed: s.failure.is_some(),
            failure_segment: s.failure.and_then(|f| f.segment),
            failure_code: s.failure.map(|f| f.code),
            blocks: s.blocks.len() as u32,
        })
    }
}

/// One block of a wave's team.
#[psclass(name = "Flynnel.GpuWaveBlock")]
#[derive(Clone, Default)]
pub struct GpuWaveBlock {
    /// The block's place in the team.
    pub block: u32,
    /// Where its share of the frontier starts.
    pub start: u32,
    /// Where it ends.
    pub end: u32,
    /// Segment ids it has pushed.
    pub pushed: u32,
    /// Generations it has completed.
    pub generations: u32,
}

/// Reads each block of a wave's team: its frontier range, what it pushed
/// and how many generations it completed.
///
/// # Examples
///
/// `Get-FlynnelGpuWaveBlock -Wave $w`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelGpuWaveBlock",
    alias = "Get-FlyGpuWaveBlock",
    supports_paging,
    output = ["Flynnel.GpuWaveBlock"]
)]
#[derive(Default)]
pub struct GetFlynnelGpuWaveBlock {
    /// The wave, as New-FlynnelGpuWave wrote it.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub wave: GpuWave,
}

impl Cmdlet for GetFlynnelGpuWaveBlock {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let w = self.wave.clone();
        let s = with_running(|run| {
            let wave = wave_of(run, &w)?;
            run.peer.wave_stats(&wave).map_err(peer_err)
        })?;
        let rows: Vec<GpuWaveBlock> = s
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| GpuWaveBlock {
                block: i as u32,
                start: b.start,
                end: b.end,
                pushed: b.pushed,
                generations: b.generations,
            })
            .collect();
        crate::paging::write_paged(ps, rows)
    }
}

/// One row of a wave's reorder buffer: a root and how far its subtree
/// has committed.
#[psclass(name = "Flynnel.GpuWaveRow")]
#[derive(Clone, Default)]
pub struct GpuWaveRow {
    /// The row's root segment.
    pub root: u32,
    /// The last segment committed in pre-order; null before any.
    pub committed_through: Option<u32>,
    /// Whether every segment under the root has committed.
    pub complete: bool,
    /// The first segment refused, in pre-order; null when none was.
    pub first_refused: Option<u32>,
    /// The lowest segment id refused; null when none was.
    pub lowest_refused: Option<u32>,
    /// Whether the root itself retired.
    pub root_retired: bool,
    /// Segments committed under the root.
    pub committed: u32,
}

/// Reads every row of a wave's reorder buffer, in root order, between
/// slices.
///
/// # Examples
///
/// `Get-FlynnelGpuWaveRow -Wave $w | Where-Object Complete`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelGpuWaveRow",
    alias = "Get-FlyGpuWaveRow",
    supports_paging,
    output = ["Flynnel.GpuWaveRow"]
)]
#[derive(Default)]
pub struct GetFlynnelGpuWaveRow {
    /// The wave, as New-FlynnelGpuWave wrote it.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub wave: GpuWave,
}

impl Cmdlet for GetFlynnelGpuWaveRow {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let w = self.wave.clone();
        let rows = with_running(|run| {
            let wave = wave_of(run, &w)?;
            run.peer.wave_rows(&wave).map_err(peer_err)
        })?;
        let rows: Vec<GpuWaveRow> = rows
            .into_iter()
            .map(|r| GpuWaveRow {
                root: r.root,
                committed_through: r.committed_through,
                complete: r.complete,
                first_refused: r.first_refused,
                lowest_refused: r.lowest_refused,
                root_retired: r.root_retired,
                committed: r.committed,
            })
            .collect();
        crate::paging::write_paged(ps, rows)
    }
}

/// Links segments into a wave from the host, between slices: each Id
/// becomes the next child of the Parent at the same position and joins
/// the pending frontier.
///
/// The wave needs a reorder buffer, and every id has to be below its
/// capacity.
///
/// # Examples
///
/// `Add-FlynnelGpuWaveSegment -Wave $w -Parent 0,0 -Id 4,5`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Add",
    noun = "FlynnelGpuWaveSegment",
    alias = "Add-FlyGpuWaveSegment",
    supports_should_process,
    confirm_impact = "Low",
    output = []
)]
#[derive(Default)]
pub struct AddFlynnelGpuWaveSegment {
    /// The wave, as New-FlynnelGpuWave wrote it.
    #[param(mandatory, position = 0)]
    pub wave: GpuWave,
    /// Each new segment's parent, position by position with Id.
    #[param(mandatory, position = 1)]
    pub parent: Vec<u32>,
    /// The new segments.
    #[param(mandatory, position = 2)]
    pub id: Vec<u32>,
}

impl Cmdlet for AddFlynnelGpuWaveSegment {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        if self.parent.len() != self.id.len() {
            return Err(arg_err(format!(
                "Parent has {} entries and Id {}; each new segment needs its parent",
                self.parent.len(),
                self.id.len()
            ))
            .terminating());
        }
        let pairs: Vec<(u32, u32)> = self.parent.iter().copied().zip(self.id.iter().copied()).collect();
        let w = self.wave.clone();
        with_running(|run| wave_of(run, &w).map(drop))?;
        let action = format!("link {} segments into its pending frontier", pairs.len());
        if !ps.should_process(&format!("wave {}", w.id), &action)? {
            return Ok(());
        }
        with_running(|run| {
            let wave = wave_of(run, &w)?;
            run.peer.push_wave_segments(&wave, &pairs).map_err(peer_err)
        })
    }
}

/// Reports host-run segments into a wave's reorder buffer, between
/// slices; their rows move at block zero's next walk.
///
/// # Examples
///
/// `Set-FlynnelGpuWaveSegment -Wave $w -Id 4,5 -Report Retired`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Set",
    noun = "FlynnelGpuWaveSegment",
    alias = "Set-FlyGpuWaveSegment",
    supports_should_process,
    confirm_impact = "Low",
    output = []
)]
#[derive(Default)]
pub struct SetFlynnelGpuWaveSegment {
    /// The wave, as New-FlynnelGpuWave wrote it.
    #[param(mandatory, position = 0)]
    pub wave: GpuWave,
    /// The segments reported.
    #[param(mandatory, position = 1)]
    pub id: Vec<u32>,
    /// What each of them did.
    #[param(mandatory, position = 2)]
    pub report: WaveSegmentReportKind,
}

impl Cmdlet for SetFlynnelGpuWaveSegment {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        use flynnel::gpu_peer::wave::SegmentReport;
        let (report, said) = match self.report {
            WaveSegmentReportKind::Expanded => (SegmentReport::Expanded, "expanded"),
            WaveSegmentReportKind::Refused => (SegmentReport::Refused, "refused"),
            WaveSegmentReportKind::Retired => (SegmentReport::Retired, "retired"),
        };
        let reports: Vec<(u32, SegmentReport)> = self.id.iter().map(|&id| (id, report)).collect();
        let w = self.wave.clone();
        with_running(|run| wave_of(run, &w).map(drop))?;
        let action = format!(
            "report {} segments to its reorder buffer as {said}",
            reports.len()
        );
        if !ps.should_process(&format!("wave {}", w.id), &action)? {
            return Ok(());
        }
        with_running(|run| {
            let wave = wave_of(run, &w)?;
            run.peer.report_wave_segments(&wave, &reports).map_err(peer_err)
        })
    }
}

/// What one wave costs on the running peer's device, from its wave
/// calibration or the stored record of one.
#[psclass(name = "Flynnel.GpuWaveCosts")]
#[derive(Clone, Default)]
pub struct GpuWaveCosts {
    /// The team width they were measured at.
    pub width: u32,
    /// A generation barrier, nanoseconds.
    pub barrier_ns: u64,
    /// A generation's fixed cost, nanoseconds.
    pub fixed_ns: u64,
    /// A segment's cost, picoseconds.
    pub segment_ps: u64,
    /// A rebalance's fixed cost, nanoseconds.
    pub rebalance_fixed_ns: u64,
    /// Moving one id in a rebalance, picoseconds.
    pub copy_ps_per_id: u64,
    /// Skew between blocks starting a slice, nanoseconds.
    pub start_skew_ns: u64,
    /// A generation, nanoseconds.
    pub generation_ns: u64,
}

/// Reads what waves cost on the running peer's device, or warns that
/// nothing has measured them at lane zero's team width.
///
/// # Examples
///
/// `Get-FlynnelGpuWaveCost`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelGpuWaveCost",
    alias = "Get-FlyGpuWaveCost",
    output = ["Flynnel.GpuWaveCosts"]
)]
#[derive(Default)]
pub struct GetFlynnelGpuWaveCost {}

impl Cmdlet for GetFlynnelGpuWaveCost {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let costs = with_running(|run| Ok(run.peer.wave_costs()))?;
        let Some(c) = costs else {
            pwrs::warning!(
                ps,
                "no wave costs are measured or stored for this device at lane zero's team width"
            )?;
            return Ok(());
        };
        ps.write(GpuWaveCosts {
            width: c.width,
            barrier_ns: c.barrier_ns,
            fixed_ns: c.fixed_ns,
            segment_ps: c.segment_ps,
            rebalance_fixed_ns: c.rebalance_fixed_ns,
            copy_ps_per_id: c.copy_ps_per_id,
            start_skew_ns: c.start_skew_ns,
            generation_ns: c.generation_ns,
        })
    }
}

/// Runs a slice of a wave through a user op whose source follows the flw_
/// loop, and returns the ticket a wait names. The wave's host pushes and
/// reports wait until that ticket retires.
///
/// # Examples
///
/// `Submit-FlynnelGpuWave -Wave $w -Op 100 | Wait-FlynnelGpuOp`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Submit",
    noun = "FlynnelGpuWave",
    alias = "Submit-FlyGpuWave",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuTicket"]
)]
#[derive(Default)]
pub struct SubmitFlynnelGpuWave {
    /// The wave, as New-FlynnelGpuWave wrote it.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub wave: GpuWave,
    /// The user op that runs the slice.
    #[param(mandatory, position = 1)]
    pub op: u32,
    /// The arguments the op reads from its payload, as an array of numbers of
    /// one type.
    #[param]
    pub arguments: PsObject,
}

impl Cmdlet for SubmitFlynnelGpuWave {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (id, epoch, op) = (self.wave.id, self.wave.epoch, self.op);
        let args = bytes_when_given(&self.arguments, "-Arguments")?;
        with_running(|run| {
            check_epoch(run, epoch, "wave")?;
            check_user_ops(run)
        })?;
        if !ps.should_process(&format!("wave {id}"), &format!("run a slice of it through user op {op}"))? {
            return Ok(());
        }
        let ticket = with_running(|run| {
            check_epoch(run, epoch, "wave")?;
            check_user_ops(run)?;
            let ticket = run.submit_wave(id, op, &args)?;
            run.outstanding_push(ticket);
            Ok(GpuTicket { epoch: run.epoch, lane: ticket.lane, seq: ticket.seq })
        })?;
        ps.write(ticket)
    }
}

/// Measures what waves cost on this device at lane zero's team, stores the
/// costs on the peer and writes them to the device's stored record, where
/// Get-FlynnelGpuWaveCost and the next peer on the device read them.
///
/// It runs calibration waves through Flynnel's own op, which comes with any
/// user ops the peer composed, and reaps its own tickets, so it is refused
/// while any ticket is outstanding or the poller is paused.
///
/// # Examples
///
/// `Measure-FlynnelGpuWaveCost`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Measure",
    noun = "FlynnelGpuWaveCost",
    alias = "Measure-FlyGpuWaveCost",
    output = ["Flynnel.GpuWaveCosts"]
)]
#[derive(Default)]
pub struct MeasureFlynnelGpuWaveCost {}

impl Cmdlet for MeasureFlynnelGpuWaveCost {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let c = with_running(|run| {
            check_user_ops(run)?;
            if run.peer.poller_paused() {
                return Err(arg_err(
                    "the poller is paused, and calibration waves run on it; Resume-FlynnelGpuPoller first",
                )
                .terminating());
            }
            let pending = run.outstanding_total();
            if pending > 0 {
                return Err(arg_err(format!(
                    "{pending} ticket(s) are outstanding; calibration reaps tickets of its own and a \
                     lane reaps only in order, so wait on them first"
                ))
                .terminating());
            }
            run.peer.calibrate_waves().map_err(peer_err)
        })?;
        ps.write(GpuWaveCosts {
            width: c.width,
            barrier_ns: c.barrier_ns,
            fixed_ns: c.fixed_ns,
            segment_ps: c.segment_ps,
            rebalance_fixed_ns: c.rebalance_fixed_ns,
            copy_ps_per_id: c.copy_ps_per_id,
            start_skew_ns: c.start_skew_ns,
            generation_ns: c.generation_ns,
        })
    }
}

/// Frees a wave's span. A wave named a second time, or one from a peer
/// since removed, is refused.
///
/// # Examples
///
/// `Remove-FlynnelGpuWave -Wave $w`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Remove",
    noun = "FlynnelGpuWave",
    alias = "Remove-FlyGpuWave",
    supports_should_process,
    confirm_impact = "Medium",
    output = []
)]
#[derive(Default)]
pub struct RemoveFlynnelGpuWave {
    /// The wave, as New-FlynnelGpuWave wrote it.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub wave: GpuWave,
}

impl Cmdlet for RemoveFlynnelGpuWave {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let w = self.wave.clone();
        with_running(|run| wave_of(run, &w).map(drop))?;
        if !ps.should_process(&format!("wave {}", w.id), "free its span")? {
            return Ok(());
        }
        with_running(|run| {
            check_epoch(run, w.epoch, "wave")?;
            let wave = run.take_wave(w.id)?;
            run.peer.release_wave(wave).map_err(peer_err)
        })
    }
}

// ---------------------------------------------------------------------
// A buffer mirrored between host and device
// ---------------------------------------------------------------------

/// Where a mirrored buffer's current bytes are.
#[psenum(name = "Flynnel.MirrorState")]
#[derive(Clone, Copy, Default)]
pub enum MirrorStateKind {
    /// On the host only.
    #[default]
    Host,
    /// On the device only.
    Device,
    /// On both, the same.
    Both,
}

/// A buffer the module stores on whichever side last worked on it.
#[psclass(name = "Flynnel.GpuMirror")]
#[derive(Clone, Default)]
pub struct GpuMirror {
    /// The peer it belongs to.
    pub epoch: u64,
    /// Its name in this module's registry.
    pub id: u64,
    /// Bytes stored.
    pub bytes: u64,
    /// Where its current bytes are.
    pub state: MirrorStateKind,
}

/// Makes a mirrored buffer from an array of numbers.
///
/// A mirror moves between host and device through a slot, so it has room
/// for one block at most, in whole 32-bit words, and its moves are refused
/// while a ticket is outstanding or the poller is paused.
///
/// # Examples
///
/// `$m = New-FlynnelGpuMirror -Data ([float[]](1.5, 2.5, 3.5))`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelGpuMirror",
    alias = "New-FlyGpuMirror",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuMirror"]
)]
#[derive(Default)]
pub struct NewFlynnelGpuMirror {
    /// The array of numbers to mirror, all of one type.
    #[param(mandatory, position = 0)]
    pub data: PsObject,
}

impl Cmdlet for NewFlynnelGpuMirror {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let data = bytes_of(&self.data, "-Data")?;
        let len = data.len();
        with_running(|run| check_slot_path(run, len))?;
        let action = format!("mirror {len} bytes between the host and the device");
        if !ps.should_process("the GPU peer", &action)? {
            return Ok(());
        }
        let row = with_running(|run| {
            check_slot_path(run, data.len())?;
            let len = data.len();
            Ok(run.register_mirror(flynnel::gpu_peer::hybrid::MirrorBuf::new(data), len))
        })?;
        ps.write(row)
    }
}

/// What one adaptive step over a mirror used.
#[psclass(name = "Flynnel.GpuMirrorStep")]
#[derive(Clone, Default)]
pub struct GpuMirrorStep {
    /// Where the step ran.
    pub placement: crate::hybrid::PlacementKind,
    /// Where the mirror's current bytes are after it.
    pub state: MirrorStateKind,
}

/// Adds one to every 32-bit float of a mirror, on the host or the device
/// as this call site has measured to be cheaper, data movement included.
///
/// The host side and the device side are the same operation, so the
/// result is the same wherever it ran; a race runs both on equal inputs
/// and keeps the host's.
///
/// # Examples
///
/// `Invoke-FlynnelGpuMirror -Mirror $m`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelGpuMirror",
    alias = "Invoke-FlyGpuMirror",
    output = ["Flynnel.GpuMirrorStep"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct InvokeFlynnelGpuMirror {
    /// The mirror to work on.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub mirror: GpuMirror,
    /// The plan whose site records the placement measurements. A bare
    /// plan at the mirror's size when unset.
    #[param]
    pub plan: Option<crate::plan::Plan>,
}

impl Cmdlet for InvokeFlynnelGpuMirror {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelGpuMirror {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelGpuMirror {
    /// Runs one adaptive step over the mirror and writes it to `out`: the
    /// pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        use flynnel::gpu_peer::hybrid::{ADD1_F32_RESIDENT, add1_f32_cpu, hybrid_auto_resident};
        let m = self.mirror.clone();
        let mut plan = match self.plan.as_ref() {
            Some(p) => p.to_job_plan()?,
            None => flynnel::JobPlan::bare(0, m.bytes as u32),
        };
        plan.batch_size = m.bytes as u32;
        let plan = crate::scope::lane(plan);
        let step = with_running(|run| {
            check_epoch(run, m.epoch, "mirror")?;
            check_slot_path(run, m.bytes as usize)?;
            let (peer, mirror) = run.peer_and_mirror(m.id)?;
            let placement =
                hybrid_auto_resident(&plan, peer, mirror, ADD1_F32_RESIDENT, add1_f32_cpu)
                    .map_err(peer_err)?;
            Ok(GpuMirrorStep {
                placement: placement.into(),
                state: mirror_state(mirror.state()),
            })
        })?;
        out.write(step)
    }
}

fn mirror_state(s: flynnel::gpu_peer::hybrid::MirrorState) -> MirrorStateKind {
    use flynnel::gpu_peer::hybrid::MirrorState;
    match s {
        MirrorState::Host => MirrorStateKind::Host,
        MirrorState::Device => MirrorStateKind::Device,
        MirrorState::Both => MirrorStateKind::Both,
    }
}

/// Reads a mirror's current numbers, fetching them from the device first
/// when only the device has them.
///
/// -As names the type of the numbers. Without it the array is a byte[].
///
/// # Examples
///
/// `Read-FlynnelGpuMirror -Mirror $m -As Single`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Read",
    noun = "FlynnelGpuMirror",
    alias = "Read-FlyGpuMirror",
    output = ["System.Byte[]"]
)]
#[derive(Default)]
pub struct ReadFlynnelGpuMirror {
    /// The mirror.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub mirror: GpuMirror,
    /// The type of the numbers to return. Byte when unset.
    #[param(position = 1)]
    pub r#as: NumberType,
}

impl Cmdlet for ReadFlynnelGpuMirror {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let m = self.mirror.clone();
        let bytes = with_running(|run| {
            check_epoch(run, m.epoch, "mirror")?;
            check_slot_path(run, m.bytes as usize)?;
            let (peer, mirror) = run.peer_and_mirror(m.id)?;
            Ok(mirror.host_bytes(peer).map_err(peer_err)?.to_vec())
        })?;
        write_numbers(ps, self.r#as, bytes.len(), |out| {
            out.copy_from_slice(&bytes);
            Ok(())
        })
    }
}

/// Frees a mirror: its device copy, if it has one, goes back to the
/// pool. A mirror named a second time is refused.
///
/// # Examples
///
/// `Remove-FlynnelGpuMirror -Mirror $m`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Remove",
    noun = "FlynnelGpuMirror",
    alias = "Remove-FlyGpuMirror",
    supports_should_process,
    confirm_impact = "Medium",
    output = []
)]
#[derive(Default)]
pub struct RemoveFlynnelGpuMirror {
    /// The mirror.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub mirror: GpuMirror,
}

impl Cmdlet for RemoveFlynnelGpuMirror {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let m = self.mirror.clone();
        with_running(|run| {
            check_epoch(run, m.epoch, "mirror")?;
            check_slot_path(run, m.bytes as usize)?;
            run.peer_and_mirror(m.id).map(drop)
        })?;
        if !ps.should_process(
            &format!("mirror {}", m.id),
            "free it, its device copy back to the pool",
        )? {
            return Ok(());
        }
        with_running(|run| {
            check_epoch(run, m.epoch, "mirror")?;
            check_slot_path(run, m.bytes as usize)?;
            let mut mirror = run.take_mirror(m.id)?;
            mirror.evict(&mut run.peer).map_err(peer_err)
        })
    }
}
