//! Recipe pins: resident bytes a registered user op computes on the device
//! from resident inputs, so that none of them cross the bus.
//!
//! [`GpuPeer::register_recipe`] pairs a user op with a host implementation
//! of the same arithmetic, and [`GpuPeer::pin_recipe`] returns an ordinary
//! [`ResidentHandle`] holding the output. Each call routes by measurement:
//! the op runs on the device when that materializes the bytes at the bus
//! rate or better, or faster than the host route does, and the host route
//! fetches the inputs, runs the host implementation and ships the output
//! otherwise. Both routes give the same bytes, because an op's first call
//! runs both and compares them, and an op that differs is refused.
//!
//! A caller whose host implementation cannot be a Rust closure, such as a
//! script that must run on its own thread, declares the op with
//! [`GpuPeer::declare_recipe`] and drives a call as two steps:
//! [`GpuPeer::begin_recipe`] returns the host's part of the call, and
//! [`GpuPeer::finish_recipe`] takes the bytes it computed.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::lanes::Ticket;
use super::layout::{self, RESIDENT_PARAMS_BYTES, STATUS_DONE};
use super::{GpuPeer, GpuPeerError, ResidentHandle, op_count, user_payload};

/// Timed runs kept for each route of an op and size class. The route's rate
/// is the best of them, since noise only ever slows a run.
const ROUTE_SAMPLES: usize = 3;
/// Calls of a size class from one timed device run to the next, once the
/// class has its first samples.
const RESAMPLE_EVERY: u64 = 256;
/// How long a timed device run is waited for.
const RECIPE_WAIT: Duration = Duration::from_secs(60);
/// The most one bus measurement ships.
const BUS_PROBE_MAX_BYTES: usize = 64 << 20;
/// Ships in one bus measurement. The faster counts, since the first can
/// include the driver's setup.
const BUS_PROBE_SHIPS: usize = 2;

/// The refusal an op gets once its device and host bytes have differed.
const NOT_EXACT: GpuPeerError = GpuPeerError::Unavailable(
    "this recipe's op computed other bytes on the device than on the host, so it is refused",
);

/// The refusal a host implementation's output of the wrong length gets.
const WRONG_LENGTH: GpuPeerError = GpuPeerError::Unavailable(
    "a recipe's host implementation must give exactly the output's length",
);

/// A recipe's host implementation: the inputs' bytes in the order the call
/// named them, the call's params, and the output to fill.
type HostOp = dyn Fn(&[&[u8]], &[u8], &mut [u8]) + Send + Sync;

/// The result of [`GpuPeer::pin_recipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecipePin {
    /// The output, released with [`GpuPeer::unpin`] like any resident
    /// handle.
    pub handle: ResidentHandle,
    /// The op's slot when the output is still the device's to finish. Its
    /// bytes are there once this completes, and it is reaped in its lane's
    /// order like any ticket. `None` when the bytes were in place before
    /// the call returned.
    pub ticket: Option<Ticket>,
}

/// What [`GpuPeer::pin_recipe`] routes one op's calls of one size class by,
/// in gigabytes per second, which is bytes per nanosecond.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecipeRates {
    /// The best of the device route's newest timed runs, from submit to
    /// done.
    pub device_gb_per_s: f64,
    /// The best of the host route's newest timed runs, from the first fetch
    /// of an input to the end of the ship, or `None` while it has not been
    /// timed. An op's first call times it, and so does a size whose device
    /// route falls below the bus rate; every call that takes the route
    /// records its time.
    pub host_gb_per_s: Option<f64>,
    /// The rate of a ship of this size class alone.
    pub bus_gb_per_s: f64,
    /// Whether these calls run on the device.
    pub on_device: bool,
}

/// What a call from [`GpuPeer::begin_recipe`] needs next.
#[derive(Debug)]
pub enum RecipeStep {
    /// Nothing from the host: the output is pinned, in place or on its way.
    Pinned(RecipePin),
    /// The host implementation's bytes, for [`GpuPeer::finish_recipe`].
    NeedsHost(RecipeHostWork),
}

/// A recipe call waiting on its host implementation. Its output's blocks stay
/// claimed until it goes back through [`GpuPeer::finish_recipe`] or
/// [`GpuPeer::abandon_recipe`], and the peer may serve other calls meanwhile.
#[derive(Debug)]
#[must_use = "a recipe's blocks stay claimed until this goes to finish_recipe or abandon_recipe"]
pub struct RecipeHostWork {
    /// The inputs' bytes, in the order the call named them.
    pub inputs: Vec<Vec<u8>>,
    op: u32,
    class: u32,
    handle: ResidentHandle,
    stage: HostStage,
    /// What fetching the inputs took.
    fetching: Duration,
    /// When the inputs were ready.
    ready: Instant,
}

impl RecipeHostWork {
    /// The output's length, which is what the host implementation must give.
    pub fn bytes(&self) -> usize {
        self.handle.len()
    }
}

/// Why a call needs its host implementation.
#[derive(Debug, Clone, Copy)]
enum HostStage {
    /// An op's first call, finished on the device at this rate, its ticket
    /// reaped: the host's bytes are compared with the device's.
    Proof { device: f64 },
    /// A call on the host route: the host's bytes are the output.
    Route,
    /// A size whose device route fell below the bus rate, finished on the
    /// device with this ticket outstanding: the host route is timed.
    Timing { ticket: Ticket },
}

/// One registered op.
struct RecipeOp {
    /// `None` for an op from [`GpuPeer::declare_recipe`], whose caller
    /// computes the host's bytes.
    host: Option<Arc<HostOp>>,
    /// Bytes the device's output differed from the host's on the op's first
    /// call, or `None` before that call.
    residual: Option<u64>,
}

/// The ops a recipe pin may run, and what their calls route by.
#[derive(Default)]
pub(super) struct Recipes {
    ops: HashMap<u32, RecipeOp>,
    /// By op and size class.
    routes: HashMap<(u32, u32), Routing>,
    /// A ship's rate by size class, in bytes per nanosecond.
    bus: HashMap<u32, f64>,
}

/// One route's newest timed runs, in bytes per nanosecond.
#[derive(Default)]
struct RouteRates {
    /// A zero is a run not yet timed.
    newest: [f64; ROUTE_SAMPLES],
    /// Runs timed so far, which also names the next to replace.
    taken: u64,
}

impl RouteRates {
    fn best(&self) -> f64 {
        self.newest.iter().copied().fold(0.0, f64::max)
    }

    fn record(&mut self, rate: f64) {
        self.newest[(self.taken % ROUTE_SAMPLES as u64) as usize] = rate;
        self.taken += 1;
    }
}

/// The measurements one op's calls of one size class route by.
#[derive(Default)]
struct Routing {
    device: RouteRates,
    host: RouteRates,
    /// Calls so far.
    calls: u64,
}

impl Routing {
    /// Whether the next call runs on the device and waits to time it.
    fn times_the_device(&self) -> bool {
        self.device.taken < ROUTE_SAMPLES as u64 || self.calls.is_multiple_of(RESAMPLE_EVERY)
    }

    /// Whether the host route has to be timed before the calls can route:
    /// the device is below the bus rate, which is all that matters above it,
    /// and the host route has no rate yet.
    fn wants_host_rate(&self, bus: f64) -> bool {
        self.device.taken >= ROUTE_SAMPLES as u64 && self.host.taken == 0 && self.device.best() < bus
    }

    /// Whether calls run on the device: the host route ships the bytes, so
    /// a device at the bus rate beats it however it computes them, and below
    /// that the routes' own rates set which one runs.
    fn on_device(&self, bus: f64) -> bool {
        let device = self.device.best();
        device >= bus || self.host.taken == 0 || device >= self.host.best()
    }
}

/// The power of two below `bytes`, which keys a call's measurements. A
/// route's fixed costs dominate a small call and its rate a large one, so
/// one rate does not serve every size.
fn size_class(bytes: usize) -> u32 {
    bytes.max(1).ilog2()
}

/// Bytes per nanosecond over `elapsed`.
fn rate(bytes: usize, elapsed: Duration) -> f64 {
    bytes as f64 / elapsed.as_nanos().max(1) as f64
}

/// How long the arguments of a call with these inputs and params are.
fn recipe_args_len(inputs: usize, params: usize) -> usize {
    8 + 16 * inputs + params
}

/// A call's arguments, as [`GpuPeer::pin_recipe`] documents them, for an
/// output whose span starts at block `first`.
fn recipe_args(first: u32, block_bytes: u32, inputs: &[&ResidentHandle], params: &[u8]) -> Vec<u8> {
    let mut args = Vec::with_capacity(recipe_args_len(inputs.len(), params.len()));
    args.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    args.extend_from_slice(&(params.len() as u32).to_le_bytes());
    for input in inputs {
        let blocks = i64::from(input.block) - i64::from(first);
        args.extend_from_slice(&(blocks * i64::from(block_bytes)).to_le_bytes());
        args.extend_from_slice(&input.bytes.to_le_bytes());
    }
    args.extend_from_slice(params);
    args
}

/// One recipe call, with its output's span claimed.
struct RecipeCall<'a> {
    op: u32,
    class: u32,
    inputs: &'a [&'a ResidentHandle],
    handle: ResidentHandle,
    payload: &'a [u8],
}

impl GpuPeer {
    /// Register the user op `op` for [`Self::pin_recipe`], with `host`
    /// computing what it computes: `host(inputs, params, output)` receives
    /// the inputs' bytes in the order a call names them, the call's params,
    /// and the output to fill, on the calling thread. Registering an op
    /// again replaces it and what was measured for it.
    ///
    /// The two must agree to the bit: the same IEEE add, multiply, divide
    /// and square root in the same order, compiled without contraction
    /// (`--fmad=false` in [`super::GpuPeerConfig::user_ops_nvrtc_options`]).
    /// The op's first call runs both and refuses the op if they differ, and
    /// later calls are not compared.
    ///
    /// Refused when `op` is not a user op or this peer composed none.
    pub fn register_recipe<F>(&mut self, op: u32, host: F) -> Result<(), GpuPeerError>
    where
        F: Fn(&[&[u8]], &[u8], &mut [u8]) + Send + Sync + 'static,
    {
        Self::recipe_op_allowed(self.user_ops, op)?;
        let host: Arc<HostOp> = Arc::new(host);
        self.recipes.ops.insert(op, RecipeOp { host: Some(host), residual: None });
        self.recipes.routes.retain(|(routed, _), _| *routed != op);
        Ok(())
    }

    /// Make the user op `op` a recipe whose host implementation is the
    /// caller's to run between [`Self::begin_recipe`] and
    /// [`Self::finish_recipe`], on the terms of [`Self::register_recipe`]. An
    /// op already registered or declared keeps what was measured for it.
    pub fn declare_recipe(&mut self, op: u32) -> Result<(), GpuPeerError> {
        Self::recipe_op_allowed(self.user_ops, op)?;
        self.recipes.ops.entry(op).or_insert(RecipeOp { host: None, residual: None });
        Ok(())
    }

    /// Forget the recipe `op` and everything measured for it, a refusal
    /// included, so its next registration or declaration starts afresh.
    /// Returns whether it was known.
    pub fn forget_recipe(&mut self, op: u32) -> bool {
        self.recipes.routes.retain(|(routed, _), _| *routed != op);
        self.recipes.ops.remove(&op).is_some()
    }

    fn recipe_op_allowed(user_ops: bool, op: u32) -> Result<(), GpuPeerError> {
        if !user_ops {
            return Err(GpuPeerError::Unavailable(
                "a recipe's op is a user op, and this peer composed none",
            ));
        }
        if op < layout::OP_USER_BASE || op == layout::OP_WAVE_CALIBRATE || op == u32::MAX {
            return Err(GpuPeerError::Unavailable("a recipe's op must be a user op of the caller's"));
        }
        Ok(())
    }

    /// Pin `bytes` bytes that the op registered with
    /// [`Self::register_recipe`] computes from resident `inputs`. The handle
    /// is an ordinary one, whichever route computed its bytes.
    ///
    /// The op receives the output's first block as `block`, `bytes` as
    /// `count`, and these arguments at `payload`, little-endian:
    ///
    /// | Offset | Type | Contents |
    /// |---|---|---|
    /// | 0 | `u32` | how many inputs |
    /// | 4 | `u32` | how many bytes of params |
    /// | 8, then every 16 | `i64` | an input's first byte, as an offset from `block` |
    /// | 16, then every 16 | `u64` | that input's length |
    /// | after the inputs | | `params` |
    ///
    /// Every input must have finished: nothing still running may write it,
    /// so a pin must have returned and a ticket must have completed. An
    /// imported buffer is refused as an input, and a call is refused while
    /// the poller is paused. The output rides the first input's lane, so
    /// that lane's team runs the op; with no inputs its lane follows from
    /// its block.
    ///
    /// The op's first call runs on the device, then on the host, and
    /// compares every byte. On any difference the op is refused from then
    /// on, this call returns an error with the output's blocks back in the
    /// pool, and [`Self::recipe_residual`] says how many bytes differed.
    /// That cost is the size of the call, so make an op's first call a small
    /// one. The call reaps its own ticket, so it is refused while its lane
    /// has an unreaped one, and it returns no ticket.
    ///
    /// Later calls route per op and per power of two of `bytes`. The first
    /// three of a size wait for the device and time it, and so does every
    /// 256th. A device at the bus rate or better keeps the calls. Below that
    /// the host route is timed once, and the faster route takes them. A call
    /// on the device that is not timed returns without waiting, and one on
    /// the host returns with its bytes in place and no ticket.
    /// [`Self::recipe_rates`] reports what a size routes by.
    pub fn pin_recipe(
        &mut self,
        op: u32,
        inputs: &[&ResidentHandle],
        params: &[u8],
        bytes: usize,
    ) -> Result<RecipePin, GpuPeerError> {
        let Some(recipe) = self.recipes.ops.get(&op) else {
            return Err(GpuPeerError::Unavailable("this op has no registered recipe"));
        };
        let Some(host) = recipe.host.as_ref().map(Arc::clone) else {
            return Err(GpuPeerError::Unavailable(
                "this recipe was declared with no host implementation, so its calls go through \
                 begin_recipe and finish_recipe",
            ));
        };
        match self.begin_recipe(op, inputs, params, bytes)? {
            RecipeStep::Pinned(pin) => Ok(pin),
            RecipeStep::NeedsHost(work) => {
                let mut output = vec![0u8; work.bytes()];
                let views: Vec<&[u8]> = work.inputs.iter().map(Vec::as_slice).collect();
                host(&views, params, &mut output);
                self.finish_recipe(work, &output)
            }
        }
    }

    /// [`Self::pin_recipe`] up to where the call needs its host
    /// implementation, for an op from [`Self::register_recipe`] or
    /// [`Self::declare_recipe`]. Everything [`Self::pin_recipe`] documents
    /// holds. A [`RecipeStep::NeedsHost`] is finished with
    /// [`Self::finish_recipe`] once the caller has computed the bytes, and
    /// the time between the two counts as the host route's, so a caller
    /// computes them straight away.
    pub fn begin_recipe(
        &mut self,
        op: u32,
        inputs: &[&ResidentHandle],
        params: &[u8],
        bytes: usize,
    ) -> Result<RecipeStep, GpuPeerError> {
        let Some(recipe) = self.recipes.ops.get(&op) else {
            return Err(GpuPeerError::Unavailable("this op has no registered recipe"));
        };
        let residual = recipe.residual;
        if residual.is_some_and(|differing| differing > 0) {
            return Err(NOT_EXACT);
        }
        if self.poller_paused() {
            return Err(GpuPeerError::Unavailable("a recipe's op runs on the poller, which is paused"));
        }
        if bytes == 0 {
            return Err(GpuPeerError::Unavailable("a recipe's output has no bytes"));
        }
        if inputs.iter().any(|input| input.is_imported()) {
            return Err(GpuPeerError::Unavailable(
                "a recipe's inputs are pool blocks, and one of these is an imported buffer",
            ));
        }
        let count = op_count(bytes as u64)?;
        let args_len = recipe_args_len(inputs.len(), params.len());
        let max = self.region.geometry().payload_max() - RESIDENT_PARAMS_BYTES;
        if args_len > max {
            return Err(GpuPeerError::PayloadTooLarge { len: args_len, max });
        }
        let first = self.alloc_bulk(bytes)?;
        let lanes = self.region.geometry().lanes.max(1);
        let lane = inputs.first().map_or(first % lanes, |input| input.lane);
        let handle = ResidentHandle::pooled(first, lane, bytes);
        if residual.is_none() && self.lane_set.in_flight(lane) != 0 {
            self.unpin(handle)?;
            return Err(GpuPeerError::Unavailable(
                "an op's first recipe reaps its own ticket, and its lane has older tickets to reap first",
            ));
        }
        let block_bytes = match self.pool.as_ref() {
            Some(pool) => pool.block_bytes(),
            None => return Err(GpuPeerError::Unavailable("resident pool disabled")),
        };
        let payload = user_payload(first, count, &recipe_args(first, block_bytes, inputs, params));
        let class = size_class(bytes);
        let bus = match self.bus_rate(class, first, bytes) {
            Ok(measured) => measured,
            Err(e) => {
                self.unpin(handle)?;
                return Err(e);
            }
        };
        let call = RecipeCall { op, class, inputs, handle, payload: &payload };
        if residual.is_none() { self.prove_recipe(&call) } else { self.route_recipe(&call, bus) }
    }

    /// Finish a call [`Self::begin_recipe`] left needing the host, with the
    /// bytes its host implementation computed. A pin whose op ran on the
    /// device, timing the host route, keeps its ticket and comes back whatever
    /// this measurement meets, since the device's bytes are in place. Any
    /// other refusal returns the output's blocks to the pool: output of the
    /// wrong length, or an op's first bytes differing from the device's.
    pub fn finish_recipe(&mut self, work: RecipeHostWork, output: &[u8]) -> Result<RecipePin, GpuPeerError> {
        let computing = work.ready.elapsed();
        let handle = work.handle;
        let right_length = output.len() == handle.len();
        match work.stage {
            HostStage::Proof { device } => {
                if !right_length {
                    self.unpin(handle)?;
                    return Err(WRONG_LENGTH);
                }
                if let Err(e) = self.compare_recipe(&work, output, computing, device) {
                    self.unpin(handle)?;
                    return Err(e);
                }
                Ok(RecipePin { handle, ticket: None })
            }
            HostStage::Route => {
                if !right_length {
                    self.unpin(handle)?;
                    return Err(WRONG_LENGTH);
                }
                if let Err(e) = self.ship_host_route(&work, output, computing) {
                    self.unpin(handle)?;
                    return Err(e);
                }
                Ok(RecipePin { handle, ticket: None })
            }
            HostStage::Timing { ticket } => {
                let timed = if right_length {
                    self.ship_host_route(&work, output, computing)
                } else {
                    Err(WRONG_LENGTH)
                };
                if let Err(e) = timed {
                    notice!("flynnel gpu_peer: timing recipe op {}'s host route failed: {e}", work.op);
                }
                Ok(RecipePin { handle, ticket: Some(ticket) })
            }
        }
    }

    /// Give up a call [`Self::begin_recipe`] left needing the host, when its
    /// host implementation failed. The output's blocks return to the pool
    /// unless the op already ran on the device, in which case its pin comes
    /// back with its ticket, as [`Self::finish_recipe`] would give it. An
    /// op's first call given up leaves the op unproven.
    pub fn abandon_recipe(&mut self, work: RecipeHostWork) -> Result<Option<RecipePin>, GpuPeerError> {
        match work.stage {
            HostStage::Proof { .. } | HostStage::Route => {
                self.unpin(work.handle)?;
                Ok(None)
            }
            HostStage::Timing { ticket } => Ok(Some(RecipePin { handle: work.handle, ticket: Some(ticket) })),
        }
    }

    /// How many bytes `op`'s device output differed from its host output on
    /// its first [`Self::pin_recipe`] call, or `None` before that call or
    /// for an op not registered. Zero is the op admitted; anything else is
    /// the op refused.
    pub fn recipe_residual(&self, op: u32) -> Option<u64> {
        self.recipes.ops.get(&op)?.residual
    }

    /// What [`Self::pin_recipe`] routes `op`'s calls of about `bytes` bytes
    /// by: `bytes` and any other length in the same power of two. `None`
    /// before such a call.
    pub fn recipe_rates(&self, op: u32, bytes: usize) -> Option<RecipeRates> {
        let class = size_class(bytes);
        let routing = self.recipes.routes.get(&(op, class))?;
        let bus = *self.recipes.bus.get(&class)?;
        Some(RecipeRates {
            device_gb_per_s: routing.device.best(),
            host_gb_per_s: (routing.host.taken > 0).then(|| routing.host.best()),
            bus_gb_per_s: bus,
            on_device: routing.on_device(bus),
        })
    }

    /// A ship's rate for `class`, measured the first time a call of that
    /// class comes, into the span at `first` that the call has claimed and
    /// not yet filled.
    fn bus_rate(&mut self, class: u32, first: u32, bytes: usize) -> Result<f64, GpuPeerError> {
        if let Some(known) = self.recipes.bus.get(&class) {
            return Ok(*known);
        }
        let data = vec![0xA5u8; bytes.min(BUS_PROBE_MAX_BYTES)];
        let mut best = 0.0f64;
        for _ in 0..BUS_PROBE_SHIPS {
            let t0 = Instant::now();
            self.ship(first, &data)?;
            best = best.max(rate(data.len(), t0.elapsed()));
        }
        self.recipes.bus.insert(class, best);
        Ok(best)
    }

    /// The op's first call: its device run timed and reaped, and the host's
    /// part returned.
    fn prove_recipe(&mut self, call: &RecipeCall<'_>) -> Result<RecipeStep, GpuPeerError> {
        let handle = call.handle;
        let t0 = Instant::now();
        let ticket = match self.submit_on_lane(handle.lane, call.op, call.payload) {
            Ok(ticket) => ticket,
            Err(e) => {
                self.unpin(handle)?;
                return Err(e);
            }
        };
        let status = self.wait_status(ticket, RECIPE_WAIT)?;
        let device = rate(handle.len(), t0.elapsed());
        self.reap(ticket)?;
        if status != STATUS_DONE {
            self.unpin(handle)?;
            return Err(GpuPeerError::Unavailable("this recipe's op failed on the device"));
        }
        match self.host_work(call, HostStage::Proof { device }) {
            Ok(work) => Ok(RecipeStep::NeedsHost(work)),
            Err(e) => {
                self.unpin(handle)?;
                Err(e)
            }
        }
    }

    /// Compare the host's bytes for an op's first call with the device's,
    /// and record the residual and both rates. The ship writes what the
    /// comparison found already there.
    fn compare_recipe(
        &mut self,
        work: &RecipeHostWork,
        output: &[u8],
        computing: Duration,
        device: f64,
    ) -> Result<(), GpuPeerError> {
        let handle = work.handle;
        let mut held = vec![0u8; handle.len()];
        self.fetch_bulk(&handle, &mut held)?;
        let differing = held.iter().zip(output).filter(|(a, b)| a != b).count() as u64;
        if let Some(recipe) = self.recipes.ops.get_mut(&work.op) {
            recipe.residual = Some(differing);
        }
        if differing > 0 {
            notice!(
                "flynnel gpu_peer: recipe op {} differed from its host implementation in {differing} of {} bytes, so it is refused",
                work.op,
                handle.len()
            );
            return Err(NOT_EXACT);
        }
        let t0 = Instant::now();
        self.ship(handle.block, output)?;
        let host = rate(handle.len(), work.fetching + computing + t0.elapsed());
        let routing = self.recipes.routes.entry((work.op, work.class)).or_default();
        routing.device.record(device);
        routing.host.record(host);
        routing.calls += 1;
        Ok(())
    }

    /// A call of a proven op, on the route its measurements set.
    fn route_recipe(&mut self, call: &RecipeCall<'_>, bus: f64) -> Result<RecipeStep, GpuPeerError> {
        let handle = call.handle;
        let key = (call.op, call.class);
        let routing = self.recipes.routes.entry(key).or_default();
        let timed = routing.times_the_device();
        let on_device = routing.on_device(bus);
        routing.calls += 1;
        if !timed && !on_device {
            return match self.host_work(call, HostStage::Route) {
                Ok(work) => Ok(RecipeStep::NeedsHost(work)),
                Err(e) => {
                    self.unpin(handle)?;
                    Err(e)
                }
            };
        }
        let t0 = Instant::now();
        let ticket = match self.submit_on_lane(handle.lane, call.op, call.payload) {
            Ok(ticket) => ticket,
            Err(e) => {
                self.unpin(handle)?;
                return Err(e);
            }
        };
        let pin = RecipePin { handle, ticket: Some(ticket) };
        if !timed {
            return Ok(RecipeStep::Pinned(pin));
        }
        // From here the op is published and the caller holds its ticket, so
        // a measurement that fails costs the measurement and not the pin.
        let status = match self.wait_status(ticket, RECIPE_WAIT) {
            Ok(status) => status,
            Err(e) => {
                notice!("flynnel gpu_peer: a timed run of recipe op {} did not finish: {e}", call.op);
                return Ok(RecipeStep::Pinned(pin));
            }
        };
        let device = rate(handle.len(), t0.elapsed());
        if status == STATUS_DONE {
            let routing = self.recipes.routes.entry(key).or_default();
            routing.device.record(device);
            if routing.wants_host_rate(bus) {
                match self.host_work(call, HostStage::Timing { ticket }) {
                    Ok(work) => return Ok(RecipeStep::NeedsHost(work)),
                    Err(e) => {
                        notice!("flynnel gpu_peer: timing recipe op {}'s host route failed: {e}", call.op);
                    }
                }
            }
        }
        Ok(RecipeStep::Pinned(pin))
    }

    /// Fetch a call's inputs for its host implementation.
    fn host_work(&mut self, call: &RecipeCall<'_>, stage: HostStage) -> Result<RecipeHostWork, GpuPeerError> {
        let t0 = Instant::now();
        let mut inputs = Vec::with_capacity(call.inputs.len());
        for input in call.inputs {
            let mut copy = vec![0u8; input.len()];
            if !copy.is_empty() {
                self.fetch_bulk(input, &mut copy)?;
            }
            inputs.push(copy);
        }
        let fetching = t0.elapsed();
        Ok(RecipeHostWork {
            inputs,
            op: call.op,
            class: call.class,
            handle: call.handle,
            stage,
            fetching,
            ready: Instant::now(),
        })
    }

    /// Ship the host's bytes into the call's output, and record the route's
    /// rate.
    fn ship_host_route(
        &mut self,
        work: &RecipeHostWork,
        output: &[u8],
        computing: Duration,
    ) -> Result<(), GpuPeerError> {
        let t0 = Instant::now();
        self.ship(work.handle.block, output)?;
        let measured = rate(work.handle.len(), work.fetching + computing + t0.elapsed());
        self.recipes.routes.entry((work.op, work.class)).or_default().host.record(measured);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{GpuPeerConfig, nvrtc_loadable};
    use super::*;

    const OP_SQUARE_ADD: u32 = 100;
    const OP_FUSED: u32 = 101;
    const OP_SUM_SCALED: u32 = 102;
    const OP_SLOW_INCREMENT: u32 = 103;
    const OP_NOTHING: u32 = 104;

    /// Ops over f64 or u32 elements. Thread 0 reads the arguments once.
    const OPS: &str = r#"
__shared__ long long recipe_offsets[2];
__shared__ unsigned long long recipe_param;

extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload, unsigned team_rank, unsigned team_size)
{
    (void)team_rank; (void)team_size;
    if (op == 104u) return 0u;
    if (threadIdx.x == 0u) {
        const unsigned inputs = *(volatile unsigned*)payload;
        for (unsigned i = 0u; i < inputs; ++i)
            recipe_offsets[i] = *(volatile long long*)(payload + 8u + 16u * i);
        recipe_param = *(volatile unsigned long long*)(payload + 8u + 16u * inputs);
    }
    __syncthreads();
    const double k = *(const double*)&recipe_param;
    if (op == 100u || op == 101u) {
        const double* x = (const double*)(block + recipe_offsets[0]);
        double* y = (double*)block;
        const unsigned n = count / 8u;
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
            y[i] = op == 100u ? x[i] * x[i] + k : fma(x[i], x[i], k);
        return 0u;
    }
    if (op == 102u) {
        const double* a = (const double*)(block + recipe_offsets[0]);
        const double* b = (const double*)(block + recipe_offsets[1]);
        double* y = (double*)block;
        const unsigned n = count / 8u;
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
            y[i] = a[i] + b[i] * k;
        return 0u;
    }
    if (op == 103u) {
        const unsigned* x = (const unsigned*)(block + recipe_offsets[0]);
        unsigned* y = (unsigned*)block;
        const unsigned n = count / 4u;
        const unsigned spins = (unsigned)recipe_param;
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
            volatile unsigned burn = 0u;
            while (burn < spins) burn = burn + 1u;
            y[i] = x[i] + 1u;
        }
        return 0u;
    }
    return 1u;
}
"#;

    /// A peer composing [`OPS`] without contraction, or `None` on a host
    /// that has no device or no NVRTC, named on stdout.
    fn peer_with_ops(test_name: &str) -> Option<GpuPeer> {
        if !crate::backend::detect::cuda_available() || !nvrtc_loadable() {
            println!("{test_name}: no CUDA driver and NVRTC on this host, so the test body did not run");
            return None;
        }
        match GpuPeer::init(GpuPeerConfig {
            user_ops_cuda: Some(OPS.to_string()),
            user_ops_nvrtc_options: vec!["--fmad=false".to_string()],
            vram_block_bytes: 1 << 16,
            vram_blocks: 256,
            ..GpuPeerConfig::default()
        }) {
            Ok(peer) => Some(peer),
            Err(e) => panic!("{test_name}: peer init: {e:?}"),
        }
    }

    fn f64_bytes(values: impl Iterator<Item = f64>) -> Vec<u8> {
        values.flat_map(f64::to_le_bytes).collect()
    }

    fn f64s(bytes: &[u8]) -> impl Iterator<Item = f64> + '_ {
        bytes.as_chunks::<8>().0.iter().map(|chunk| f64::from_le_bytes(*chunk))
    }

    fn square_add(inputs: &[&[u8]], params: &[u8], output: &mut [u8]) {
        let k = f64s(params).next().expect("the op takes its constant as a param");
        let values = f64s(inputs[0]).map(|x| x * x + k);
        for (slot, value) in output.as_chunks_mut::<8>().0.iter_mut().zip(values) {
            *slot = value.to_le_bytes();
        }
    }

    fn sum_scaled(inputs: &[&[u8]], params: &[u8], output: &mut [u8]) {
        let k = f64s(params).next().expect("the op takes its scale as a param");
        let values = f64s(inputs[0]).zip(f64s(inputs[1])).map(|(a, b)| a + b * k);
        for (slot, value) in output.as_chunks_mut::<8>().0.iter_mut().zip(values) {
            *slot = value.to_le_bytes();
        }
    }

    fn increment(inputs: &[&[u8]], _params: &[u8], output: &mut [u8]) {
        let values = inputs[0].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c).wrapping_add(1));
        for (slot, value) in output.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *slot = value.to_le_bytes();
        }
    }

    /// Values whose square has low bits a fused add keeps and a rounded
    /// multiply loses.
    fn inexact_squares(n: usize) -> Vec<u8> {
        f64_bytes((0..n).map(|i| 1.0 + (i as f64 + 1.0) * 1.2345678901234e-7))
    }

    /// Wait for and reap a pin's ticket, when it has one.
    fn finish(peer: &mut GpuPeer, pin: &RecipePin) {
        if let Some(ticket) = pin.ticket {
            peer.wait(ticket, Duration::from_secs(30)).expect("the op completes");
            peer.reap(ticket).expect("the lane's tickets are reaped in order");
        }
    }

    fn held(peer: &mut GpuPeer, handle: &ResidentHandle) -> Vec<u8> {
        let mut bytes = vec![0u8; handle.len()];
        peer.fetch_bulk(handle, &mut bytes).expect("the output reads back");
        bytes
    }

    /// The host work of a call that needs it.
    fn needs_host(step: Result<RecipeStep, GpuPeerError>) -> RecipeHostWork {
        match step {
            Ok(RecipeStep::NeedsHost(work)) => work,
            Ok(RecipeStep::Pinned(pin)) => panic!("the call needs no host work: {pin:?}"),
            Err(e) => panic!("the call was refused: {e:?}"),
        }
    }

    #[test]
    fn a_size_times_the_device_for_its_first_samples_and_then_now_and_then() {
        let mut routing = Routing::default();
        for _ in 0..ROUTE_SAMPLES {
            assert!(routing.times_the_device());
            routing.device.record(1.0);
            routing.calls += 1;
        }
        assert!(!routing.times_the_device());
        routing.calls = RESAMPLE_EVERY;
        assert!(routing.times_the_device());
        routing.calls += 1;
        assert!(!routing.times_the_device());
    }

    #[test]
    fn a_device_at_the_bus_rate_keeps_its_calls_with_no_host_route_timed() {
        let mut routing = Routing::default();
        for _ in 0..ROUTE_SAMPLES {
            routing.device.record(30.0);
        }
        assert!(!routing.wants_host_rate(28.0));
        assert!(routing.on_device(28.0));
        // A host route once timed faster than the device does not outweigh
        // the bus: it ships the same bytes the device has already made.
        routing.host.record(40.0);
        assert!(routing.on_device(28.0));
    }

    #[test]
    fn below_the_bus_rate_the_faster_of_the_timed_routes_takes_the_calls() {
        let mut routing = Routing::default();
        routing.device.record(1.0);
        assert!(!routing.wants_host_rate(28.0), "the device has not had all its samples");
        routing.device.record(2.0);
        routing.device.record(3.0);
        assert!(routing.wants_host_rate(28.0));
        routing.host.record(0.5);
        assert!(!routing.wants_host_rate(28.0));
        assert!(routing.on_device(28.0), "a host computing slower than the device loses to it");
        routing.host.record(4.0);
        assert!(!routing.on_device(28.0));
    }

    #[test]
    fn a_route_keeps_its_rate_until_its_better_runs_age_out() {
        let mut routing = Routing::default();
        for _ in 0..ROUTE_SAMPLES {
            routing.device.record(10.0);
        }
        routing.host.record(5.0);
        assert!(routing.on_device(28.0));
        for _ in 1..ROUTE_SAMPLES {
            routing.device.record(1.0);
            assert_eq!(routing.device.best(), 10.0, "one fast run is still the best");
            assert!(routing.on_device(28.0));
        }
        routing.device.record(1.0);
        assert_eq!(routing.device.best(), 1.0);
        assert!(!routing.on_device(28.0));
        // One stalled host run leaves the host route's rate where it was.
        routing.host.record(0.01);
        assert_eq!(routing.host.best(), 5.0);
        assert!(!routing.on_device(28.0));
    }

    #[test]
    fn a_size_class_is_its_power_of_two() {
        assert_eq!(size_class(1), 0);
        assert_eq!(size_class(4095), 11);
        assert_eq!(size_class(4096), 12);
        assert_eq!(size_class(8191), 12);
    }

    #[test]
    fn the_arguments_name_each_input_from_the_output_block() {
        let before = ResidentHandle::pooled(2, 0, 100);
        let after = ResidentHandle::pooled(9, 0, 200);
        let args = recipe_args(5, 1 << 16, &[&before, &after], &[1, 2, 3]);
        assert_eq!(args.len(), recipe_args_len(2, 3));
        assert_eq!(args[..4], 2u32.to_le_bytes());
        assert_eq!(args[4..8], 3u32.to_le_bytes());
        assert_eq!(args[8..16], (-3i64 << 16).to_le_bytes());
        assert_eq!(args[16..24], 100u64.to_le_bytes());
        assert_eq!(args[24..32], (4i64 << 16).to_le_bytes());
        assert_eq!(args[32..40], 200u64.to_le_bytes());
        assert_eq!(args[40..], [1, 2, 3]);
    }

    /// Requires a CUDA device and NVRTC.
    #[test]
    fn a_recipe_holds_the_hosts_bytes_across_blocks_on_every_call() {
        let Some(mut peer) = peer_with_ops("a_recipe_holds_the_hosts_bytes_across_blocks_on_every_call") else {
            return;
        };
        peer.register_recipe(OP_SQUARE_ADD, square_add).expect("the op registers");
        assert_eq!(peer.recipe_residual(OP_SQUARE_ADD), None);
        // Three blocks, so the op's count runs past its first.
        let n = (3 << 16) / 8 - 5;
        let source = inexact_squares(n);
        let params = 0.1f64.to_le_bytes();
        let mut want = vec![0u8; source.len()];
        square_add(&[&source], &params, &mut want);
        let x = peer.pin_bulk(&source).expect("the input pins");
        let (free_before, _) = peer.pool_stats();
        for call in 0..ROUTE_SAMPLES + 2 {
            let pin = peer.pin_recipe(OP_SQUARE_ADD, &[&x], &params, source.len()).expect("the recipe pins");
            assert_eq!(pin.handle.len(), source.len());
            assert_eq!(pin.handle.lane(), x.lane(), "the output rides its first input's lane");
            if call == 0 {
                assert_eq!(pin.ticket, None, "an op's first call reaps its own ticket");
            }
            finish(&mut peer, &pin);
            assert!(held(&mut peer, &pin.handle) == want, "call {call} holds other bytes than the host's");
            peer.unpin(pin.handle).expect("the output unpins");
            assert_eq!(peer.pool_stats().0, free_before);
        }
        assert_eq!(peer.recipe_residual(OP_SQUARE_ADD), Some(0));
        let rates = peer.recipe_rates(OP_SQUARE_ADD, source.len()).expect("the size has been called");
        assert!(rates.device_gb_per_s > 0.0 && rates.bus_gb_per_s > 0.0);
        assert!(rates.host_gb_per_s.is_some_and(|host| host > 0.0), "the first call times the host route");
        peer.unpin(x).expect("the input unpins");
    }

    /// Requires a CUDA device and NVRTC.
    #[test]
    fn a_recipe_reads_inputs_on_either_side_of_its_output() {
        let Some(mut peer) = peer_with_ops("a_recipe_reads_inputs_on_either_side_of_its_output") else {
            return;
        };
        peer.register_recipe(OP_SUM_SCALED, sum_scaled).expect("the op registers");
        let n = (1 << 16) / 8;
        let source_a = f64_bytes((0..n).map(|i| i as f64 * 0.5));
        let source_b = f64_bytes((0..n).map(|i| 1.0 / (i as f64 + 1.0)));
        let params = 3.0f64.to_le_bytes();
        let mut want = vec![0u8; source_a.len()];
        sum_scaled(&[&source_a, &source_b], &params, &mut want);
        // The hole `low` leaves is below both inputs, and the lowest fitting
        // run is the one a span takes, so the first output lands below them.
        let low = peer.pin_bulk(&source_a).expect("the filler pins");
        let a = peer.pin_bulk(&source_a).expect("an input pins");
        let b = peer.pin_bulk(&source_b).expect("an input pins");
        peer.unpin(low).expect("the filler unpins");
        let below = peer.pin_recipe(OP_SUM_SCALED, &[&a, &b], &params, want.len()).expect("the recipe pins");
        finish(&mut peer, &below);
        assert!(below.handle.block < a.block, "this output is below its inputs");
        assert!(held(&mut peer, &below.handle) == want);
        let above = peer.pin_recipe(OP_SUM_SCALED, &[&a, &b], &params, want.len()).expect("the recipe pins");
        finish(&mut peer, &above);
        assert!(above.handle.block > b.block, "this output is above its inputs");
        assert!(held(&mut peer, &above.handle) == want);
    }

    /// Requires a CUDA device and NVRTC.
    #[test]
    fn an_op_the_device_computes_differently_is_refused() {
        let Some(mut peer) = peer_with_ops("an_op_the_device_computes_differently_is_refused") else {
            return;
        };
        // The device fuses this op and the host rounds its multiply first.
        peer.register_recipe(OP_FUSED, square_add).expect("the op registers");
        let source = inexact_squares(4096);
        let params = (-1.0f64).to_le_bytes();
        let x = peer.pin_bulk(&source).expect("the input pins");
        let (free_before, _) = peer.pool_stats();
        let refused = |result: Result<RecipePin, GpuPeerError>| match result {
            Err(GpuPeerError::Unavailable(why)) => why.contains("other bytes"),
            Err(e) => panic!("refused for another reason: {e:?}"),
            Ok(_) => false,
        };
        assert!(refused(peer.pin_recipe(OP_FUSED, &[&x], &params, source.len())));
        let differing = peer.recipe_residual(OP_FUSED).expect("the first call compared");
        assert!(differing > 0, "fused and rounded squares differ in the last bits");
        assert_eq!(peer.pool_stats().0, free_before, "the output's blocks are back");
        assert!(refused(peer.pin_recipe(OP_FUSED, &[&x], &params, source.len())));
        assert_eq!(peer.pool_stats().0, free_before);
        // The refusal reaped its ticket, so the lane still takes work in order.
        let ticket = peer.submit_user(OP_NOTHING, Some(&x), &[]).expect("the lane takes a submission");
        peer.wait(ticket, Duration::from_secs(30)).expect("the lane runs it");
        peer.reap(ticket).expect("no older ticket is left on the lane");
        // Registering again measures the op afresh.
        peer.register_recipe(OP_FUSED, square_add).expect("the op registers again");
        assert_eq!(peer.recipe_residual(OP_FUSED), None);
        // So does forgetting it, after which it is unknown until declared.
        assert!(peer.forget_recipe(OP_FUSED));
        assert!(!peer.forget_recipe(OP_FUSED));
        assert!(matches!(
            peer.begin_recipe(OP_FUSED, &[&x], &params, source.len()),
            Err(GpuPeerError::Unavailable(_))
        ));
    }

    /// Requires a CUDA device and NVRTC.
    #[test]
    fn a_first_recipe_waits_for_its_lane_to_be_reaped() {
        let Some(mut peer) = peer_with_ops("a_first_recipe_waits_for_its_lane_to_be_reaped") else {
            return;
        };
        peer.register_recipe(OP_SQUARE_ADD, square_add).expect("the op registers");
        let source = inexact_squares(64);
        let params = 0.1f64.to_le_bytes();
        let x = peer.pin_bulk(&source).expect("the input pins");
        let (free_before, _) = peer.pool_stats();
        let older = peer.submit_user(OP_NOTHING, Some(&x), &[]).expect("the lane takes a submission");
        match peer.pin_recipe(OP_SQUARE_ADD, &[&x], &params, source.len()) {
            Err(GpuPeerError::Unavailable(why)) => assert!(why.contains("older tickets"), "{why}"),
            Err(e) => panic!("refused for another reason: {e:?}"),
            Ok(_) => panic!("an op's first recipe ran on a lane with an unreaped ticket"),
        }
        assert_eq!(peer.pool_stats().0, free_before, "the output's blocks are back");
        assert_eq!(peer.recipe_residual(OP_SQUARE_ADD), None, "nothing was compared");
        peer.wait(older, Duration::from_secs(30)).expect("the older op completes");
        peer.reap(older).expect("it is the lane's oldest");
        let pin = peer.pin_recipe(OP_SQUARE_ADD, &[&x], &params, source.len()).expect("the recipe pins");
        assert_eq!(peer.recipe_residual(OP_SQUARE_ADD), Some(0));
        peer.unpin(pin.handle).expect("the output unpins");
    }

    /// Requires a CUDA device and NVRTC.
    #[test]
    fn calls_an_op_runs_slowly_on_the_device_move_to_the_host() {
        let Some(mut peer) = peer_with_ops("calls_an_op_runs_slowly_on_the_device_move_to_the_host") else {
            return;
        };
        peer.register_recipe(OP_SLOW_INCREMENT, increment).expect("the op registers");
        let source: Vec<u8> = (0..(1u32 << 18)).flat_map(|v| v.wrapping_mul(2654435761).to_le_bytes()).collect();
        let params = 4096u64.to_le_bytes();
        let mut want = vec![0u8; source.len()];
        increment(&[&source], &params, &mut want);
        let x = peer.pin_bulk(&source).expect("the input pins");
        // The first call proves the op and the rest of its samples follow.
        for call in 0..ROUTE_SAMPLES {
            let pin = peer.pin_recipe(OP_SLOW_INCREMENT, &[&x], &params, source.len()).expect("the recipe pins");
            finish(&mut peer, &pin);
            assert!(held(&mut peer, &pin.handle) == want, "sample {call} holds other bytes");
            peer.unpin(pin.handle).expect("the output unpins");
        }
        let rates = peer.recipe_rates(OP_SLOW_INCREMENT, source.len()).expect("the size has been called");
        assert!(!rates.on_device, "the op stays on the device: {rates:?}");
        let pin = peer.pin_recipe(OP_SLOW_INCREMENT, &[&x], &params, source.len()).expect("the recipe pins");
        assert_eq!(pin.ticket, None, "the host route leaves no ticket: {rates:?}");
        assert!(held(&mut peer, &pin.handle) == want, "the host route holds other bytes");
        peer.unpin(pin.handle).expect("the output unpins");
        peer.unpin(x).expect("the input unpins");
    }

    /// Requires a CUDA device and NVRTC.
    #[test]
    fn a_caller_can_compute_the_host_bytes_itself() {
        let Some(mut peer) = peer_with_ops("a_caller_can_compute_the_host_bytes_itself") else {
            return;
        };
        peer.declare_recipe(OP_SQUARE_ADD).expect("the op declares");
        let source = inexact_squares(256);
        let params = 0.1f64.to_le_bytes();
        let mut want = vec![0u8; source.len()];
        square_add(&[&source], &params, &mut want);
        let x = peer.pin_bulk(&source).expect("the input pins");
        let (free_before, _) = peer.pool_stats();
        match peer.pin_recipe(OP_SQUARE_ADD, &[&x], &params, source.len()) {
            Err(GpuPeerError::Unavailable(why)) => assert!(why.contains("begin_recipe"), "{why}"),
            Err(e) => panic!("refused for another reason: {e:?}"),
            Ok(_) => panic!("pin_recipe ran an op with no host implementation"),
        }

        // A first call given up leaves the op unproven.
        let work = needs_host(peer.begin_recipe(OP_SQUARE_ADD, &[&x], &params, source.len()));
        assert_eq!(work.inputs, vec![source.clone()]);
        assert_eq!(work.bytes(), source.len());
        assert_eq!(peer.abandon_recipe(work).expect("the call gives up"), None);
        assert_eq!(peer.pool_stats().0, free_before, "the output's blocks are back");
        assert_eq!(peer.recipe_residual(OP_SQUARE_ADD), None);

        // Bytes of the wrong length are refused and compare nothing.
        let work = needs_host(peer.begin_recipe(OP_SQUARE_ADD, &[&x], &params, source.len()));
        match peer.finish_recipe(work, &want[1..]) {
            Err(GpuPeerError::Unavailable(why)) => assert!(why.contains("length"), "{why}"),
            Err(e) => panic!("refused for another reason: {e:?}"),
            Ok(_) => panic!("output of the wrong length was taken"),
        }
        assert_eq!(peer.pool_stats().0, free_before, "the output's blocks are back");
        assert_eq!(peer.recipe_residual(OP_SQUARE_ADD), None);

        // The right bytes prove the op, and declaring it again keeps that.
        let work = needs_host(peer.begin_recipe(OP_SQUARE_ADD, &[&x], &params, source.len()));
        let pin = peer.finish_recipe(work, &want).expect("the host's bytes match");
        assert_eq!(pin.ticket, None, "an op's first call reaps its own ticket");
        assert_eq!(peer.recipe_residual(OP_SQUARE_ADD), Some(0));
        assert!(held(&mut peer, &pin.handle) == want);
        peer.unpin(pin.handle).expect("the output unpins");
        peer.declare_recipe(OP_SQUARE_ADD).expect("the op declares again");
        assert_eq!(peer.recipe_residual(OP_SQUARE_ADD), Some(0));

        // The op's next call runs on the device with nothing from the host.
        let pin = match peer.begin_recipe(OP_SQUARE_ADD, &[&x], &params, source.len()) {
            Ok(RecipeStep::Pinned(pin)) => pin,
            Ok(RecipeStep::NeedsHost(_)) => panic!("the op's second call has no host route to time"),
            Err(e) => panic!("the call was refused: {e:?}"),
        };
        finish(&mut peer, &pin);
        assert!(held(&mut peer, &pin.handle) == want);
        peer.unpin(pin.handle).expect("the output unpins");
    }

    /// Requires a CUDA device and NVRTC.
    #[test]
    fn a_recipe_refuses_what_it_cannot_run() {
        let Some(mut peer) = peer_with_ops("a_recipe_refuses_what_it_cannot_run") else {
            return;
        };
        let refused = |result: Result<(), GpuPeerError>| matches!(result, Err(GpuPeerError::Unavailable(_)));
        assert!(refused(peer.register_recipe(layout::OP_USER_BASE - 1, square_add)));
        assert!(refused(peer.register_recipe(layout::OP_WAVE_CALIBRATE, square_add)));
        assert!(refused(peer.register_recipe(u32::MAX, square_add)));
        assert!(refused(peer.declare_recipe(layout::OP_USER_BASE - 1)));
        let (free_before, _) = peer.pool_stats();
        assert!(refused(peer.pin_recipe(OP_SQUARE_ADD, &[], &[], 64).map(|_| ())), "not registered");
        peer.register_recipe(OP_SQUARE_ADD, square_add).expect("the op registers");
        assert!(refused(peer.pin_recipe(OP_SQUARE_ADD, &[], &[], 0).map(|_| ())), "no bytes");
        let long = vec![0u8; peer.region().geometry().payload_max()];
        assert!(matches!(
            peer.pin_recipe(OP_SQUARE_ADD, &[], &long, 64),
            Err(GpuPeerError::PayloadTooLarge { .. })
        ));
        assert_eq!(peer.pool_stats().0, free_before, "no refusal keeps a block");
        peer.pause_poller().expect("the poller pauses");
        assert!(refused(peer.pin_recipe(OP_SQUARE_ADD, &[], &[], 64).map(|_| ())), "the poller is paused");
        peer.resume_poller();
        assert_eq!(peer.pool_stats().0, free_before);
        drop(peer);
        let mut without = match GpuPeer::init(GpuPeerConfig::default()) {
            Ok(peer) => peer,
            Err(e) => panic!("peer init: {e:?}"),
        };
        assert!(refused(without.register_recipe(OP_SQUARE_ADD, square_add)), "this peer composed no ops");
        assert!(refused(without.declare_recipe(OP_SQUARE_ADD)), "this peer composed no ops");
    }
}
