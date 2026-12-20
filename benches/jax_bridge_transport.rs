//! A/B microbench: three ways a caller gets its turn on one pipe.
//!
//! The jax bridge speaks one request and one response over one pipe
//! with nothing in the protocol to match a reply to its request, so
//! the exchanges have to happen one at a time. Three transports give
//! that:
//!
//! - **fast_path**, the bridge's shape: a state word says who holds the
//!   pipe. A caller that finds it free takes it with one
//!   compare-exchange and makes its own round trip; one that finds it
//!   held queues with a reply slot of its own for a thread that owns the
//!   bridge, which serves the queue.
//! - **owner_thread**: that owning thread alone, every caller queueing
//!   for it at the crate's `NotifyHub` with a std channel as its reply
//!   slot.
//! - **held_lock**: a `Mutex` held across the whole round trip, so a
//!   caller excludes every other caller for the length of it.
//!
//! All three are built here and timed in one process against a child
//! each, which is what makes the comparison a comparison. The owner
//! thread and lock arms live only in this file, so measuring them does
//! not mean putting either back into the code.
//!
//! ## Bench-audit
//!
//! - **Same payload across A/B**: the same child, the same line in,
//!   the same line back, the same caller count, the same round-trip
//!   count. The arms differ in how a caller gets its turn and in
//!   nothing else.
//! - **The child is an echo, not jax.** What changed is the
//!   transport, and a real bridge call spends milliseconds inside
//!   python where the transport spends microseconds, so timing the
//!   real one would report python's variance and call it a result.
//!   The echo keeps the pipe, the line discipline and the
//!   one-at-a-time constraint, and removes only the part that is the
//!   same in both arms.
//! - **The round trip is the two operations the bridge performs**, a
//!   `writeln!` with a flush and a `read_line`. The fast path arm is
//!   the bridge's protocol function for function (round trip, release,
//!   hand over, serve) over the crate's own `Injector`; it is a model
//!   and can drift from the code it models, which the bridge's own
//!   echo-child tests check from the other side.
//! - **One caller and many.** With one caller there is no contention
//!   and the lock is a few cycles, so that row is where never-slower
//!   has to hold. With many, the lock is what one caller does to the
//!   others, which is the thing being removed.
//! - **Idle and loaded.** A caller shut out of the lock loses its
//!   core only when something else wants it.
//! - **The callers are started inside the span**, which adds the same
//!   thread starts to both arms. At the widest row that is a few
//!   hundred microseconds against a span of several milliseconds, and
//!   being equal in both arms it can dilute the difference between
//!   them but cannot reverse it. A crew outliving the iterations
//!   would carry less, at the cost of a second copy of one.
//!
//! Needs an interpreter on PATH for the echo child, tried as `python3`
//! then `python`, and the one it takes is the first that echoes a probe
//! line back rather than the first that starts. Without one it reports
//! that it measured nothing rather than reporting an empty pass.
//!
//! `JAX_TRANSPORT_TRACE=1` adds a `TRACE` line per cell: the gaps the
//! pipe sat idle between one round trip's end and the next one's start,
//! split by whether the owning thread or a caller made the next one,
//! with the first round trip of each round of callers left out. A traced
//! run reads the clock twice per round trip in every arm, so its timings
//! are not the A/B's.

use std::cell::UnsafeCell;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

use criterion::{Criterion, criterion_group, criterion_main};

use flynnel::sched::injector::{Injector, InjectorSteal};
use flynnel::sched::notify_ring::{NotifyHub, NotifySendResult, NotifySender};

/// Reads lines and writes each one straight back. The flush matters:
/// without it python buffers and the reader waits forever.
const ECHO: &str =
    "import sys\nfor line in sys.stdin:\n    sys.stdout.write(line)\n    sys.stdout.flush()\n";

/// Round trips whose answer did not come back, counted rather than
/// asserted so a failure is reported beside the timing it was taken
/// with instead of aborting the run that found it.
static FAILED: AtomicU64 = AtomicU64::new(0);

/// The first failure of each kind, said once.
///
/// A child that has gone makes every later call fail the same way, and
/// a line each would bury the run's own output under thousands of
/// copies of one fact, in a log a chain then greps. The count in
/// `FAILED` is what says how many there were.
///
/// One gate per transport, not one for the file: the two arms fail for
/// their own reasons, and a single gate would let whichever failed
/// first silence the other, which is the one thing a comparison
/// between them must not do.
static SAID_OWNED: std::sync::Once = std::sync::Once::new();
static SAID_LOCKED: std::sync::Once = std::sync::Once::new();
static SAID_FAST: std::sync::Once = std::sync::Once::new();

fn say_once(gate: &'static std::sync::Once, what: impl FnOnce() -> String) {
    gate.call_once(|| eprintln!("{}", what()));
}

/// Whether this run traces the pipe's idle gaps, set once by `bench_all`
/// from `JAX_TRANSPORT_TRACE=1`.
static TRACE: AtomicBool = AtomicBool::new(false);

fn traced() -> bool {
    TRACE.load(Ordering::Relaxed)
}

/// Nanoseconds since the first traced reading in this process.
fn now_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// When the last round trip on the traced cell's pipe ended, from
/// [`now_ns`]; zero before the first round trip of a round of callers,
/// which has no gap before it.
static LAST_END: AtomicU64 = AtomicU64::new(0);
/// Round trips made in the traced cell.
static TRIPS: AtomicU64 = AtomicU64::new(0);
/// Idle gaps before a round trip the owning thread made, and their sum
/// in nanoseconds.
static OWNER_GAPS: AtomicU64 = AtomicU64::new(0);
static OWNER_GAP_NS: AtomicU64 = AtomicU64::new(0);
/// Idle gaps before a round trip a caller made itself, and their sum.
static CALLER_GAPS: AtomicU64 = AtomicU64::new(0);
static CALLER_GAP_NS: AtomicU64 = AtomicU64::new(0);

/// Who makes a round trip, for the trace's split of the idle gaps.
#[derive(Clone, Copy)]
enum Taker {
    /// The thread that owns the bridge, serving a queued request.
    Owner,
    /// The calling thread, on its own.
    Caller,
}

/// Counts a round trip and the gap since the last one ended. The arms'
/// own exclusion orders one round trip's end before the next one's
/// start, so the relaxed accesses here read in that order.
fn note_gap(taker: Taker) {
    TRIPS.fetch_add(1, Ordering::Relaxed);
    let last = LAST_END.load(Ordering::Relaxed);
    if last == 0 {
        return;
    }
    let gap = now_ns().saturating_sub(last);
    let (count, sum) = match taker {
        Taker::Owner => (&OWNER_GAPS, &OWNER_GAP_NS),
        Taker::Caller => (&CALLER_GAPS, &CALLER_GAP_NS),
    };
    count.fetch_add(1, Ordering::Relaxed);
    sum.fetch_add(gap, Ordering::Relaxed);
}

fn reset_trace() {
    for counter in [
        &LAST_END,
        &TRIPS,
        &OWNER_GAPS,
        &OWNER_GAP_NS,
        &CALLER_GAPS,
        &CALLER_GAP_NS,
    ] {
        counter.store(0, Ordering::Relaxed);
    }
}

/// One cell's gaps: their count and mean in microseconds by taker, and
/// the idle time per round trip over both. A mean with no gaps under it
/// prints as none.
fn report_trace(cell: &str) {
    let trips = TRIPS.load(Ordering::Relaxed);
    let owner = (
        OWNER_GAPS.load(Ordering::Relaxed),
        OWNER_GAP_NS.load(Ordering::Relaxed),
    );
    let caller = (
        CALLER_GAPS.load(Ordering::Relaxed),
        CALLER_GAP_NS.load(Ordering::Relaxed),
    );
    let mean_us = |(n, ns): (u64, u64)| {
        if n == 0 {
            "none".to_string()
        } else {
            format!("{:.2}", ns as f64 / n as f64 / 1000.0)
        }
    };
    let idle_per_trip = if trips == 0 {
        "none".to_string()
    } else {
        format!("{:.2}", (owner.1 + caller.1) as f64 / trips as f64 / 1000.0)
    };
    eprintln!(
        "TRACE {cell}: trips {trips}, owner gaps {} mean_us {}, caller gaps {} mean_us {}, idle_us_per_trip {idle_per_trip}",
        owner.0,
        mean_us(owner),
        caller.0,
        mean_us(caller),
    );
}

/// The ends of the pipe, together, because the two arms both need
/// exactly one thing to own or to lock.
struct Pipe {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Pipe {
    /// One line out and one line back. This is the whole of what the
    /// shipped `exchange` does.
    ///
    /// A read that returns nothing is the child having gone, which
    /// reaches a caller as a successful read of an empty line and
    /// would let a whole run time an empty loop. It is an error here.
    fn round_trip(&mut self, body: &str, taker: Taker) -> std::io::Result<String> {
        let traced = traced();
        if traced {
            note_gap(taker);
        }
        writeln!(self.stdin, "{body}")?;
        self.stdin.flush()?;
        let mut line = String::new();
        if self.stdout.read_line(&mut line)? == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "the echo child closed its output",
            ));
        }
        if traced {
            LAST_END.store(now_ns(), Ordering::Relaxed);
        }
        Ok(line)
    }
}

/// The echo child and its pipe, killed and reaped when dropped.
struct Echo {
    child: Child,
}

impl Echo {
    /// Start the echo on the first interpreter that echoes.
    ///
    /// Starting one is not the test. Windows ships an execution alias
    /// named `python3` that starts, says where Python can be
    /// installed and exits, so a spawn that succeeds proves nothing
    /// and the pipe behind it returns end of file on every read. A
    /// bench that took it would time an empty read loop and report
    /// the two transports as identically fast, which is the one wrong
    /// answer that looks like a result.
    fn start() -> Option<(Self, Pipe)> {
        for interpreter in ["python3", "python"] {
            let mut child = match Command::new(interpreter)
                .arg("-c")
                .arg(ECHO)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
            {
                Ok(child) => child,
                Err(absent) => {
                    eprintln!("jax_bridge_transport: {interpreter} did not start: {absent}");
                    continue;
                }
            };
            let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
                eprintln!("jax_bridge_transport: {interpreter} started without both pipes");
                drop(Self { child });
                continue;
            };
            let mut pipe = Pipe {
                stdin,
                stdout: BufReader::new(stdout),
            };
            match pipe.round_trip(PROBE, Taker::Caller) {
                Ok(back) if back.trim() == PROBE => return Some((Self { child }, pipe)),
                Ok(other) => {
                    eprintln!(
                        "jax_bridge_transport: {interpreter} answered {:?} rather than echoing",
                        other.trim()
                    );
                }
                Err(broken) => {
                    eprintln!("jax_bridge_transport: {interpreter} did not echo: {broken}");
                }
            }
            drop(pipe);
            drop(Self { child });
        }
        None
    }
}

/// The line `start` sends to decide whether a child is an echo.
const PROBE: &str = "{\"op\":\"probe\"}";

impl Drop for Echo {
    fn drop(&mut self) {
        // Both arms drop their end of the pipe before this runs, and a
        // closed stdin is what ends the echo loop, so the child has
        // usually gone by itself. Asking first means a kill is only
        // issued to a child that is genuinely still there, and a kill
        // that then fails is worth saying rather than expected.
        match self.child.try_wait() {
            Ok(Some(_ended)) => return,
            Ok(None) => match self.child.kill() {
                Ok(()) => {}
                Err(refused) => {
                    eprintln!(
                        "jax_bridge_transport: the echo child would not be killed: {refused}"
                    );
                }
            },
            Err(unpollable) => {
                eprintln!("jax_bridge_transport: the echo child could not be polled: {unpollable}");
            }
        }
        match self.child.wait() {
            Ok(_ended) => {}
            Err(unwaitable) => {
                eprintln!(
                    "jax_bridge_transport: the echo child could not be waited for: {unwaitable}"
                );
            }
        }
    }
}

/// One request and the slot its answer goes into.
struct Request {
    body: String,
    reply: std::sync::mpsc::Sender<std::io::Result<String>>,
}

/// The owning thread alone: callers queue at the hub and wait on a std
/// channel of their own.
struct Owned {
    tx: NotifySender<Request>,
    hub: NotifyHub<Request>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Owned {
    fn new(mut pipe: Pipe) -> Self {
        let hub = NotifyHub::<Request>::new(256, 1);
        let tx = hub.sender();
        let hub_for_owner = hub.clone();
        let worker = std::thread::spawn(move || {
            // Registered on the thread that will receive, and not on
            // the one that spawns it. A NotifyReceiver captures the
            // parker of whichever thread
            // registered it, and a send wakes that thread, so
            // registering on the spawning thread and moving the
            // receiver across wakes the wrong one: the worker parks,
            // nobody wakes it, and the first call never returns. That
            // is what the shipped bridge does too, by registering
            // inside its owner loop.
            let rx = hub_for_owner.register_consumer();
            while let Some(request) = rx.recv() {
                let outcome = pipe.round_trip(&request.body, Taker::Owner);
                if request.reply.send(outcome).is_err() {
                    // The caller stopped waiting. The exchange itself
                    // completed, so the pipe is still in step.
                    FAILED.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        Self {
            tx,
            hub,
            worker: Some(worker),
        }
    }

    fn call(&self, body: &str) {
        let (reply, answer) = std::sync::mpsc::channel();
        match self.tx.send(Request {
            body: body.to_string(),
            reply,
        }) {
            NotifySendResult::Ok => {}
            NotifySendResult::Closed(refused) => {
                drop(refused);
                FAILED.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        match answer.recv() {
            Ok(Ok(_line)) => {}
            Ok(Err(broken)) => {
                say_once(&SAID_OWNED, || {
                    format!("jax_bridge_transport: owned round trip failed: {broken}")
                });
                FAILED.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                FAILED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        self.hub.shutdown();
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            eprintln!("jax_bridge_transport: the owning thread panicked");
            FAILED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A caller holds the lock for the length of the round trip, so it
/// excludes every other caller for that long.
struct Locked {
    pipe: Mutex<Pipe>,
}

impl Locked {
    fn new(pipe: Pipe) -> Self {
        Self {
            pipe: Mutex::new(pipe),
        }
    }

    fn call(&self, body: &str) {
        match self.pipe.lock() {
            Ok(mut held) => match held.round_trip(body, Taker::Caller) {
                Ok(_line) => {}
                Err(broken) => {
                    say_once(&SAID_LOCKED, || {
                        format!("jax_bridge_transport: locked round trip failed: {broken}")
                    });
                    FAILED.fetch_add(1, Ordering::Relaxed);
                }
            },
            Err(_poisoned) => {
                FAILED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// No thread holds the pipe.
const FREE: u8 = 0;
/// A caller holds the pipe for its own round trip.
const CALLER: u8 = 1;
/// The owning thread holds the pipe and is serving the queue.
const OWNER: u8 = 2;

/// Where the owning thread leaves one queued request's answer, and the
/// thread waiting for it.
struct Slot {
    filled: AtomicBool,
    answer: UnsafeCell<Option<std::io::Result<String>>>,
    waiter: Thread,
}

// SAFETY: `answer` is written once, before `filled` is stored true with
// Release, and read only by the waiter after it loads `filled` true with
// Acquire.
unsafe impl Sync for Slot {}

/// One queued request and the slot its answer goes into.
struct Queued {
    body: String,
    reply: Arc<Slot>,
}

/// The pipe behind a state word, and the requests queued for its owning
/// thread.
struct Gated {
    pipe: AtomicU8,
    state: UnsafeCell<Pipe>,
    queue: Injector<Queued>,
    closing: AtomicBool,
}

// SAFETY: `state` is reached only by the thread `pipe` names, which takes
// it with an acquiring compare-exchange and gives it back with a
// releasing store.
unsafe impl Sync for Gated {}

/// The bridge's shape: a caller that finds the pipe free makes its own
/// round trip, one that finds it held queues for the owning thread.
struct FastPath {
    gated: Arc<Gated>,
    owner: Thread,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl FastPath {
    fn new(pipe: Pipe) -> Self {
        let gated = Arc::new(Gated {
            pipe: AtomicU8::new(FREE),
            state: UnsafeCell::new(pipe),
            queue: Injector::with_capacity(256),
            closing: AtomicBool::new(false),
        });
        let for_worker = Arc::clone(&gated);
        let worker = std::thread::spawn(move || {
            loop {
                while for_worker.pipe.load(Ordering::Acquire) != OWNER {
                    if for_worker.closing.load(Ordering::Acquire) {
                        return;
                    }
                    std::thread::park();
                }
                serve(&for_worker);
            }
        });
        let owner = worker.thread().clone();
        Self {
            gated,
            owner,
            worker: Some(worker),
        }
    }

    fn call(&self, body: &str) {
        match self.round_trip(body.to_string()) {
            Ok(_line) => {}
            Err(broken) => {
                say_once(&SAID_FAST, || {
                    format!("jax_bridge_transport: fast path round trip failed: {broken}")
                });
                FAILED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn round_trip(&self, body: String) -> std::io::Result<String> {
        let gated = &self.gated;
        if gated.pipe.load(Ordering::Relaxed) == FREE
            && gated
                .pipe
                .compare_exchange(FREE, CALLER, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            // SAFETY: CALLER gives this thread `state` alone until the
            // release below.
            let outcome = unsafe { &mut *gated.state.get() }.round_trip(&body, Taker::Caller);
            release(gated, &self.owner);
            return outcome;
        }
        let reply = Arc::new(Slot {
            filled: AtomicBool::new(false),
            answer: UnsafeCell::new(None),
            waiter: std::thread::current(),
        });
        gated.queue.push(Queued {
            body,
            reply: Arc::clone(&reply),
        });
        fence(Ordering::SeqCst);
        hand_over(gated, &self.owner);
        while !reply.filled.load(Ordering::Acquire) {
            std::thread::park();
        }
        // SAFETY: `filled` was stored after the one write, and only this
        // thread reads.
        match unsafe { (*reply.answer.get()).take() } {
            Some(answer) => answer,
            None => Err(std::io::Error::other(
                "the answer was marked left and was not there",
            )),
        }
    }
}

/// Let the pipe go, and hand it to the owning thread when a request is
/// queued.
fn release(gated: &Gated, owner: &Thread) {
    gated.pipe.store(FREE, Ordering::Release);
    fence(Ordering::SeqCst);
    if !gated.queue.is_empty() {
        hand_over(gated, owner);
    }
}

/// Give a free pipe to the owning thread and wake it.
fn hand_over(gated: &Gated, owner: &Thread) {
    if gated.pipe.load(Ordering::Relaxed) == FREE
        && gated
            .pipe
            .compare_exchange(FREE, OWNER, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    {
        owner.unpark();
    }
}

/// Serve the queue while the owning thread holds the pipe, and let it go
/// once the queue is empty.
fn serve(gated: &Gated) {
    loop {
        {
            // SAFETY: OWNER gives this thread `state` alone until it
            // stores FREE below.
            let pipe = unsafe { &mut *gated.state.get() };
            while let InjectorSteal::Success(request) = gated.queue.steal() {
                let outcome = pipe.round_trip(&request.body, Taker::Owner);
                // SAFETY: the one write, before the Release store the
                // waiter acquires.
                unsafe { *request.reply.answer.get() = Some(outcome) };
                request.reply.filled.store(true, Ordering::Release);
                request.reply.waiter.unpark();
            }
        }
        gated.pipe.store(FREE, Ordering::Release);
        fence(Ordering::SeqCst);
        if gated.queue.is_empty()
            || gated
                .pipe
                .compare_exchange(FREE, OWNER, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
    }
}

impl Drop for FastPath {
    fn drop(&mut self) {
        self.gated.closing.store(true, Ordering::Release);
        self.owner.unpark();
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            eprintln!("jax_bridge_transport: the fast path's owning thread panicked");
            FAILED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Busy threads occupying half the host, joined when this is dropped.
struct Load {
    stop: Arc<AtomicU32>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Load {
    fn spawn() -> Self {
        let n = std::thread::available_parallelism()
            .map(|p| p.get() / 2)
            .unwrap_or(1)
            .max(1);
        let stop = Arc::new(AtomicU32::new(0));
        let threads = (0..n)
            .map(|_| {
                let stop = Arc::clone(&stop);
                std::thread::spawn(move || {
                    let mut x = 0u64;
                    while stop.load(Ordering::Relaxed) == 0 {
                        x = std::hint::black_box(
                            x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1),
                        );
                    }
                })
            })
            .collect();
        Self { stop, threads }
    }
}

impl Drop for Load {
    fn drop(&mut self) {
        self.stop.store(1, Ordering::Relaxed);
        for t in self.threads.drain(..) {
            if t.join().is_err() {
                eprintln!(
                    "jax_bridge_transport: a load thread panicked, so this run's loaded rows carried less load than they report"
                );
            }
        }
    }
}

/// The three transports, timed in the order [`arm_order`] gives.
#[derive(Clone, Copy)]
enum Arm {
    FastPath,
    OwnerThread,
    HeldLock,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::FastPath => "fast_path",
            Self::OwnerThread => "owner_thread",
            Self::HeldLock => "held_lock",
        }
    }
}

/// The arms in the order this run times them at every width: rotated
/// left by `JAX_TRANSPORT_ROTATE` (0, 1 or 2, default 0), so a runner can
/// put each arm in each position across runs and read position apart
/// from transport. Any other value is refused.
fn arm_order() -> [Arm; 3] {
    let mut arms = [Arm::FastPath, Arm::OwnerThread, Arm::HeldLock];
    let rotate = match std::env::var("JAX_TRANSPORT_ROTATE") {
        Ok(value) => match value.parse::<usize>() {
            Ok(n) if n < 3 => n,
            _ => panic!("JAX_TRANSPORT_ROTATE must be 0, 1 or 2, not {value:?}"),
        },
        Err(std::env::VarError::NotPresent) => 0,
        Err(unreadable) => panic!("JAX_TRANSPORT_ROTATE could not be read: {unreadable}"),
    };
    arms.rotate_left(rotate);
    eprintln!(
        "jax_bridge_transport: arm order {}",
        arms.map(Arm::name).join(", ")
    );
    arms
}

/// `callers` threads each doing `each` round trips through `call`.
fn fan_out<F>(callers: usize, each: u32, call: F)
where
    F: Fn(&str) + Sync,
{
    if traced() {
        LAST_END.store(0, Ordering::Relaxed);
    }
    std::thread::scope(|scope| {
        for c in 0..callers {
            let call = &call;
            scope.spawn(move || {
                for i in 0..each {
                    call(&format!("{{\"op\":\"echo\",\"c\":{c},\"i\":{i}}}"));
                }
            });
        }
    });
}

/// Returns whether any row was timed, so the closing line can tell a
/// clean run from one that measured nothing. Every round trip coming
/// back is true of a run with no round trips in it, and on its own it
/// reads like a pass.
fn bench_shapes(c: &mut Criterion, loaded: bool) -> bool {
    let mut timed = false;
    let cores = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);
    let suffix = if loaded { "loaded" } else { "idle" };
    let _load = if loaded { Some(Load::spawn()) } else { None };

    let mut group = c.benchmark_group(format!("jax_transport/{suffix}"));
    group.measurement_time(Duration::from_secs(10));

    // Deduplicated, because criterion refuses two benchmarks with one
    // id and a host of two cores would otherwise ask for c2 twice.
    let mut widths = vec![1usize, 2, cores.max(2)];
    widths.dedup();
    for callers in widths {
        for arm in arm_order() {
            let Some((child, pipe)) = Echo::start() else {
                eprintln!(
                    "jax_bridge_transport: no interpreter on PATH echoed a line, nothing measured"
                );
                group.finish();
                return timed;
            };
            let id = format!("{}/c{callers}", arm.name());
            let cell = format!("jax_transport/{suffix}/{id}");
            reset_trace();
            match arm {
                Arm::FastPath => {
                    let fast = FastPath::new(pipe);
                    group.bench_function(id, |b| {
                        b.iter(|| fan_out(callers, 8, |body| fast.call(body)));
                    });
                }
                Arm::OwnerThread => {
                    let owned = Owned::new(pipe);
                    group.bench_function(id, |b| {
                        b.iter(|| fan_out(callers, 8, |body| owned.call(body)));
                    });
                }
                Arm::HeldLock => {
                    let locked = Locked::new(pipe);
                    group.bench_function(id, |b| {
                        b.iter(|| fan_out(callers, 8, |body| locked.call(body)));
                    });
                }
            }
            if traced() {
                report_trace(&cell);
            }
            timed = true;
            drop(child);
        }
    }

    group.finish();
    timed
}

fn bench_all(c: &mut Criterion) {
    let trace = match std::env::var("JAX_TRANSPORT_TRACE") {
        Ok(value) => value == "1",
        Err(std::env::VarError::NotPresent) => false,
        Err(unreadable) => panic!("JAX_TRANSPORT_TRACE could not be read: {unreadable}"),
    };
    TRACE.store(trace, Ordering::Relaxed);
    eprintln!("jax_bridge_transport: trace {}", if trace { "on" } else { "off" });
    eprintln!(
        "jax_bridge_transport: cores={}",
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(0)
    );
    let idle = bench_shapes(c, false);
    let loaded = bench_shapes(c, true);
    let failed = FAILED.load(Ordering::Relaxed);
    if !idle && !loaded {
        eprintln!(
            "jax_bridge_transport: nothing measured in either shape, so there is no result here to read"
        );
    } else if failed > 0 {
        eprintln!(
            "jax_bridge_transport: {failed} round trips did not come back, so these timings are of a run that was not doing all of its work"
        );
    } else {
        eprintln!("jax_bridge_transport: every round trip came back");
    }
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
