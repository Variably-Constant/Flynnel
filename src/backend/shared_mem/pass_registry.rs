//! Process-local closure registry. Each participating process
//! registers `closure_id -> handler` at startup; the wire-format
//! `Pass` record contains `(closure_id, args)` rather than the
//! closure code itself.
//!
//! Rust closures cannot be safely serialized across process
//! boundaries - function pointers are not position-stable across
//! address spaces and captured environment can hold non-portable
//! types. The pattern here mirrors how Ray, Akka, and similar
//! distributed actor frameworks dispatch user code: each peer
//! declares the closures it knows about, and the wire only
//! sends the id + serialized args.
//!
//! Identifiers are caller-chosen `u32` values. For deterministic
//! cross-process agreement, callers can hash a stable string name
//! and use the resulting value as both the registry key and the
//! wire id; [`hash_name`] provides an FNV-1a hash for that purpose.

use core::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Arc;

use crate::sched::hazard::{HazardDomain, ReaderLease, ReaderSlot};

/// One unit of work that can be sent across the ring: a
/// closure-identifier plus its already-serialized argument blob.
/// The handler the receiving process has registered under
/// `closure_id` is responsible for decoding `args`.
#[derive(Debug, Clone)]
pub struct Pass {
    /// Identifier the receiving process uses to look up its
    /// registered handler. Typically derived deterministically
    /// via [`hash_name`] from a stable kernel name.
    pub closure_id: u32,
    /// Already-serialized argument blob; the handler decodes it.
    pub args: Vec<u8>,
}

/// Result of executing a Pass. Bytes are caller-defined; the
/// originating process knows how to interpret them.
pub type PassResult = Result<Vec<u8>, PassError>;

/// Failure modes for [`execute`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PassError {
    /// No handler is registered under this `closure_id` in the
    /// current process.
    UnknownClosureId(u32),
    /// The handler itself returned an error; payload is its
    /// human-readable diagnostic.
    ExecutionError(String),
}

impl std::fmt::Display for PassError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PassError::UnknownClosureId(id) => write!(f, "no handler for closure id {id}"),
            PassError::ExecutionError(msg) => write!(f, "handler failed: {msg}"),
        }
    }
}

impl std::error::Error for PassError {}

/// Handler shape: takes raw arg bytes, returns either raw response
/// bytes or a structured error.
/// Shared rather than owned so that a handler returned by
/// [`register`] or [`unregister`] stays callable while a peer is
/// still executing through the copy the table held.
pub type PassHandler = Arc<dyn Fn(&[u8]) -> PassResult + Send + Sync + 'static>;

/// The handlers of this process under their ids.
///
/// A published table never changes. A registration or a removal publishes a
/// changed copy in its place, so each id is in a table once, and a lookup
/// sees all of a change or none of it.
struct Handlers {
    /// Each id once, with its handler.
    entries: Vec<(u32, PassHandler)>,
    /// The same entries for the lookup, which finds a handler here without
    /// another step. The search for an id starts at the id masked by the
    /// length, which is a power of two, and ends at a free place. There is
    /// always one.
    places: Box<[Option<(u32, PassHandler)>]>,
}

impl Handlers {
    /// A table of `entries`, whose ids are different.
    fn of(entries: Vec<(u32, PassHandler)>) -> Self {
        let mut places = vec![None; (2 * entries.len()).next_power_of_two()].into_boxed_slice();
        let mask = places.len() - 1;
        for entry in &entries {
            let mut at = entry.0 as usize & mask;
            while places[at].is_some() {
                at = (at + 1) & mask;
            }
            places[at] = Some(entry.clone());
        }
        Self { entries, places }
    }

    #[inline]
    fn get(&self, id: u32) -> Option<&PassHandler> {
        let mask = self.places.len() - 1;
        let mut at = id as usize & mask;
        loop {
            let (held, handler) = self.places[at].as_ref()?;
            if *held == id {
                return Some(handler);
            }
            at = (at + 1) & mask;
        }
    }
}

/// Passes that may be executing at once: one slot for each thread that
/// has executed one, held until it exits, and one more for each pass a
/// running handler executes on its own thread.
const READERS: usize = 256;

/// Replaced tables that a running pass still uses. Each pass uses one.
const RETIRED: usize = 256;

/// The table, or null before the first registration.
static HANDLERS: AtomicPtr<Handlers> = AtomicPtr::new(core::ptr::null_mut());

static DOMAIN: HazardDomain<Handlers, READERS, RETIRED> = HazardDomain::new();

thread_local! {
    /// Where this thread publishes in the domain, read on every pass.
    static SLOT: ReaderSlot<Handlers> = const { ReaderSlot::new() };
    /// This thread's reader slot, claimed on its first pass and handed
    /// back when the thread exits.
    static READER: ReaderLease<Handlers, READERS, RETIRED> = DOMAIN.lease_with(&SLOT);
}

/// Runs `f` on the table, which stays alive until `f` returns.
fn with_handlers<R>(f: impl FnOnce(Option<&Handlers>) -> R) -> R {
    // SAFETY: `HANDLERS` holds null or a box, and `change` retires in this
    // domain what it takes out.
    unsafe { DOMAIN.with_local(&SLOT, &READER, &HANDLERS, f) }
}

/// Publishes a table with `handler` under `id`, or without `id` when there is
/// none, and returns the handler that was under it. It starts again when
/// another thread published a table meanwhile.
fn change(id: u32, handler: Option<&PassHandler>) -> Option<PassHandler> {
    loop {
        // Held until the exchange. The table is not freed during the copy
        // then, and no newer table has its address when the exchange
        // compares.
        //
        // SAFETY: as in `with_handlers`, and the guard is a local.
        let guard = unsafe { DOMAIN.protect_local(&SLOT, &READER, &HANDLERS) };
        let table = guard.get();
        let previous = table.and_then(|table| table.get(id)).cloned();
        if previous.is_none() && handler.is_none() {
            guard.release_from(&HANDLERS);
            return None;
        }
        let mut entries = table.map_or_else(Vec::new, |table| table.entries.clone());
        entries.retain(|(held, _)| *held != id);
        entries.extend(handler.map(|handler| (id, Arc::clone(handler))));
        let next = Box::into_raw(Box::new(Handlers::of(entries)));
        let seen = table.map_or(core::ptr::null_mut(), |table| core::ptr::from_ref(table).cast_mut());
        // SeqCst because this unlink is one of the four operations in the
        // hazard domain's Dekker pair; see HazardDomain::retire for what an
        // AcqRel here would permit.
        let exchanged = HANDLERS.compare_exchange(seen, next, Ordering::SeqCst, Ordering::Acquire);
        guard.release_from(&HANDLERS);
        match exchanged {
            Ok(replaced) => {
                // SAFETY: the exchange removed it from the only place a
                // lookup reads, and it is retired once.
                unsafe { DOMAIN.retire(replaced) };
                return previous;
            }
            Err(newer) => {
                debug_assert_ne!(newer, next, "the new table was never published");
                // SAFETY: never published, so nothing else has it.
                drop(unsafe { Box::from_raw(next) });
            }
        }
    }
}

/// Register `handler` under `id`. Returns the previous handler if
/// one was registered, so callers that want unique-id semantics can
/// assert on `None`. Re-registration is intentional: hot-reload of
/// handler implementations works by re-registering the same id.
pub fn register<F>(id: u32, handler: F) -> Option<PassHandler>
where
    F: Fn(&[u8]) -> PassResult + Send + Sync + 'static,
{
    let handler: PassHandler = Arc::new(handler);
    change(id, Some(&handler))
}

/// Unregister `id`; returns the previously-registered handler if any.
///
/// The registry drops its own reference when no pass that started before the
/// removal is running any more.
pub fn unregister(id: u32) -> Option<PassHandler> {
    change(id, None)
}

/// True when `id` has a handler registered in the current process.
pub fn is_registered(id: u32) -> bool {
    with_handlers(|table| table.is_some_and(|table| table.get(id).is_some()))
}

/// Number of handlers registered in the current process.
pub fn registered_count() -> usize {
    with_handlers(|table| table.map_or(0, |table| table.entries.len()))
}

/// Execute `pass` against the locally-registered handler. Returns
/// [`PassError::UnknownClosureId`] when no handler is registered
/// under `pass.closure_id`.
pub fn execute(pass: &Pass) -> PassResult {
    execute_args(pass.closure_id, &pass.args)
}

/// [`execute`] for arguments that are still in the slot they came in.
pub(super) fn execute_args(id: u32, args: &[u8]) -> PassResult {
    with_handlers(|table| match table.and_then(|table| table.get(id)) {
        Some(handler) => handler(args),
        None => Err(PassError::UnknownClosureId(id)),
    })
}

/// Deterministic 32-bit hash of a stable string name. FNV-1a 32-bit
/// variant; same input always yields the same id across processes
/// and runs, so callers can use [`hash_name`] to derive `closure_id`
/// from a kernel name without coordinating numeric ids out-of-band.
pub fn hash_name(name: &str) -> u32 {
    let mut hash: u32 = 0x811C_9DC5;
    for byte in name.as_bytes() {
        hash ^= *byte as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_then_execute_round_trips() {
        let id = hash_name("flynnel_test_doubler");
        register(id, |args| {
            assert_eq!(args.len(), 8);
            let mut arr = [0u8; 8];
            arr.copy_from_slice(args);
            let n = u64::from_le_bytes(arr);
            Ok((n * 2).to_le_bytes().to_vec())
        });

        let pass = Pass {
            closure_id: id,
            args: 21u64.to_le_bytes().to_vec(),
        };
        let bytes = execute(&pass).expect("execute");
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&bytes);
        assert_eq!(u64::from_le_bytes(arr), 42);
        unregister(id);
    }

    #[test]
    fn unknown_id_returns_specific_error() {
        let pass = Pass {
            closure_id: 0xDEAD_BEEF,
            args: vec![],
        };
        match execute(&pass) {
            Err(PassError::UnknownClosureId(id)) => assert_eq!(id, 0xDEAD_BEEF),
            other => panic!("expected UnknownClosureId, got {other:?}"),
        }
    }

    #[test]
    fn hash_name_is_deterministic() {
        let a = hash_name("flynnel.kernels.add_one");
        let b = hash_name("flynnel.kernels.add_one");
        assert_eq!(a, b);
        let c = hash_name("flynnel.kernels.add_two");
        assert_ne!(a, c, "different names must hash to different ids");
    }

    #[test]
    fn re_register_returns_previous_handler() {
        let id = hash_name("flynnel_test_rereg");
        assert!(register(id, |_| Ok(vec![1])).is_none());
        let prev = register(id, |_| Ok(vec![2]));
        assert!(prev.is_some(), "second register must surface previous");
        unregister(id);
    }

    /// The outer handler runs a pass of its own, removes itself, and is still
    /// alive. It is dropped when its pass has returned.
    #[test]
    fn a_handler_that_removes_itself_lives_until_its_pass_returns() {
        let inner = hash_name("flynnel_test_nested_inner");
        let outer = hash_name("flynnel_test_nested_outer");
        let captured = Arc::new(());
        let held = Arc::clone(&captured);
        register(inner, |args| Ok(args.iter().map(|b| b + 1).collect()));
        register(outer, move |args| {
            let mut got = execute(&Pass { closure_id: inner, args: args.to_vec() })?;
            assert!(unregister(outer).is_some());
            assert_eq!(Arc::strong_count(&held), 2, "the running handler is alive");
            got.push(0xFF);
            Ok(got)
        });
        let got = execute(&Pass { closure_id: outer, args: vec![1, 2] }).expect("outer runs");
        assert_eq!(got, vec![2, 3, 0xFF]);
        // A pass that another test runs now may use a table with the outer
        // handler in it.
        let since = std::time::Instant::now();
        while Arc::strong_count(&captured) > 1 {
            assert!(since.elapsed().as_secs() < 30, "the handler was never dropped");
            std::thread::yield_now();
        }
        assert!(unregister(inner).is_some());
    }

    /// Ids whose searches start at the same place of an index of any size.
    fn colliding(n: u32) -> u32 {
        0x5A5A + (n << 20)
    }

    /// The reply of the handler under `id`, which is one byte.
    fn reply(id: u32) -> Option<u8> {
        match execute_args(id, &[]) {
            Ok(bytes) => Some(bytes[0]),
            Err(PassError::UnknownClosureId(unknown)) => {
                assert_eq!(unknown, id);
                None
            }
            Err(failed) => panic!("{failed}"),
        }
    }

    /// An id that is registered again after a colliding one has gone is
    /// still one registration.
    #[test]
    fn an_id_is_in_the_table_once() {
        let (first, second) = (colliding(1), colliding(2));
        assert!(register(first, |_| Ok(vec![1])).is_none());
        assert!(register(second, |_| Ok(vec![2])).is_none());
        assert!(unregister(first).is_some());
        assert!(register(second, |_| Ok(vec![3])).is_some(), "it replaces the handler it had");
        assert_eq!(reply(second), Some(3));
        assert!(unregister(second).is_some());
        assert_eq!(reply(second), None, "a removed id has no handler");
    }

    /// Four threads register, run and remove colliding ids at once. Each
    /// finds its own handler from its registration to its removal.
    #[test]
    fn threads_that_register_at_once_keep_their_handlers() {
        const ROUNDS: usize = if cfg!(miri) { 12 } else { 20_000 };
        std::thread::scope(|scope| {
            for thread in 0..4u8 {
                scope.spawn(move || {
                    let shared = colliding(16 + u32::from(thread) / 2);
                    let own = colliding(32 + u32::from(thread));
                    for _ in 0..ROUNDS {
                        register(shared, move |_| Ok(vec![thread]));
                        assert!(register(own, move |_| Ok(vec![thread])).is_none());
                        assert_eq!(reply(own), Some(thread));
                        unregister(shared);
                        assert!(unregister(own).is_some(), "the registration was lost");
                    }
                });
            }
        });
        assert!((16..18).chain(32..36).all(|n| !is_registered(colliding(n))));
    }

    /// The index grows with the handlers, and each stays under its id.
    #[test]
    fn a_table_grows_with_its_handlers() {
        const IDS: u32 = if cfg!(miri) { 40 } else { 600 };
        let id = |n: u32| 0x7000_0000 + n * 3;
        for n in 0..IDS {
            assert!(register(id(n), move |_| Ok(n.to_le_bytes().to_vec())).is_none());
        }
        assert!(registered_count() >= IDS as usize);
        for n in 0..IDS {
            assert_eq!(execute_args(id(n), &[]), Ok(n.to_le_bytes().to_vec()));
        }
        for n in 0..IDS {
            assert!(unregister(id(n)).is_some());
            assert!(!is_registered(id(n)));
        }
    }
}
