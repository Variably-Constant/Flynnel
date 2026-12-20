//! A script whose commands' work on the pool runs in the background lane
//! and ends at the first stop: the module's form of the crate's background
//! scope, with the flag a script raises to stop that work itself.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pwrs::prelude::*;

thread_local! {
    /// How many [`InvokeFlynnelBackgroundScope`] scripts are running on this
    /// thread.
    static OPEN: Cell<u32> = const { Cell::new(0) };
    /// The flags of the scripts among them that were given one, outermost
    /// first.
    static FLAGS: RefCell<Vec<Arc<AtomicBool>>> = const { RefCell::new(Vec::new()) };
    /// Whether a dispatch stopped in the innermost of them.
    static STOPPED: Cell<bool> = const { Cell::new(false) };
}

/// Whether a script of [`InvokeFlynnelBackgroundScope`] is running on this
/// thread.
fn open() -> bool {
    OPEN.with(|open| open.get()) != 0
}

/// Runs `work`, a command's dispatch that can stop, in the crate's
/// background scope while a script scope is open on this thread, and
/// answers what `work` answers, or the stop as an error that ends the
/// script. A raised flag of any open script scope stops it as foreground
/// work on the pool does. The crate's scope is caught here, so its unwind
/// never leaves this call.
pub(crate) fn run<R>(work: impl FnOnce() -> PsResult<R>) -> PsResult<R> {
    if !open() {
        return work();
    }
    let flags = FLAGS.with(|flags| flags.borrow().clone());
    let ran = if flags.is_empty() {
        flynnel::sched::par_iter::in_background_scope(work)
    } else {
        flynnel::sched::par_iter::in_background_scope_until(
            move || flags.iter().any(|flag| flag.load(Ordering::Acquire)),
            work,
        )
    };
    match ran {
        Ok(answer) => answer,
        Err(stopped) => {
            STOPPED.with(|cell| cell.set(true));
            Err(PsError::new(
                ErrorCategory::OperationStopped,
                "FlynnelBackgroundStopped",
                format!("{stopped}, so the background scope's script ends here"),
            )
            .terminating())
        }
    }
}

/// `plan` as background work while a script scope is open on this thread,
/// for a command whose dispatch runs every leaf, which the lane changes
/// only by keeping it from counting as foreground work.
pub(crate) fn lane(plan: flynnel::JobPlan) -> flynnel::JobPlan {
    if open() { plan.in_background() } else { plan }
}

/// A running script of the scope, counted while it lives, with its flag
/// among the open scripts' flags when it was given one.
struct OpenScript {
    flagged: bool,
}

impl OpenScript {
    fn open(flag: Option<Arc<AtomicBool>>) -> Self {
        OPEN.with(|open| open.set(open.get() + 1));
        let flagged = flag.is_some();
        if let Some(flag) = flag {
            FLAGS.with(|flags| flags.borrow_mut().push(flag));
        }
        OpenScript { flagged }
    }
}

impl Drop for OpenScript {
    fn drop(&mut self) {
        if self.flagged {
            FLAGS.with(|flags| drop(flags.borrow_mut().pop()));
        }
        OPEN.with(|open| open.set(open.get() - 1));
    }
}

/// A flag that stops the background work of the scripts that read it,
/// raised and lowered from any thread: the -Until of
/// Invoke-FlynnelBackgroundScope.
///
/// A worker reads it at every boundary of every dispatch those scripts make
/// on the pool, so raising it stops a dispatch already running at its next
/// boundary. It is for foreground work the pool cannot see, such as a
/// script in another runspace that makes no dispatch of its own.
#[psclass(name = "Flynnel.StopFlag", mode = proxy)]
pub struct StopFlag {
    #[psfield(skip)]
    raised: Arc<AtomicBool>,
}

/// The operations of a `Flynnel.StopFlag`.
#[psmethods]
impl StopFlag {
    /// A flag, lowered. A script reaches this as `[Flynnel.StopFlag]::new()`.
    pub fn new() -> PsResult<StopFlag> {
        Ok(StopFlag { raised: Arc::new(AtomicBool::new(false)) })
    }

    /// Raises the flag, so the scripts reading it stop at the next boundary
    /// of their dispatches.
    pub fn raise(&self) -> PsResult<()> {
        self.raised.store(true, Ordering::Release);
        Ok(())
    }

    /// Lowers the flag, so the scripts reading it run on.
    pub fn lower(&self) -> PsResult<()> {
        self.raised.store(false, Ordering::Release);
        Ok(())
    }

    /// Whether the flag is raised.
    pub fn is_raised(&self) -> PsResult<bool> {
        Ok(self.raised.load(Ordering::Acquire))
    }
}

/// Runs a script with the work its commands put on this module's pool, from
/// this thread, in the background lane: that work gives way to foreground
/// work on the pool, and the first dispatch that stops for it ends the
/// script.
///
/// The script's output is written once it ends without a stop. When a
/// dispatch stops, the script ends at that command, its output is
/// discarded, and the command writes a FlynnelBackgroundStopped error
/// instead, so nothing a stopped script half made reaches the pipeline. A
/// script that catches the stop itself runs on, and its output is written.
///
/// With -Until, a raised flag stops the script's dispatches as foreground
/// work on the pool does, for foreground work the pool cannot see. Every
/// open scope's flag reaches the dispatches of the scopes inside it.
///
/// The kernels' dispatches stop: the array, text and file commands and
/// Measure-FlynnelPrimitive. The racing, accelerator, hybrid and
/// linear-algebra commands run every leaf of their dispatches in the lane,
/// so a race still starts every attempt together, and the CPU runs a
/// command makes beside device work in flight run as foreground work, as
/// they do in the crate's scope. The native chunk runner runs every chunk
/// as foreground work, as its v1 contract fixes. A command run with -AsJob
/// runs on a job's own thread, where its dispatches are foreground work.
/// Scopes nest, and a stop ends the innermost.
///
/// # Examples
///
/// `Invoke-FlynnelBackgroundScope { Measure-FlynnelReduce -InputObject $x -Operation Sum }`
///
/// `$flag = [Flynnel.StopFlag]::new(); Invoke-FlynnelBackgroundScope -Until $flag { Invoke-FlynnelMap -InputObject $x -Operation Sqrt }`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelBackgroundScope",
    alias = "Invoke-FlyBackgroundScope",
    output = ["System.Object"]
)]
#[derive(Default)]
pub struct InvokeFlynnelBackgroundScope {
    /// The script whose commands' work on the pool runs in the background
    /// lane.
    #[param(mandatory, position = 0)]
    pub script_block: PsScriptBlock,
    /// A flag whose raising stops the script's dispatches at their next
    /// boundary, beside foreground work on the pool.
    #[param]
    pub until: Option<PsProxy<StopFlag>>,
}

impl Cmdlet for InvokeFlynnelBackgroundScope {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let flag = match &self.until {
            Some(until) => Some(until.with(|flag| Arc::clone(&flag.raised))?),
            None => None,
        };
        let outer = STOPPED.with(|cell| cell.replace(false));
        let ran = {
            let _open = OpenScript::open(flag);
            self.script_block.call(ps, &[])
        };
        let stopped = STOPPED.with(|cell| cell.replace(outer));
        match ran {
            Ok(output) => {
                for object in output {
                    ps.write(object)?;
                }
                Ok(())
            }
            Err(error) if stopped => Err(PsError::new(
                ErrorCategory::OperationStopped,
                "FlynnelBackgroundStopped",
                format!(
                    "a dispatch in the script stopped for foreground work, so the script ended there \
                     and its output is discarded: {}",
                    error.message
                ),
            )),
            Err(error) => Err(error),
        }
    }
}
