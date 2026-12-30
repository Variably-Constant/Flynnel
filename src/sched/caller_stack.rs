//! A stack of a pool worker's size, kept per thread, for a caller that
//! runs the job it put in its own slot. A thread's first run makes the
//! stack, later runs reuse it, and it is freed when the thread exits. On
//! Windows the stack is a fiber's; elsewhere it is a mapping with a guard
//! page at each end, entered through `psm`.

use core::ffi::c_void;

/// Runs `f` on this thread's stack of at least `bytes`, made here if the
/// thread has none or a smaller one. A panic in `f` is caught on that
/// stack and resumed on the caller's. An error means no stack could be
/// made, and `f` has not run.
pub(crate) fn run<F: FnOnce()>(bytes: usize, f: F) -> Result<(), std::io::Error> {
    // Miri cannot switch stacks.
    if cfg!(miri) {
        f();
        return Ok(());
    }
    struct Data<F> {
        f: Option<F>,
        panic: Option<Box<dyn core::any::Any + Send>>,
    }
    unsafe fn call<F: FnOnce()>(data: *mut c_void) {
        // SAFETY: `data` is the `Data<F>` below, alive for the whole run.
        let data = unsafe { &mut *data.cast::<Data<F>>() };
        if let Some(f) = data.f.take() {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
                Ok(()) => {}
                Err(payload) => data.panic = Some(payload),
            }
        }
    }
    let mut data = Data {
        f: Some(f),
        panic: None,
    };
    platform::run(bytes, (&mut data as *mut Data<F>).cast(), call::<F>)?;
    if let Some(payload) = data.panic {
        std::panic::resume_unwind(payload);
    }
    Ok(())
}

/// The lowest usable address of the stack this thread is running a
/// caller's job on, or None when it runs on its own. On Windows the
/// thread's information block already describes a fiber's stack, so
/// this is None there.
pub(crate) fn running_stack_low() -> Option<usize> {
    platform::running_stack_low()
}

#[cfg(windows)]
mod platform {
    use core::cell::Cell;
    use core::ffi::c_void;
    use core::ptr;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn ConvertThreadToFiber(parameter: *mut c_void) -> *mut c_void;
        fn ConvertFiberToThread() -> i32;
        fn CreateFiberEx(
            commit: usize,
            reserve: usize,
            flags: u32,
            start: unsafe extern "system" fn(*mut c_void),
            parameter: *mut c_void,
        ) -> *mut c_void;
        fn SwitchToFiber(fiber: *mut c_void);
        fn DeleteFiber(fiber: *mut c_void);
        fn IsThreadAFiber() -> i32;
        fn SetThreadStackGuarantee(size: *mut u32) -> i32;
    }

    /// Saves and restores the floating-point state across a switch.
    const FIBER_FLAG_FLOAT_SWITCH: u32 = 1;
    /// Stack the fiber reserves for its overflow handler, as the
    /// standard library reserves on a thread's own stack.
    const OVERFLOW_GUARANTEE: u32 = 0x5000;

    /// One switch: the work, its data, and the fiber to switch back to.
    struct Switch {
        data: *mut c_void,
        call: unsafe fn(*mut c_void),
        back: *mut c_void,
    }

    /// This thread's fiber and the bytes its stack reserves, deleted when
    /// the thread exits.
    struct Cached {
        fiber: Cell<*mut c_void>,
        bytes: Cell<usize>,
    }

    impl Drop for Cached {
        fn drop(&mut self) {
            let fiber = self.fiber.get();
            if !fiber.is_null() {
                // SAFETY: the thread is exiting on its own stack, so the
                // fiber is not running, and only this cache holds it.
                unsafe { DeleteFiber(fiber) };
            }
        }
    }

    thread_local! {
        static CACHED: Cached = const {
            Cached { fiber: Cell::new(ptr::null_mut()), bytes: Cell::new(0) }
        };
        static SWITCH: Cell<*const Switch> = const { Cell::new(ptr::null()) };
    }

    unsafe extern "system" fn fiber_main(_: *mut c_void) {
        let mut guarantee = OVERFLOW_GUARANTEE;
        // SAFETY: sets this fiber's own guarantee from a local.
        unsafe { SetThreadStackGuarantee(&mut guarantee) };
        loop {
            let switch = SWITCH.with(Cell::get);
            // SAFETY: `run` published `switch` before switching here and
            // stays inside SwitchToFiber until this fiber switches back.
            unsafe {
                ((*switch).call)((*switch).data);
                SwitchToFiber((*switch).back);
            }
        }
    }

    pub(super) fn running_stack_low() -> Option<usize> {
        None
    }

    /// The fiber running on this thread, read from the thread's
    /// information block as GetCurrentFiber reads it.
    #[cfg(target_arch = "x86_64")]
    fn current_fiber() -> *mut c_void {
        let fiber: *mut c_void;
        // SAFETY: gs:[0x20] is this thread's NT_TIB.FiberData.
        unsafe {
            core::arch::asm!("mov {}, gs:[0x20]", out(reg) fiber, options(nostack, readonly, preserves_flags));
        }
        fiber
    }

    /// The fiber running on this thread, read from the thread's
    /// information block as GetCurrentFiber reads it.
    #[cfg(target_arch = "aarch64")]
    fn current_fiber() -> *mut c_void {
        let fiber: *mut c_void;
        // SAFETY: x18 holds this thread's TEB, whose NT_TIB.FiberData is at 0x20.
        unsafe {
            core::arch::asm!("ldr {}, [x18, #0x20]", out(reg) fiber, options(nostack, readonly, preserves_flags));
        }
        fiber
    }

    pub(super) fn run(
        bytes: usize,
        data: *mut c_void,
        call: unsafe fn(*mut c_void),
    ) -> Result<(), std::io::Error> {
        if !SWITCH.with(Cell::get).is_null() {
            // Already on this thread's fiber, so already on its stack.
            // SAFETY: as the caller's contract for `call` and `data`.
            unsafe { call(data) };
            return Ok(());
        }
        let fiber = CACHED.with(|cached| -> Result<*mut c_void, std::io::Error> {
            if cached.fiber.get().is_null() || cached.bytes.get() < bytes {
                // SAFETY: no precondition; a null result is the failure.
                let made = unsafe {
                    CreateFiberEx(
                        0,
                        bytes,
                        FIBER_FLAG_FLOAT_SWITCH,
                        fiber_main,
                        ptr::null_mut(),
                    )
                };
                if made.is_null() {
                    return Err(std::io::Error::last_os_error());
                }
                let old = cached.fiber.replace(made);
                if !old.is_null() {
                    // SAFETY: this thread is on its own stack, so the old
                    // fiber is not running, and only this cache held it.
                    unsafe { DeleteFiber(old) };
                }
                cached.bytes.set(bytes);
            }
            Ok(cached.fiber.get())
        })?;
        // SAFETY: a query with no precondition.
        let was_fiber = unsafe { IsThreadAFiber() } != 0;
        let back = if was_fiber {
            current_fiber()
        } else {
            // SAFETY: this thread is not a fiber, so it can be converted.
            unsafe { ConvertThreadToFiber(ptr::null_mut()) }
        };
        if back.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let switch = Switch { data, call, back };
        SWITCH.with(|s| s.set(&switch));
        // SAFETY: `fiber` is this thread's cached fiber and is not running;
        // it runs `switch` and switches back to `back`.
        unsafe { SwitchToFiber(fiber) };
        SWITCH.with(|s| s.set(ptr::null()));
        // SAFETY: this thread was converted above and is back on its own fiber.
        if !was_fiber && unsafe { ConvertFiberToThread() } == 0 {
            notice!(
                "flynnel: a caller's thread stays a fiber after its job ran on the pool's stack ({})",
                std::io::Error::last_os_error()
            );
        }
        Ok(())
    }
}

#[cfg(unix)]
mod platform {
    use core::cell::Cell;
    use core::ffi::c_void;
    use core::ptr;

    /// This thread's mapping: the stack's lowest usable address, its
    /// usable bytes and the page size, unmapped when the thread exits. A
    /// guard page is on each side of the usable bytes.
    struct Cached {
        base: Cell<*mut u8>,
        bytes: Cell<usize>,
        page: Cell<usize>,
        running: Cell<bool>,
    }

    impl Drop for Cached {
        fn drop(&mut self) {
            let base = self.base.get();
            if !base.is_null() {
                let page = self.page.get();
                // SAFETY: the mapping is this cache's and not in use, since
                // the thread is exiting on its own stack.
                unsafe { libc::munmap(base.sub(page).cast(), self.bytes.get() + 2 * page) };
            }
        }
    }

    thread_local! {
        static CACHED: Cached = const {
            Cached {
                base: Cell::new(ptr::null_mut()),
                bytes: Cell::new(0),
                page: Cell::new(0),
                running: Cell::new(false),
            }
        };
    }

    pub(super) fn running_stack_low() -> Option<usize> {
        CACHED.with(|cached| cached.running.get().then(|| cached.base.get() as usize))
    }

    /// Maps `bytes` rounded up to a page, with a guard page on each side,
    /// and returns the usable base, the usable bytes and the page size.
    fn map(bytes: usize) -> Result<(*mut u8, usize, usize), std::io::Error> {
        // SAFETY: a query with no precondition.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 {
            return Err(std::io::Error::last_os_error());
        }
        let page = page as usize;
        let usable = bytes.div_ceil(page) * page;
        let total = usable + 2 * page;
        // SAFETY: a fresh anonymous mapping; MAP_FAILED is the failure.
        let whole = unsafe {
            libc::mmap(
                ptr::null_mut(),
                total,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if whole == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: the range is inside the mapping just made.
        let base = unsafe { whole.cast::<u8>().add(page) };
        // SAFETY: as above.
        if unsafe { libc::mprotect(base.cast(), usable, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
            let error = std::io::Error::last_os_error();
            // SAFETY: the whole mapping is this function's and unused.
            unsafe { libc::munmap(whole, total) };
            return Err(error);
        }
        Ok((base, usable, page))
    }

    pub(super) fn run(
        bytes: usize,
        data: *mut c_void,
        call: unsafe fn(*mut c_void),
    ) -> Result<(), std::io::Error> {
        CACHED.with(|cached| {
            if cached.running.get() {
                // Already on this thread's mapping, so already on its stack.
                // SAFETY: as the caller's contract for `call` and `data`.
                unsafe { call(data) };
                return Ok(());
            }
            if cached.base.get().is_null() || cached.bytes.get() < bytes {
                let (base, usable, page) = map(bytes)?;
                let old = cached.base.replace(base);
                if !old.is_null() {
                    let old_page = cached.page.get();
                    // SAFETY: the old mapping is not in use (`running` is
                    // false) and only this cache held it.
                    unsafe {
                        libc::munmap(old.sub(old_page).cast(), cached.bytes.get() + 2 * old_page)
                    };
                }
                cached.bytes.set(usable);
                cached.page.set(page);
            }
            cached.running.set(true);
            // SAFETY: the stack is this thread's mapping, usable and unused,
            // and `call` catches any panic, so nothing unwinds out of it.
            unsafe { psm::on_stack(cached.base.get(), cached.bytes.get(), || call(data)) };
            cached.running.set(false);
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{run, running_stack_low};

    /// Calls itself, with a page of locals in each frame, until it uses
    /// `bytes` of stack below the address `top`. Returns the number of calls.
    #[inline(never)]
    fn use_stack(top: usize, bytes: usize) -> usize {
        let page = std::hint::black_box([0u8; 4096]);
        if top - page.as_ptr() as usize >= bytes {
            return 1;
        }
        use_stack(top, bytes) + 1 + usize::from(page[0])
    }

    #[test]
    fn a_small_thread_runs_a_deep_body_on_the_kept_stack() {
        let small = std::thread::Builder::new()
            .stack_size(512 * 1024)
            .spawn(|| {
                let mut calls = 0;
                run(8 * 1024 * 1024, || {
                    let top = std::hint::black_box(0u8);
                    calls = use_stack(&raw const top as usize, 4 * 1024 * 1024);
                })
                .expect("a stack was made");
                calls
            })
            .expect("the thread started");
        let calls = small.join().expect("the body fit the kept stack");
        assert!(calls > 1, "4 MiB take more than one call");
    }

    #[test]
    fn a_panic_on_the_kept_stack_resumes_on_the_caller() {
        let caught = std::panic::catch_unwind(|| {
            run(1024 * 1024, || panic!("raised on the kept stack")).expect("a stack was made");
        });
        let payload = caught.expect_err("the panic got to the caller");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"raised on the kept stack")
        );
    }

    #[test]
    fn a_nested_run_stays_on_the_stack_it_is_on() {
        assert!(
            running_stack_low().is_none(),
            "a thread on its own stack reports none"
        );
        let mut outer = None;
        let mut inner = None;
        run(1024 * 1024, || {
            outer = running_stack_low();
            run(1024 * 1024, || inner = running_stack_low()).expect("the nested run ran");
        })
        .expect("a stack was made");
        assert_eq!(
            outer, inner,
            "a nested run reports the stack it is already on"
        );
        #[cfg(unix)]
        assert!(
            outer.is_some(),
            "a run on the kept stack reports its low end"
        );
        assert!(running_stack_low().is_none(), "the run has ended");
    }
}
