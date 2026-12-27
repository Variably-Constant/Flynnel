//! The wasmtime engine that a backend compiles its modules with.

use wasmtime::{Config, Engine};

use crate::backend::BackendError;

/// An engine whose functions can fail in this process.
///
/// By default wasmtime leaves it to the processor to find a division by zero
/// or an access past a memory. The processor faults there, and wasmtime
/// resumes the thread at an address outside the function. Windows ends a
/// process with shadow stacks at such a resume. A program on .NET 9 or later,
/// such as PowerShell, has them. There the compiled code finds these errors
/// itself, which makes a function slower that uses its memory a lot.
pub(super) fn new() -> Result<Engine, BackendError> {
    with_faults(!has_shadow_stacks())
}

/// An engine that finds errors through faults of the processor, or one whose
/// compiled code finds them.
fn with_faults(faults: bool) -> Result<Engine, BackendError> {
    let mut config = Config::new();
    config.signals_based_traps(faults);
    Engine::new(&config)
        .map_err(|why| BackendError::KernelCompile(format!("wasmtime did not start: {why}")))
}

/// Whether Windows keeps shadow stacks for the threads of this process.
#[cfg(windows)]
fn has_shadow_stacks() -> bool {
    /// `ProcessUserShadowStackPolicy`.
    const POLICY: i32 = 15;
    /// `EnableUserShadowStack`, the first flag of the policy.
    const ENABLED: u32 = 1;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn GetProcessMitigationPolicy(
            process: *mut core::ffi::c_void,
            policy: i32,
            buffer: *mut core::ffi::c_void,
            length: usize,
        ) -> i32;
    }
    let mut flags = 0u32;
    // SAFETY: the policy is one u32 of flags, which the call writes to a live
    // local of that size, and the handle of the current process needs no
    // closing.
    let read = unsafe {
        let flags = (&raw mut flags).cast();
        GetProcessMitigationPolicy(GetCurrentProcess(), POLICY, flags, size_of::<u32>())
    };
    // A Windows without shadow stacks refuses the policy.
    read != 0 && flags & ENABLED != 0
}

/// Whether Windows keeps shadow stacks for the threads of this process.
#[cfg(not(windows))]
fn has_shadow_stacks() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmtime::{Instance, Module, Store};

    /// A module with `divide` over two i32 and `load` of the i32 at a byte of
    /// its memory, from the WAT source:
    ///   (module
    ///     (memory 1)
    ///     (func (export "divide") (param i32 i32) (result i32)
    ///       local.get 0 local.get 1 i32.div_s)
    ///     (func (export "load") (param i32 i32) (result i32)
    ///       local.get 0 i32.load))
    const FAILING: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f,
        0x01, 0x7f, 0x03, 0x03, 0x02, 0x00, 0x00, 0x05, 0x03, 0x01, 0x00, 0x01, 0x07, 0x11, 0x02,
        0x06, 0x64, 0x69, 0x76, 0x69, 0x64, 0x65, 0x00, 0x00, 0x04, 0x6c, 0x6f, 0x61, 0x64, 0x00,
        0x01, 0x0a, 0x11, 0x02, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6d, 0x0b, 0x07, 0x00, 0x20,
        0x00, 0x28, 0x02, 0x00, 0x0b,
    ];

    #[test]
    fn both_engines_return_the_errors_of_a_function() {
        for faults in [true, false] {
            let engine = with_faults(faults).expect("wasmtime starts");
            let module = Module::new(&engine, FAILING).expect("the module compiles");
            let mut store = Store::new(&engine, ());
            let instance = Instance::new(&mut store, &module, &[]).expect("no imports");
            let mut call = |name: &str, a: i32, b: i32| {
                let function = instance.get_typed_func::<(i32, i32), i32>(&mut store, name);
                function.expect("the module exports it").call(&mut store, (a, b))
            };
            assert_eq!(call("divide", 7, 2).expect("no error"), 3, "faults {faults}");
            assert_eq!(call("load", 0, 0).expect("no error"), 0, "faults {faults}");
            let divided = format!("{:?}", call("divide", 1, 0).expect_err("a division by zero"));
            assert!(divided.contains("divide by zero"), "faults {faults}: {divided}");
            let past = format!("{:?}", call("load", 65_536, 0).expect_err("past the memory"));
            assert!(past.contains("out of bounds"), "faults {faults}: {past}");
            assert_eq!(call("divide", 8, 2).expect("no error"), 4, "faults {faults}");
        }
    }
}
