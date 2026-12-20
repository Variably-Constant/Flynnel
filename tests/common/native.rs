//! User ops built as relocatable native code ahead of time, the way a
//! caller's toolchain builds them for `GpuPeerConfig::user_ops_native`:
//! NVRTC compiles a relocatable cubin for a named architecture, and the
//! CUDA toolkit's `fatbinary` tool packs cubins into one fatbinary.
//!
//! Included through `#[path]` by the test binaries that use it, each of
//! which uses a different part, so what one binary does not call is dead
//! code there under `-D warnings`.
#![allow(dead_code)]

use std::path::PathBuf;

/// This host's first CUDA device as the `XY` of `sm_XY`.
pub fn device_sm() -> String {
    let ctx = cudarc::driver::CudaContext::new(0).expect("a CUDA device is required for this test");
    let (major, minor) = ctx.compute_capability().expect("the device's compute capability");
    format!("{major}{minor}")
}

/// An architecture whose cubin this device cannot run: one of another
/// major version.
pub fn other_sm(sm: &str) -> &'static str {
    if sm.starts_with('7') { "86" } else { "75" }
}

/// `src` compiled by NVRTC with `-rdc=true` into a cubin for `sm_<sm>`, with
/// `options` added after those two.
pub fn cubin(src: &str, sm: &str, options: &[&str]) -> Vec<u8> {
    use cudarc::nvrtc::{result, sys};

    let source = std::ffi::CString::new(src).expect("the source holds no NUL");
    let program = result::create_program(&source, None).expect("NVRTC creates the program");
    let mut opts = vec!["-rdc=true".to_string(), format!("--gpu-architecture=sm_{sm}")];
    opts.extend(options.iter().map(|o| o.to_string()));
    // SAFETY: `program` came from create_program, `source` outlives it, and
    // it is destroyed below after its last use.
    let compiled = unsafe { result::compile_program(program, &opts) };
    if let Err(e) = compiled {
        // SAFETY: as above.
        let log = match unsafe { result::get_program_log(program) } {
            Ok(log) => log.iter().take_while(|&&c| c != 0).map(|&c| c as u8 as char).collect::<String>(),
            Err(log_error) => format!("no log: {log_error:?}"),
        };
        panic!("NVRTC refused the ops for sm_{sm} with {opts:?}: {e:?}\n{log}");
    }
    let mut size = 0usize;
    // SAFETY: a compiled program and a live out pointer.
    let sized = unsafe { sys::nvrtcGetCUBINSize(program, &mut size) };
    assert_eq!(sized, sys::nvrtcResult::NVRTC_SUCCESS, "nvrtcGetCUBINSize for sm_{sm}");
    let mut image = vec![0u8; size];
    // SAFETY: `image` holds the `size` bytes NVRTC reported.
    let got = unsafe { sys::nvrtcGetCUBIN(program, image.as_mut_ptr().cast()) };
    assert_eq!(got, sys::nvrtcResult::NVRTC_SUCCESS, "nvrtcGetCUBIN for sm_{sm}");
    // SAFETY: destroyed once, after its last use.
    unsafe { result::destroy_program(program) }.expect("NVRTC frees the program");
    image
}

/// The CUDA toolkit's `fatbinary` tool: on `PATH`, or else under
/// `CUDA_PATH`'s `bin`.
fn fatbinary_tool() -> Option<PathBuf> {
    let name = if cfg!(windows) { "fatbinary.exe" } else { "fatbinary" };
    let on_path = std::env::var_os("PATH").into_iter().flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>());
    let in_toolkit = std::env::var_os("CUDA_PATH").map(|root| PathBuf::from(root).join("bin"));
    on_path.chain(in_toolkit).map(|dir| dir.join(name)).find(|tool| tool.is_file())
}

/// `cubins`, each `(sm, image)`, packed by the CUDA toolkit's `fatbinary`
/// into one fatbinary of relocatable code, or `None` where this host has no
/// `fatbinary`. `name` keeps the files of one call apart from another's.
pub fn fatbinary(name: &str, cubins: &[(&str, &[u8])]) -> Option<Vec<u8>> {
    let tool = fatbinary_tool()?;
    let dir = std::env::temp_dir().join(format!("flynnel-native-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder for the cubins");
    let mut args = vec![
        format!("--create={}", dir.join("ops.fatbin").display()),
        "-64".to_string(),
        "--device-c".to_string(),
    ];
    for (sm, image) in cubins {
        let path = dir.join(format!("ops_sm{sm}.cubin"));
        std::fs::write(&path, image).expect("write a cubin for fatbinary");
        args.push(format!("--image3=kind=elf,sm={sm},file={}", path.display()));
    }
    let out = std::process::Command::new(&tool).args(&args).output().expect("fatbinary starts");
    assert!(
        out.status.success(),
        "{} {args:?} failed:\n{}{}",
        tool.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let fatbin = std::fs::read(dir.join("ops.fatbin")).expect("read the fatbinary");
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        eprintln!("flynnel native test objects: {} was not removed: {e}", dir.display());
    }
    Some(fatbin)
}
