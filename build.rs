//! Exports this crate's `kernels/` folder to a direct dependent's build
//! script as `DEP_FLYNNEL_KERNELS`, through the `links = "flynnel"` key in
//! the manifest. A dependent that builds GPU peer user ops ahead of time,
//! for `GpuPeerConfig::user_ops_ptx` or `user_ops_native`, compiles them
//! with that folder on its include path, so they include the
//! `flynnel_wave.cuh` of the Flynnel they link.

fn main() {
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR for a build script");
    let kernels = std::path::Path::new(&manifest).join("kernels");
    println!("cargo::metadata=kernels={}", kernels.display());
    println!("cargo::rerun-if-changed=build.rs");
}
