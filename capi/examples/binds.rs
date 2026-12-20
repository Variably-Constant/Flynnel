//! Prints what each C entry exposes of the crate, one `name<TAB>crate::path`
//! line for each crate path, which is the list the census reads for the C
//! surface:
//!
//!     cargo run --release --manifest-path capi/Cargo.toml --example binds > c_binds.tsv
//!     pwrs/target/release/census --surface c c_binds.tsv

fn main() {
    print!("{}", flynnel_capi::binds::bind_list());
}
