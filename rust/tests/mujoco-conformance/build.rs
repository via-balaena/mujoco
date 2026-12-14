//! Propagate `-Wl,-rpath,<repo>/build/lib` into conformance test executables on Unix.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=MUJOCO_ORACLE_LIB_DIR");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let default_lib_dir = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("repository root")
        .join("build/lib");

    let lib_dir = env::var_os("MUJOCO_ORACLE_LIB_DIR").map_or(default_lib_dir, PathBuf::from);
    println!("cargo:rerun-if-changed={}", lib_dir.display());

    if cfg!(unix) && lib_dir.exists() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    }
}
