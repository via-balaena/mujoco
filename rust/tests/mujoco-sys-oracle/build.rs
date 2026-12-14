//! Build script locating the in-tree C MuJoCo oracle library (`build/lib/libmujoco`).

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_c_oracle)");
    println!("cargo:rerun-if-env-changed=MUJOCO_ORACLE_LIB_DIR");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let default_lib_dir = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("repository root")
        .join("build/lib");

    let lib_dir = env::var_os("MUJOCO_ORACLE_LIB_DIR").map_or(default_lib_dir, PathBuf::from);

    let candidates = [
        lib_dir.join("libmujoco.dylib"),
        lib_dir.join("libmujoco.so"),
        lib_dir.join("mujoco.lib"),
        lib_dir.join("libmujoco.dll.a"),
    ];

    println!("cargo:rerun-if-changed={}", lib_dir.display());

    if candidates.iter().any(|p| p.exists()) {
        println!("cargo:rustc-cfg=has_c_oracle");
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        println!("cargo:rustc-link-lib=dylib=mujoco");
        if cfg!(unix) {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
        }
    }
}
