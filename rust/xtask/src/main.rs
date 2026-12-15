//! Workspace `xtask` CLI for upstream header/schema drift checks and sync diff reporting.

mod license;
mod sha256;
mod upstream;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use license::verify_workspace_licenses;
use upstream::{parse_manifest, verify_upstream_tree};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let subcmd = args.first().map_or("check-upstream", String::as_str);

    let rust_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("rust/ workspace root")
        .to_path_buf();
    let repo_root = rust_dir.parent().expect("repository root").to_path_buf();

    match subcmd {
        "check-upstream" => run_check_upstream(&repo_root, &rust_dir),
        "check-licenses" => run_check_licenses(&rust_dir),
        "upstream-diff" => run_upstream_diff(&repo_root, &rust_dir),
        "-h" | "--help" | "help" => {
            println!("usage: cargo run -p xtask -- <check-upstream|check-licenses|upstream-diff>");
            ExitCode::SUCCESS
        }
        other => {
            eprintln!(
                "error: unknown xtask command `{other}` (expected `check-upstream`, `check-licenses`, or `upstream-diff`)"
            );
            ExitCode::from(2)
        }
    }
}

fn run_check_licenses(rust_dir: &Path) -> ExitCode {
    match verify_workspace_licenses(rust_dir) {
        Ok(report) => {
            println!(
                "ok: pure Apache-2.0 workspace verified ({} crate manifests, {} Rust source files scanned)",
                report.verified_manifests, report.scanned_rust_files
            );
            ExitCode::SUCCESS
        }
        Err(findings) => {
            eprintln!(
                "FAILED: {} license/provenance finding(s) detected:",
                findings.len()
            );
            for finding in findings {
                eprintln!("  - {finding}");
            }
            ExitCode::from(1)
        }
    }
}

fn run_check_upstream(repo_root: &Path, rust_dir: &Path) -> ExitCode {
    let manifest_path = rust_dir.join("UPSTREAM_SYNC.toml");
    let text = match fs::read_to_string(&manifest_path) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("error: cannot read {}: {err}", manifest_path.display());
            return ExitCode::from(2);
        }
    };
    let manifest = match parse_manifest(&text) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("error: invalid {}: {err}", manifest_path.display());
            return ExitCode::from(2);
        }
    };

    match verify_upstream_tree(
        repo_root,
        &manifest,
        mujoco_types::MJ_VERSION_HEADER,
        mujoco_types::MJ_VERSION_STRING,
    ) {
        Ok(report) => {
            println!(
                "ok: upstream sync verified against {} ({}, {} tracked files)",
                &report.synced_commit[..12],
                manifest.mujoco_version_string,
                report.verified_files,
            );
            for (name, count) in &report.macro_entry_counts {
                println!("  {name:<28} {count:>3} entries");
            }
            ExitCode::SUCCESS
        }
        Err(findings) => {
            eprintln!(
                "FAILED: {} upstream drift finding(s) detected:",
                findings.len()
            );
            for finding in findings {
                eprintln!("  - {finding}");
            }
            ExitCode::from(1)
        }
    }
}

fn run_upstream_diff(repo_root: &Path, rust_dir: &Path) -> ExitCode {
    let manifest_path = rust_dir.join("UPSTREAM_SYNC.toml");
    let Ok(text) = fs::read_to_string(&manifest_path) else {
        eprintln!("error: cannot read {}", manifest_path.display());
        return ExitCode::from(2);
    };
    let manifest = match parse_manifest(&text) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("error: invalid {}: {err}", manifest_path.display());
            return ExitCode::from(2);
        }
    };

    // Check mirror invariant: `upstream/main..upstream-main` must equal 0 when `upstream/main` exists.
    if let Ok(out) = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-list", "--count", "upstream/main..upstream-main"])
        .output()
        && out.status.success()
    {
        let ahead = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if ahead != "0" {
            eprintln!(
                "FAILED: mirror invariant broken — `upstream-main` is {ahead} commit(s) ahead of `upstream/main`"
            );
            return ExitCode::from(1);
        }
        println!("mirror invariant: upstream/main..upstream-main = 0 (ok)");
    }

    let range = format!("{}..{}", manifest.synced_commit, manifest.mirror_branch);
    let log_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args([
            "log",
            "--oneline",
            &range,
            "--",
            "include/",
            "src/engine",
            "src/user",
            "src/xml",
            "src/batch",
        ])
        .output();

    match log_out {
        Ok(out) if out.status.success() => {
            let commits = String::from_utf8_lossy(&out.stdout);
            if commits.trim().is_empty() {
                println!("in sync: 0 unported upstream C/C++ commits in `{range}`");
            } else {
                println!("unported upstream C/C++ commits in `{range}`:");
                print!("{commits}");
            }
            ExitCode::SUCCESS
        }
        Ok(out) => {
            eprintln!(
                "error: git log failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
            ExitCode::from(2)
        }
        Err(err) => {
            eprintln!("error: failed to invoke git: {err}");
            ExitCode::from(2)
        }
    }
}
