//! Automated workspace license, `NOTICE`, and source-provenance verification gate.
//!
//! Ensures every crate in `rust/` stays strictly `Apache-2.0`, `rust/NOTICE` retains required
//! upstream attributions, and no third-party non-Apache-2.0 ports drift into `rust/crates/`.

use std::fs;
use std::path::{Path, PathBuf};

/// Summary report emitted when license and provenance verification succeeds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LicenseReport {
    /// Number of workspace crate `Cargo.toml` manifests verified as `Apache-2.0`.
    pub verified_manifests: usize,
    /// Number of `.rs` source files scanned under `rust/crates/`.
    pub scanned_rust_files: usize,
}

const REQUIRED_NOTICE_LINES: &[&str] = &[
    "Copyright 2021-2026 DeepMind Technologies Limited",
    "Copyright 2016 Svetoslav Kolev",
    "Not affiliated with or endorsed by Google DeepMind.",
    "Apache License, Version 2.0",
];

const FORBIDDEN_NOTICE_TOKENS: &[&str] = &["Qhull", "BSD-3-Clause", "COPYING.txt"];

const REQUIRED_SOURCE_HEADER_LINES: &[&str] = &[
    "// SPDX-License-Identifier: Apache-2.0",
    "// Not affiliated with or endorsed by Google DeepMind.",
];

const FORBIDDEN_SOURCE_TOKENS: &[&str] = &[
    "libqhull_r",
    "poly2_r.c",
    "user_r.h",
    "qsort.c",
    "heapsort.c",
    "tiny_obj_loader.h",
    "TriangleMeshDistance.h",
    "BSD-3-Clause",
    "Qhull AND",
    "OpenSim/",
];

/// Verify pure `Apache-2.0` licensing, `NOTICE` attributions, and source provenance under `rust_dir`.
///
/// # Errors
/// Returns a list of human-readable violation strings if any check fails.
pub fn verify_workspace_licenses(rust_dir: &Path) -> Result<LicenseReport, Vec<String>> {
    let mut findings: Vec<String> = Vec::new();

    // 1. Verify workspace root `Cargo.toml` declares `license = "Apache-2.0"`.
    let root_manifest = rust_dir.join("Cargo.toml");
    match fs::read_to_string(&root_manifest) {
        Ok(text) => {
            if !has_workspace_apache2(&text) {
                findings.push(format!(
                    "{} must declare `license = \"Apache-2.0\"` in [workspace.package]",
                    root_manifest.display()
                ));
            }
        }
        Err(err) => findings.push(format!("cannot read {}: {err}", root_manifest.display())),
    }

    // 2. Verify every member manifest under `crates/`, `tests/`, and `xtask/`.
    let mut manifests: Vec<PathBuf> = Vec::new();
    for group in ["crates", "tests"] {
        let dir = rust_dir.join(group);
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let candidate = entry.path().join("Cargo.toml");
                if candidate.is_file() {
                    manifests.push(candidate);
                }
            }
        }
    }
    let xtask_manifest = rust_dir.join("xtask/Cargo.toml");
    if xtask_manifest.is_file() {
        manifests.push(xtask_manifest);
    }
    manifests.sort();

    for path in &manifests {
        match fs::read_to_string(path) {
            Ok(text) => {
                if let Err(msg) = check_crate_manifest_license(&text) {
                    findings.push(format!("{}: {msg}", path.display()));
                }
            }
            Err(err) => findings.push(format!("cannot read {}: {err}", path.display())),
        }
    }

    // 3. Verify `rust/NOTICE` contents and per-crate packaging files (`LICENSE`, `NOTICE`, `README.md`)
    //    plus trademark hygiene on publishable crate names.
    let notice_path = rust_dir.join("NOTICE");
    let root_notice = fs::read_to_string(&notice_path)
        .inspect(|text| check_notice_text(text, &mut findings))
        .inspect_err(|err| findings.push(format!("cannot read {}: {err}", notice_path.display())))
        .ok();
    let root_license = rust_dir
        .parent()
        .and_then(|repo| fs::read_to_string(repo.join("LICENSE")).ok());
    check_publishable_crates(
        &rust_dir.join("crates"),
        root_license.as_deref(),
        root_notice.as_deref(),
        &mut findings,
    );

    // 4. Verify no `COPYING.txt` exists anywhere under `rust/crates/`, `rust/tests/`, or `rust/xtask/`.
    for sub in ["crates", "tests", "xtask"] {
        let base = rust_dir.join(sub);
        if base.is_dir() {
            let mut copyings = Vec::new();
            collect_matching_files(
                &base,
                &mut |p| p.file_name().is_some_and(|n| n == "COPYING.txt"),
                &mut copyings,
            );
            for path in copyings {
                findings.push(format!(
                    "unexpected non-Apache COPYING.txt file present: {}",
                    path.display()
                ));
            }
        }
    }

    // 5. Scan all `.rs` source files under `rust/crates/` for forbidden third-party port markers.
    let crates_dir = rust_dir.join("crates");
    let mut rs_files = Vec::new();
    if crates_dir.is_dir() {
        collect_matching_files(
            &crates_dir,
            &mut |p| p.extension().is_some_and(|ext| ext == "rs"),
            &mut rs_files,
        );
    }
    rs_files.sort();
    for path in &rs_files {
        match fs::read_to_string(path) {
            Ok(text) => {
                check_rust_source_header(path, &text, &mut findings);
                check_rust_source_provenance(path, &text, &mut findings);
            }
            Err(err) => findings.push(format!("cannot read {}: {err}", path.display())),
        }
    }

    if findings.is_empty() {
        Ok(LicenseReport {
            verified_manifests: manifests.len(),
            scanned_rust_files: rs_files.len(),
        })
    } else {
        Err(findings)
    }
}

fn has_workspace_apache2(manifest_text: &str) -> bool {
    let mut in_ws_pkg = false;
    for raw in manifest_text.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            in_ws_pkg = line == "[workspace.package]";
            continue;
        }
        if in_ws_pkg && line == r#"license = "Apache-2.0""# {
            return true;
        }
    }
    false
}

fn check_publishable_crates(
    crates_root: &Path,
    root_license: Option<&str>,
    root_notice: Option<&str>,
    findings: &mut Vec<String>,
) {
    let Ok(entries) = fs::read_dir(crates_root) else {
        return;
    };
    let mut crate_dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    crate_dirs.sort();
    for cdir in crate_dirs {
        let manifest_path = cdir.join("Cargo.toml");
        if let Ok(text) = fs::read_to_string(&manifest_path)
            && let Some(pkg_name) = extract_package_name(&text)
            && pkg_name.to_ascii_lowercase().contains("mujoco")
        {
            findings.push(format!(
                "{}: publishable package name `{pkg_name}` must not contain trademarked substring `mujoco`",
                manifest_path.display()
            ));
        }
        let lic_path = cdir.join("LICENSE");
        match fs::read_to_string(&lic_path) {
            Ok(text) => {
                if let Some(expected) = root_license
                    && text != expected
                {
                    findings.push(format!(
                        "{} differs from repository root LICENSE",
                        lic_path.display()
                    ));
                }
            }
            Err(err) => findings.push(format!(
                "missing crate LICENSE {}: {err}",
                lic_path.display()
            )),
        }
        let crate_notice_path = cdir.join("NOTICE");
        match fs::read_to_string(&crate_notice_path) {
            Ok(text) => {
                if let Some(expected) = root_notice
                    && text != expected
                {
                    findings.push(format!(
                        "{} differs from rust/NOTICE",
                        crate_notice_path.display()
                    ));
                }
            }
            Err(err) => findings.push(format!(
                "missing crate NOTICE {}: {err}",
                crate_notice_path.display()
            )),
        }
        let readme_path = cdir.join("README.md");
        match fs::read_to_string(&readme_path) {
            Ok(text) => {
                if !text.contains("Not affiliated with or endorsed by Google DeepMind.") {
                    findings.push(format!(
                        "{} missing required non-affiliation disclaimer",
                        readme_path.display()
                    ));
                }
            }
            Err(err) => findings.push(format!(
                "missing crate README.md {}: {err}",
                readme_path.display()
            )),
        }
    }
}

fn extract_package_name(manifest_text: &str) -> Option<&str> {
    let mut in_pkg = false;
    for raw in manifest_text.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            in_pkg = line == "[package]";
            continue;
        }
        if in_pkg && let Some(rest) = line.strip_prefix("name") {
            let rest = rest.trim_start();
            if let Some(val) = rest.strip_prefix('=') {
                let trimmed = val.trim().trim_matches('"');
                if !trimmed.is_empty() {
                    return Some(trimmed);
                }
            }
        }
    }
    None
}

fn check_crate_manifest_license(manifest_text: &str) -> Result<(), String> {
    let mut in_pkg = false;
    let mut saw_license = false;
    for raw in manifest_text.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            in_pkg = line == "[package]";
            continue;
        }
        if !in_pkg {
            continue;
        }
        if line == "license.workspace = true" || line == r#"license = "Apache-2.0""# {
            saw_license = true;
        } else if line.starts_with("license") {
            return Err(format!("non-Apache-2.0 license declaration: `{line}`"));
        }
    }
    if saw_license {
        Ok(())
    } else {
        Err("missing `license = \"Apache-2.0\"` or `license.workspace = true`".to_owned())
    }
}

fn check_notice_text(notice_text: &str, findings: &mut Vec<String>) {
    for &req in REQUIRED_NOTICE_LINES {
        if !notice_text.contains(req) {
            findings.push(format!("NOTICE missing required attribution line: `{req}`"));
        }
    }
    for &bad in FORBIDDEN_NOTICE_TOKENS {
        if notice_text.contains(bad) {
            findings.push(format!(
                "NOTICE still references removed non-Apache token `{bad}`"
            ));
        }
    }
}

fn check_rust_source_header(path: &Path, text: &str, findings: &mut Vec<String>) {
    let header: Vec<&str> = text.lines().take(12).collect();
    if !header.iter().any(|line| line.starts_with("// Copyright ")) {
        findings.push(format!(
            "{}: missing top-of-file `// Copyright ...` header",
            path.display()
        ));
    }
    for &req in REQUIRED_SOURCE_HEADER_LINES {
        if !header.contains(&req) {
            findings.push(format!(
                "{}: missing top-of-file header line `{req}`",
                path.display()
            ));
        }
    }
}

fn check_rust_source_provenance(path: &Path, text: &str, findings: &mut Vec<String>) {
    for (idx, line) in text.lines().enumerate() {
        for &tok in FORBIDDEN_SOURCE_TOKENS {
            if line.contains(tok) {
                findings.push(format!(
                    "{}:{}: forbidden third-party provenance marker `{tok}`",
                    path.display(),
                    idx + 1
                ));
            }
        }
    }
}

fn collect_matching_files(
    dir: &Path,
    pred: &mut impl FnMut(&Path) -> bool,
    out: &mut Vec<PathBuf>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            collect_matching_files(&path, pred, out);
        } else if pred(&path) {
            out.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_manifest_license_check_accepts_apache2_and_rejects_mixed() {
        assert!(check_crate_manifest_license("[package]\nlicense.workspace = true\n").is_ok());
        assert!(check_crate_manifest_license("[package]\nlicense = \"Apache-2.0\"\n").is_ok());
        assert!(
            check_crate_manifest_license(
                "[package]\nlicense = \"Qhull AND Apache-2.0 AND BSD-3-Clause\"\n"
            )
            .is_err()
        );
        assert!(check_crate_manifest_license("[package]\nname = \"missing\"\n").is_err());
    }

    #[test]
    fn notice_and_source_checks_catch_missing_attributions_and_forbidden_markers() {
        let mut findings = Vec::new();
        check_notice_text(
            "Copyright 2021-2026 DeepMind Technologies Limited\n\
             Copyright 2016 Svetoslav Kolev\n\
             Not affiliated with or endorsed by Google DeepMind.\n\
             Apache License, Version 2.0\n",
            &mut findings,
        );
        assert_eq!(findings, Vec::<String>::new());

        check_notice_text("Qhull BSD-3-Clause COPYING.txt", &mut findings);
        assert!(findings.len() >= 7);

        let mut src_findings = Vec::new();
        check_rust_source_provenance(
            Path::new("dummy.rs"),
            "// clean pure-Rust line\n// ported from libqhull_r and qsort.c\n",
            &mut src_findings,
        );
        assert_eq!(src_findings.len(), 2);

        let mut hdr_ok = Vec::new();
        check_rust_source_header(
            Path::new("ok.rs"),
            "// Copyright 2021-2026 DeepMind Technologies Limited\n\
             // Copyright 2026 Via Balaena\n\
             // SPDX-License-Identifier: Apache-2.0\n\
             //\n\
             // Ported to Rust and adapted from MuJoCo.\n\
             // Not affiliated with or endorsed by Google DeepMind.\n\n\
             //! Module docs.\n",
            &mut hdr_ok,
        );
        assert_eq!(hdr_ok, Vec::<String>::new());

        let mut hdr_missing = Vec::new();
        check_rust_source_header(
            Path::new("missing.rs"),
            "//! Module docs.\n",
            &mut hdr_missing,
        );
        assert_eq!(hdr_missing.len(), 3);
    }
}
