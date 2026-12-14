//! Upstream header, X-macro, and XML schema drift verification (`UPSTREAM_SYNC.toml`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::sha256::sha256_hex;

/// Required core upstream files that must always appear in `UPSTREAM_SYNC.toml`.
const REQUIRED_TRACKED_FILES: &[&str] = &[
    "include/mujoco/mjtype.h",
    "include/mujoco/mjmodel.h",
    "include/mujoco/mjdata.h",
    "include/mujoco/mjspec.h",
    "include/mujoco/mjxmacro.h",
    "include/mujoco/mjspecmacro.h",
    "include/mujoco/mjbatch.h",
    "include/mujoco/mjplugin.h",
    "include/mujoco/mujoco.h",
    "src/xml/mjcf.schema",
];

/// Authored-bitmask X-macro tables enforced by `include/mujoco/mjassert.h` (`<= 64` entries).
const BITMASK_BOUNDED_MACROS: &[(&str, &str)] = &[
    ("include/mujoco/mjxmacro.h", "MJOPTION_FIELDS"),
    ("include/mujoco/mjxmacro.h", "MJVISUAL_GLOBAL_FIELDS"),
    ("include/mujoco/mjxmacro.h", "MJVISUAL_QUALITY_FIELDS"),
    ("include/mujoco/mjxmacro.h", "MJVISUAL_HEADLIGHT_FIELDS"),
    ("include/mujoco/mjxmacro.h", "MJVISUAL_MAP_FIELDS"),
    ("include/mujoco/mjxmacro.h", "MJVISUAL_SCALE_FIELDS"),
    ("include/mujoco/mjxmacro.h", "MJVISUAL_RGBA_FIELDS"),
    ("include/mujoco/mjspecmacro.h", "MJSCOMPILER_FIELDS"),
];

/// Parsed contents of `rust/UPSTREAM_SYNC.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpstreamSyncManifest {
    /// Upstream GitHub repository (`owner/name`).
    pub upstream_repo: String,
    /// Upstream default branch (`main`).
    pub upstream_branch: String,
    /// Local fast-forward mirror branch (`upstream-main`).
    pub mirror_branch: String,
    /// 40-character hexadecimal commit SHA synced by `rust/`.
    pub synced_commit: String,
    /// Expected `#define mjVERSION_HEADER` integer (`4001001` for `4.1.1`).
    pub mujoco_version: i32,
    /// Expected semantic version string (`"4.1.1"`).
    pub mujoco_version_string: String,
    /// Map of repo-relative file path -> expected 64-hex SHA-256 digest.
    pub tracked_files: BTreeMap<String, String>,
}

/// Summary report returned by a clean [`verify_upstream_tree`] run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerificationReport {
    /// Synced commit SHA from `UPSTREAM_SYNC.toml`.
    pub synced_commit: String,
    /// Verified `mjVERSION_HEADER` value.
    pub mujoco_version: i32,
    /// Number of tracked upstream files whose SHA-256 digests matched.
    pub verified_files: usize,
    /// Parsed entry counts for key X-macro tables (`macro_name -> entry_count`).
    pub macro_entry_counts: BTreeMap<String, usize>,
}

/// Parse `UPSTREAM_SYNC.toml` text without external dependencies.
///
/// # Errors
/// Returns a descriptive error string if syntax or required keys are invalid.
pub fn parse_manifest(toml_text: &str) -> Result<UpstreamSyncManifest, String> {
    let mut section = "";
    let mut scalars: BTreeMap<String, String> = BTreeMap::new();
    let mut tracked_files: BTreeMap<String, String> = BTreeMap::new();

    for (idx, raw_line) in toml_text.lines().enumerate() {
        let lineno = idx + 1;
        let line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim();
            if section != "tracked_files" {
                return Err(format!("line {lineno}: unknown section [{section}]"));
            }
            continue;
        }
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            return Err(format!("line {lineno}: expected `key = value`"));
        };
        let key =
            unquote(raw_key.trim()).map_err(|e| format!("line {lineno}: invalid key: {e}"))?;
        let val = raw_val.trim();

        if section == "tracked_files" {
            let sha = unquote_required(val)
                .map_err(|e| format!("line {lineno}: invalid digest for `{key}`: {e}"))?;
            if sha.len() != 64
                || !sha
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            {
                return Err(format!(
                    "line {lineno}: digest for `{key}` must be 64 lowercase hex characters"
                ));
            }
            if tracked_files.insert(key.clone(), sha).is_some() {
                return Err(format!("line {lineno}: duplicate tracked file `{key}`"));
            }
        } else if scalars.insert(key.clone(), val.to_owned()).is_some() {
            return Err(format!("line {lineno}: duplicate key `{key}`"));
        }
    }

    let get_str = |k: &str| -> Result<String, String> {
        let raw = scalars
            .get(k)
            .ok_or_else(|| format!("missing required key `{k}`"))?;
        unquote_required(raw).map_err(|e| format!("key `{k}`: {e}"))
    };

    let upstream_repo = get_str("upstream_repo")?;
    let upstream_branch = get_str("upstream_branch")?;
    let mirror_branch = get_str("mirror_branch")?;
    let synced_commit = get_str("synced_commit")?;
    if synced_commit.len() != 40 || !synced_commit.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "`synced_commit` must be a 40-char hex SHA (got `{synced_commit}`)"
        ));
    }
    let version_raw = scalars
        .get("mujoco_version")
        .ok_or_else(|| "missing required key `mujoco_version`".to_owned())?;
    let mujoco_version: i32 = version_raw
        .parse()
        .map_err(|_| format!("`mujoco_version` must be an integer (got `{version_raw}`)"))?;
    let mujoco_version_string = get_str("mujoco_version_string")?;

    for &req in REQUIRED_TRACKED_FILES {
        if !tracked_files.contains_key(req) {
            return Err(format!(
                "missing required tracked file `{req}` in [tracked_files]"
            ));
        }
    }

    Ok(UpstreamSyncManifest {
        upstream_repo,
        upstream_branch,
        mirror_branch,
        synced_commit,
        mujoco_version,
        mujoco_version_string,
        tracked_files,
    })
}

/// Verify `manifest` and Rust crate version constants against the repository tree at `repo_root`.
///
/// # Errors
/// Returns an aggregated list of all detected drift findings if any digest, version macro, or
/// authored-bitmask bound fails.
pub fn verify_upstream_tree(
    repo_root: &Path,
    manifest: &UpstreamSyncManifest,
    rust_header_version: i32,
    rust_version_string: &str,
) -> Result<VerificationReport, Vec<String>> {
    let mut findings = Vec::new();

    if manifest.mujoco_version != rust_header_version {
        findings.push(format!(
            "Rust MJ_VERSION_HEADER ({rust_header_version}) != UPSTREAM_SYNC.toml mujoco_version ({})",
            manifest.mujoco_version
        ));
    }
    if manifest.mujoco_version_string != rust_version_string {
        findings.push(format!(
            "Rust MJ_VERSION_STRING ({rust_version_string:?}) != UPSTREAM_SYNC.toml mujoco_version_string ({:?})",
            manifest.mujoco_version_string
        ));
    }

    let mut file_contents: BTreeMap<String, String> = BTreeMap::new();
    for (rel_path, expected_sha) in &manifest.tracked_files {
        let full_path = repo_root.join(rel_path);
        match fs::read(&full_path) {
            Ok(bytes) => {
                let actual_sha = sha256_hex(&bytes);
                if &actual_sha != expected_sha {
                    findings.push(format!(
                        "DRIFT in `{rel_path}`: expected sha256 {expected_sha}, found {actual_sha}"
                    ));
                }
                if let Ok(text) = String::from_utf8(bytes) {
                    file_contents.insert(rel_path.clone(), text);
                }
            }
            Err(err) => {
                findings.push(format!("MISSING or unreadable `{rel_path}`: {err}"));
            }
        }
    }

    if let Some(mujoco_h) = file_contents.get("include/mujoco/mujoco.h") {
        match parse_mj_version_header(mujoco_h) {
            Ok(c_ver) => {
                if c_ver != manifest.mujoco_version {
                    findings.push(format!(
                        "`include/mujoco/mujoco.h` #define mjVERSION_HEADER is {c_ver}, expected {}",
                        manifest.mujoco_version
                    ));
                }
            }
            Err(err) => findings.push(format!("`include/mujoco/mujoco.h`: {err}")),
        }
    }

    let mut macro_entry_counts = BTreeMap::new();
    verify_xmacros(&file_contents, &mut macro_entry_counts, &mut findings);

    if findings.is_empty() {
        Ok(VerificationReport {
            synced_commit: manifest.synced_commit.clone(),
            mujoco_version: manifest.mujoco_version,
            verified_files: manifest.tracked_files.len(),
            macro_entry_counts,
        })
    } else {
        Err(findings)
    }
}

fn verify_xmacros(
    file_contents: &BTreeMap<String, String>,
    macro_entry_counts: &mut BTreeMap<String, usize>,
    findings: &mut Vec<String>,
) {
    for &(file_key, macro_name) in BITMASK_BOUNDED_MACROS {
        if let Some(text) = file_contents.get(file_key) {
            match count_xmacro_entries(text, macro_name) {
                Ok(count) => {
                    if count == 0 || count > 64 {
                        findings.push(format!(
                            "`{file_key}` macro `{macro_name}` has {count} entries (must be in 1..=64 for uint64_t authored bitmask)"
                        ));
                    }
                    macro_entry_counts.insert(macro_name.to_owned(), count);
                }
                Err(err) => findings.push(format!("`{file_key}`: {err}")),
            }
        }
    }

    for &(file_key, macro_name, expected_rust_count, rust_const_name) in &[
        (
            "include/mujoco/mjxmacro.h",
            "MJMODEL_SIZES",
            mujoco_types::MJMODEL_NSIZE,
            "MJMODEL_NSIZE",
        ),
        (
            "include/mujoco/mjxmacro.h",
            "MJMODEL_POINTERS",
            mujoco_types::MJMODEL_NPTR,
            "MJMODEL_NPTR",
        ),
        (
            "include/mujoco/mjxmacro.h",
            "MJDATA_POINTERS",
            mujoco_types::MJDATA_NPTR,
            "MJDATA_NPTR",
        ),
        (
            "include/mujoco/mjxmacro.h",
            "MJDATA_ARENA_POINTERS",
            mujoco_types::MJDATA_NARENA_PTR,
            "MJDATA_NARENA_PTR",
        ),
    ] {
        if let Some(text) = file_contents.get(file_key) {
            match count_xmacro_entries(text, macro_name) {
                Ok(count) => {
                    if count != expected_rust_count {
                        findings.push(format!(
                            "`{file_key}` macro `{macro_name}` has {count} entries, but `mujoco_types::{rust_const_name}` is {expected_rust_count}"
                        ));
                    }
                    macro_entry_counts.insert(macro_name.to_owned(), count);
                }
                Err(err) => findings.push(format!("`{file_key}`: {err}")),
            }
        }
    }

    for &(file_key, macro_name) in &[
        ("include/mujoco/mjxmacro.h", "MJMODEL_SIZES_LAYOUT"),
        ("include/mujoco/mjxmacro.h", "MJDATA_SCALAR"),
    ] {
        if let Some(text) = file_contents.get(file_key)
            && let Ok(count) = count_xmacro_entries(text, macro_name)
        {
            macro_entry_counts.insert(macro_name.to_owned(), count);
        }
    }
}

/// Extract `#define mjVERSION_HEADER <int>` from `mujoco.h`.
pub fn parse_mj_version_header(mujoco_h: &str) -> Result<i32, String> {
    for line in mujoco_h.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("#define") {
            let mut parts = rest.split_whitespace();
            if parts.next() == Some("mjVERSION_HEADER") {
                let val_tok = parts
                    .next()
                    .ok_or_else(|| "missing value after `#define mjVERSION_HEADER`".to_owned())?;
                return val_tok.parse::<i32>().map_err(|_| {
                    format!("invalid integer `{val_tok}` in `#define mjVERSION_HEADER`")
                });
            }
        }
    }
    Err("could not find `#define mjVERSION_HEADER`".to_owned())
}

/// Count `X(...)` / `XVEC(...)` / `XNV(...)` invocations inside a multi-line `#define <macro_name> \` block,
/// recursively expanding nested uppercase sub-macro identifiers (such as `MJMODEL_POINTERS_BODY`).
pub fn count_xmacro_entries(header_text: &str, macro_name: &str) -> Result<usize, String> {
    count_xmacro_entries_depth(header_text, macro_name, 0)
}

fn count_xmacro_entries_depth(
    header_text: &str,
    macro_name: &str,
    depth: usize,
) -> Result<usize, String> {
    if depth > 8 {
        return Err(format!(
            "xmacro recursion depth exceeded while expanding `{macro_name}`"
        ));
    }

    let mut in_macro = false;
    let mut count = 0_usize;

    for raw_line in header_text.lines() {
        let trimmed = raw_line.trim();
        if !in_macro {
            if let Some(rest) = trimmed.strip_prefix("#define") {
                let name = rest.split_whitespace().next().unwrap_or("");
                if name == macro_name {
                    in_macro = true;
                    if !trimmed.ends_with('\\') {
                        break;
                    }
                }
            }
            continue;
        }

        let body = trimmed.trim_end_matches('\\').trim();
        let head = body.split('(').next().unwrap_or("").trim();
        if matches!(head, "X" | "XVEC" | "XNV" | "XMJVEC") {
            count += 1;
        } else if !body.is_empty()
            && !body.contains('(')
            && body
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        {
            count += count_xmacro_entries_depth(header_text, body, depth + 1)?;
        }

        if !trimmed.ends_with('\\') {
            return Ok(count);
        }
    }

    if in_macro {
        Ok(count)
    } else {
        Err(format!("macro `{macro_name}` not found"))
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    for (idx, b) in line.bytes().enumerate() {
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if b == b'#' && !in_quotes {
            return &line[..idx];
        }
    }
    line
}

fn unquote_required(s: &str) -> Result<String, String> {
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        Ok(s[1..s.len() - 1].to_owned())
    } else {
        Err(format!("expected quoted string, got `{s}`"))
    }
}

fn unquote(s: &str) -> Result<String, String> {
    if s.starts_with('"') || s.ends_with('"') {
        unquote_required(s)
    } else if s.is_empty() {
        Err("empty key".to_owned())
    } else {
        Ok(s.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn workspace_repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rust/ dir")
            .parent()
            .expect("repo root")
            .to_path_buf()
    }

    fn load_live_manifest() -> UpstreamSyncManifest {
        let sync_path = workspace_repo_root().join("rust/UPSTREAM_SYNC.toml");
        let text = fs::read_to_string(&sync_path).expect("read UPSTREAM_SYNC.toml");
        parse_manifest(&text).expect("parse UPSTREAM_SYNC.toml")
    }

    #[test]
    fn live_upstream_sync_manifest_passes_against_4_1_1_tree() {
        let root = workspace_repo_root();
        let manifest = load_live_manifest();
        let report = verify_upstream_tree(
            &root,
            &manifest,
            mujoco_types::MJ_VERSION_HEADER,
            mujoco_types::MJ_VERSION_STRING,
        )
        .expect("clean 4.1.1 tree must pass upstream drift gate");

        assert_eq!(report.verified_files, 10);
        assert_eq!(report.mujoco_version, 4_001_001);
        assert_eq!(report.macro_entry_counts["MJMODEL_SIZES"], 100);
        assert_eq!(report.macro_entry_counts["MJMODEL_POINTERS"], 497);
        assert_eq!(report.macro_entry_counts["MJDATA_POINTERS"], 100);
        assert_eq!(report.macro_entry_counts["MJDATA_ARENA_POINTERS"], 79);
        assert!(report.macro_entry_counts["MJOPTION_FIELDS"] >= 30);
        assert!(report.macro_entry_counts["MJSCOMPILER_FIELDS"] >= 15);
    }

    #[test]
    fn planted_sha256_drift_fails_loudly() {
        let root = workspace_repo_root();
        let mut manifest = load_live_manifest();
        manifest.tracked_files.insert(
            "include/mujoco/mjmodel.h".to_owned(),
            "0000000000000000000000000000000000000000000000000000000000000000".to_owned(),
        );
        let errs = verify_upstream_tree(
            &root,
            &manifest,
            mujoco_types::MJ_VERSION_HEADER,
            mujoco_types::MJ_VERSION_STRING,
        )
        .expect_err("planted SHA-256 drift must fail verification");
        assert!(
            errs.iter()
                .any(|e| e.contains("DRIFT in `include/mujoco/mjmodel.h`")),
            "unexpected findings: {errs:?}"
        );
    }

    #[test]
    fn planted_version_drift_fails_loudly() {
        let root = workspace_repo_root();
        let manifest = load_live_manifest();
        let errs = verify_upstream_tree(&root, &manifest, 4_002_000, "4.2.0")
            .expect_err("planted version mismatch must fail verification");
        assert_eq!(
            errs.len(),
            2,
            "both int and string version drift must report: {errs:?}"
        );
    }

    #[test]
    fn planted_missing_file_and_bitmask_overflow_are_caught() {
        let root = workspace_repo_root();
        let mut manifest = load_live_manifest();
        manifest.tracked_files.insert(
            "include/mujoco/nonexistent_header.h".to_owned(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
        );
        let errs = verify_upstream_tree(
            &root,
            &manifest,
            mujoco_types::MJ_VERSION_HEADER,
            mujoco_types::MJ_VERSION_STRING,
        )
        .expect_err("missing tracked file must fail");
        assert!(
            errs.iter()
                .any(|e| e.contains("MISSING or unreadable `include/mujoco/nonexistent_header.h`"))
        );

        let mut synthetic = String::from("#define MJOPTION_FIELDS \\\n");
        for i in 0..65 {
            use core::fmt::Write as _;
            let term = if i < 64 { " \\" } else { "" };
            let _ = writeln!(synthetic, "  X(int, field_{i}, 1){term}");
        }
        assert_eq!(
            count_xmacro_entries(&synthetic, "MJOPTION_FIELDS").expect("count"),
            65
        );
    }
}
