//! Conformance helpers and `divergences.tsv` registry parser/validator.

use std::collections::BTreeSet;

/// Embedded `divergences.tsv` registry text.
pub const DIVERGENCES_TSV: &str = include_str!("../divergences.tsv");

/// Classification of an intentional difference from the C MuJoCo 4.1+ oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DivergenceKind {
    /// C triggers UB, OOB access, null dereference, or infinite loop; Rust handles safely.
    Safety,
    /// C computes a provably incorrect mathematical value; Rust computes the exact physical value.
    WrongValue,
    /// Rust rejects malformed or ambiguous input that C silently accepts.
    Stricter,
    /// Rust accepts well-defined input where C fails spuriously.
    Lenient,
    /// Feature not yet implemented or intentionally unsupported.
    Limitation,
    /// Opt-in capability enabled only behind the `extensions` feature.
    Extension,
}

impl DivergenceKind {
    /// Parse a `kind` column value from `divergences.tsv`.
    ///
    /// # Errors
    /// Returns an error string if `s` is not one of the six recognized kinds.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "safety" => Ok(Self::Safety),
            "wrong-value" => Ok(Self::WrongValue),
            "stricter" => Ok(Self::Stricter),
            "lenient" => Ok(Self::Lenient),
            "limitation" => Ok(Self::Limitation),
            "extension" => Ok(Self::Extension),
            other => Err(format!("unknown divergence kind `{other}`")),
        }
    }
}

/// One validated entry from `divergences.tsv`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DivergenceEntry {
    /// Stable uppercase identifier (e.g. `D-FLUID-ELLIPSOID-DERIV`).
    pub id: String,
    /// Subsystem tag (e.g. `derivatives/fluid`).
    pub subsystem: String,
    /// Observed C oracle behavior.
    pub c_oracle_behavior: String,
    /// Pure-Rust behavior.
    pub rust_behavior: String,
    /// Divergence category.
    pub kind: DivergenceKind,
    /// Verification test path or planned phase anchor.
    pub verification_test: String,
}

/// Parse and validate `divergences.tsv` text.
///
/// # Errors
/// Returns a descriptive error string if the header row is missing/malformed, any row does not
/// have exactly 6 non-empty tab-separated columns, an ID is duplicated, or `kind` is invalid.
pub fn parse_divergences_tsv(tsv: &str) -> Result<Vec<DivergenceEntry>, String> {
    const EXPECTED_HEADER: &str =
        "ID\tsubsystem\tc_oracle_behavior\trust_behavior\tkind\tverification_test";

    let mut saw_header = false;
    let mut ids = BTreeSet::new();
    let mut entries = Vec::new();

    for (idx, raw_line) in tsv.lines().enumerate() {
        let lineno = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header {
            if raw_line != EXPECTED_HEADER {
                return Err(format!(
                    "line {lineno}: invalid TSV header (expected `{EXPECTED_HEADER}`, got `{raw_line}`)"
                ));
            }
            saw_header = true;
            continue;
        }

        let cols: Vec<&str> = raw_line.split('\t').collect();
        if cols.len() != 6 {
            return Err(format!(
                "line {lineno}: expected 6 tab-separated columns, found {}",
                cols.len()
            ));
        }
        for (col_idx, col) in cols.iter().enumerate() {
            if col.trim().is_empty() {
                return Err(format!("line {lineno}: column {} is empty", col_idx + 1));
            }
        }

        let id = cols[0];
        if !id.starts_with("D-") {
            return Err(format!("line {lineno}: ID `{id}` must start with `D-`"));
        }
        if !ids.insert(id.to_owned()) {
            return Err(format!("line {lineno}: duplicate divergence ID `{id}`"));
        }

        let kind =
            DivergenceKind::parse(cols[4]).map_err(|e| format!("line {lineno} (`{id}`): {e}"))?;

        entries.push(DivergenceEntry {
            id: id.to_owned(),
            subsystem: cols[1].to_owned(),
            c_oracle_behavior: cols[2].to_owned(),
            rust_behavior: cols[3].to_owned(),
            kind,
            verification_test: cols[5].to_owned(),
        });
    }

    if !saw_header {
        return Err("divergences.tsv contains no header row".to_owned());
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_divergences_registry_is_valid() {
        let entries = parse_divergences_tsv(DIVERGENCES_TSV)
            .expect("embedded divergences.tsv must parse cleanly");
        assert!(entries.len() >= 10);
    }

    #[test]
    fn rejects_duplicate_id_bad_kind_and_wrong_column_count() {
        let header = "ID\tsubsystem\tc_oracle_behavior\trust_behavior\tkind\tverification_test\n";

        let dup = format!("{header}D-ONE\tsub\tc\tr\tsafety\tt1\nD-ONE\tsub\tc\tr\tsafety\tt2\n");
        assert!(
            parse_divergences_tsv(&dup)
                .unwrap_err()
                .contains("duplicate divergence ID `D-ONE`")
        );

        let bad_kind = format!("{header}D-ONE\tsub\tc\tr\tunknown\tt1\n");
        assert!(
            parse_divergences_tsv(&bad_kind)
                .unwrap_err()
                .contains("unknown divergence kind `unknown`")
        );

        let short_row = format!("{header}D-ONE\tsub\tc\tr\tsafety\n");
        assert!(
            parse_divergences_tsv(&short_row)
                .unwrap_err()
                .contains("expected 6 tab-separated columns")
        );
    }
}
