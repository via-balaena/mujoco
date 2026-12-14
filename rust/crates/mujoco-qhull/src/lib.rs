//! Isolated convex-hull and `mjCMesh::MakeGraph` graph-construction crate.
//!
//! Keeps Qhull's custom license (`COPYING.txt`) and BSD-3-Clause `qsort` isolated from the rest
//! of the pure `Apache-2.0` workspace, while offering an optional `pure-apache-hull` feature
//! path for consumers with strict `Apache-2.0`-only license policies.

/// Active hull backend selected at compile time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HullBackend {
    /// Int-for-int C Qhull facet-merge parity backend (`COPYING.txt`).
    QhullParity,
    /// Pure `Apache-2.0` Quickhull backend.
    PureApacheQuickhull,
}

/// Return the default hull backend configured by Cargo features.
pub const fn active_backend() -> HullBackend {
    if cfg!(feature = "pure-apache-hull") && !cfg!(feature = "qhull-parity") {
        HullBackend::PureApacheQuickhull
    } else {
        HullBackend::QhullParity
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_backend_matches_feature_selection() {
        let backend = active_backend();
        if cfg!(feature = "pure-apache-hull") && !cfg!(feature = "qhull-parity") {
            assert_eq!(backend, HullBackend::PureApacheQuickhull);
        } else {
            assert_eq!(backend, HullBackend::QhullParity);
        }
    }
}
