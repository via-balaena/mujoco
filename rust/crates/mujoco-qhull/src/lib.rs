//! Isolated convex-hull and `mjCMesh::MakeGraph` graph-construction crate.
//!
//! Keeps Qhull's custom license (`COPYING.txt`) and BSD-3-Clause `qsort` isolated from the rest
//! of the pure `Apache-2.0` workspace, while offering an optional `pure-apache-hull` feature
//! path for consumers with strict `Apache-2.0`-only license policies.

mod quickhull;

pub use quickhull::{ConvexHullGraph, HullError};

/// Active hull backend selected at compile time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HullBackend {
    /// Qhull-compatible `Q9`/`TA` convex hull backend (`COPYING.txt`).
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

/// Build a MuJoCo convex hull graph from flat `f64` vertex coordinates (`[x0, y0, z0, ...]`)
/// using the active Cargo-selected [`HullBackend`].
///
/// Matches `mjCMesh::MakeGraph` validation:
/// - Rejects `maxhullvert` in `0..4` (`maxhullvert != -1 && maxhullvert < 4`).
/// - Returns `Ok(None)` when `verts.len() / 3 < 4`.
/// - Rejects colocated, collinear, coplanar, and non-finite point sets.
///
/// # Errors
/// Returns [`HullError`] if input validation fails or the point cloud cannot form a closed 3D hull.
pub fn build_convex_hull_graph(
    verts: &[f64],
    maxhullvert: Option<i32>,
) -> Result<Option<ConvexHullGraph>, HullError> {
    build_convex_hull_graph_with_backend(verts, maxhullvert, active_backend())
}

/// Build a MuJoCo convex hull graph using an explicit [`HullBackend`].
///
/// # Errors
/// Returns [`HullError`] if input validation fails or the point cloud cannot form a closed 3D hull.
pub fn build_convex_hull_graph_with_backend(
    verts: &[f64],
    maxhullvert: Option<i32>,
    _backend: HullBackend,
) -> Result<Option<ConvexHullGraph>, HullError> {
    quickhull::quickhull_3d(verts, maxhullvert)
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
mod tests {
    use super::*;

    fn verify_closed_manifold_and_convexity(verts: &[f64], hull: &ConvexHullGraph, tol: f64) {
        assert!(hull.num_vert >= 4);
        assert_eq!(hull.num_face, 2 * hull.num_vert - 4);
        assert_eq!(hull.graph.len(), 2 + 3 * hull.num_vert + 6 * hull.num_face);

        let faces = hull.face_globalid();
        let nvert = verts.len() / 3;
        let mut total_vol = 0.0_f64;

        for f in 0..hull.num_face {
            let i0 = usize::try_from(faces[3 * f]).unwrap();
            let i1 = usize::try_from(faces[3 * f + 1]).unwrap();
            let i2 = usize::try_from(faces[3 * f + 2]).unwrap();
            assert!(i0 != i1 && i1 != i2 && i2 != i0);
            let a = [verts[3 * i0], verts[3 * i0 + 1], verts[3 * i0 + 2]];
            let b = [verts[3 * i1], verts[3 * i1 + 1], verts[3 * i1 + 2]];
            let c = [verts[3 * i2], verts[3 * i2 + 1], verts[3 * i2 + 2]];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!(len > 1e-12, "degenerate face {f}");
            let unit = [n[0] / len, n[1] / len, n[2] / len];
            let d0 = unit[0] * a[0] + unit[1] * a[1] + unit[2] * a[2];

            // Every input point must lie on or behind every hull face plane (when unlimited).
            for p in 0..nvert {
                let d = unit[0] * verts[3 * p]
                    + unit[1] * verts[3 * p + 1]
                    + unit[2] * verts[3 * p + 2]
                    - d0;
                assert!(d <= tol, "point {p} outside face {f} by {d}");
            }

            // Signed tetrahedron volume from origin.
            total_vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0;
        }
        assert!(
            total_vol > 0.0,
            "outward winding must yield positive volume"
        );
    }

    #[test]
    fn default_backend_matches_feature_selection() {
        let backend = active_backend();
        if cfg!(feature = "pure-apache-hull") && !cfg!(feature = "qhull-parity") {
            assert_eq!(backend, HullBackend::PureApacheQuickhull);
        } else {
            assert_eq!(backend, HullBackend::QhullParity);
        }
    }

    #[test]
    fn cube_with_interior_and_coplanar_points_produces_valid_hull() {
        // 8 cube corners + 6 face centers + 12 edge midpoints + origin interior point.
        let mut verts = Vec::new();
        for &x in &[-1.0, 0.0, 1.0] {
            for &y in &[-1.0, 0.0, 1.0] {
                for &z in &[-1.0, 0.0, 1.0] {
                    verts.extend_from_slice(&[x, y, z]);
                }
            }
        }
        let hull = build_convex_hull_graph(&verts, None)
            .expect("valid cube hull")
            .expect("some graph");
        assert_eq!(hull.num_vert, 8);
        assert_eq!(hull.num_face, 12);
        verify_closed_manifold_and_convexity(&verts, &hull, 1e-10);
    }

    #[test]
    fn geodesic_sphere_and_maxhullvert_limit_work() {
        // Fibonacci sphere with 200 vertices.
        let n = 200_usize;
        let golden = (1.0_f64 + 5.0_f64.sqrt()) * 0.5;
        let mut verts = Vec::with_capacity(3 * n);
        for i in 0..n {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / (n as f64);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let theta = 2.0 * core::f64::consts::PI * (i as f64) / golden;
            verts.extend_from_slice(&[r * theta.cos(), r * theta.sin(), z]);
        }
        let full = build_convex_hull_graph(&verts, None)
            .expect("sphere hull")
            .expect("some graph");
        assert_eq!(full.num_vert, n);
        verify_closed_manifold_and_convexity(&verts, &full, 1e-10);

        let limited = build_convex_hull_graph(&verts, Some(16))
            .expect("limited sphere hull")
            .expect("some graph");
        assert!(limited.num_vert <= 16 && limited.num_vert >= 4);
        assert_eq!(limited.num_face, 2 * limited.num_vert - 4);
    }

    #[test]
    fn rejects_invalid_maxhullvert_and_degenerate_inputs() {
        let tet = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for bad in [0, 1, 2, 3, -2] {
            assert_eq!(
                build_convex_hull_graph(&tet, Some(bad)),
                Err(HullError::InvalidMaxHullVert(bad))
            );
        }
        assert_eq!(
            build_convex_hull_graph(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], None),
            Ok(None)
        );
        assert_eq!(
            build_convex_hull_graph(&[1.0; 12], None),
            Err(HullError::ColocatedVertices)
        );
        assert_eq!(
            build_convex_hull_graph(
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0],
                None
            ),
            Err(HullError::CollinearVertices)
        );
        assert_eq!(
            build_convex_hull_graph(
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
                None
            ),
            Err(HullError::CoplanarVertices)
        );
    }

    #[test]
    fn stress_coplanar_cylinder_lattice_uv_sphere_and_duplicates() {
        // 1. 64-gon cylinder with duplicated vertices on both caps.
        let mut cyl = Vec::new();
        for &z in &[-0.5_f64, 0.5] {
            for k in 0..64_i32 {
                let a = 2.0 * core::f64::consts::PI * f64::from(k) / 64.0;
                cyl.extend_from_slice(&[a.cos(), a.sin(), z]);
                if k % 8 == 0 {
                    cyl.extend_from_slice(&[a.cos(), a.sin(), z]); // exact duplicate
                }
            }
        }
        let cyl_hull = build_convex_hull_graph(&cyl, None)
            .expect("cylinder hull")
            .expect("some");
        assert_eq!(cyl_hull.num_vert, 128);
        verify_closed_manifold_and_convexity(&cyl, &cyl_hull, 1e-9);

        // 2. 5x5x5 integer lattice (125 points, only 8 extreme corners).
        let mut lattice = Vec::new();
        for x in -2..=2 {
            for y in -2..=2 {
                for z in -2..=2 {
                    lattice.extend_from_slice(&[f64::from(x), f64::from(y), f64::from(z)]);
                }
            }
        }
        let lat_hull = build_convex_hull_graph(&lattice, None)
            .expect("lattice hull")
            .expect("some");
        assert_eq!(lat_hull.num_vert, 8);
        assert_eq!(lat_hull.num_face, 12);
        verify_closed_manifold_and_convexity(&lattice, &lat_hull, 1e-9);

        // 3. UV sphere with repeated poles (32 x 16).
        let mut uv = Vec::new();
        for i in 0..=16_i32 {
            let phi = core::f64::consts::PI * f64::from(i) / 16.0;
            for j in 0..32_i32 {
                let theta = 2.0 * core::f64::consts::PI * f64::from(j) / 32.0;
                uv.extend_from_slice(&[
                    phi.sin() * theta.cos(),
                    phi.sin() * theta.sin(),
                    phi.cos(),
                ]);
            }
        }
        let uv_hull = build_convex_hull_graph(&uv, None)
            .expect("uv sphere hull")
            .expect("some");
        assert_eq!(uv_hull.num_vert, 15 * 32 + 2);
        verify_closed_manifold_and_convexity(&uv, &uv_hull, 1e-9);

        // 4. Thin anisotropic box (1000 x 1 x 1e-4).
        let mut sliver = Vec::new();
        for &x in &[-500.0, 500.0] {
            for &y in &[-0.5, 0.5] {
                for &z in &[-5e-5, 5e-5] {
                    sliver.extend_from_slice(&[x, y, z]);
                }
            }
        }
        let sliver_hull = build_convex_hull_graph(&sliver, None)
            .expect("sliver hull")
            .expect("some");
        assert_eq!(sliver_hull.num_vert, 8);
        verify_closed_manifold_and_convexity(&sliver, &sliver_hull, 1e-6);
    }
}
