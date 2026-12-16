// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Mesh bounding volume hierarchy (`mjCBoundingVolumeHierarchy`) and 4.1+ signed-distance-field
//! octree (`mjCOctree`) compilation (`src/user/user_objects.cc` port).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::collections::{BTreeSet, HashMap, VecDeque};

use mujoco_types::{Real, f64_to_real, real_to_f64};

/// Floating-point inflation / median tolerance matching `mjEPS` in `user_objects.cc`.
const MJ_EPS: f64 = 1e-14;
/// Octree vertex quantization / coincidence epsilon matching `Point::kEpsilon`.
const OCT_EPS: f64 = 1e-9;

/// Compiled mesh triangle BVH mirroring `mjCBoundingVolumeHierarchy`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshBvh {
    /// Number of BVH nodes.
    pub nbvh: usize,
    /// Per-node `[cx, cy, cz, hx, hy, hz]` AABBs (`6 * nbvh`).
    pub aabb: Vec<Real>,
    /// Per-node `[left, right]` child indices (`2 * nbvh`, `-1` for leaves).
    pub child: Vec<i32>,
    /// Per-node primitive/face index (`nbvh`, `-1` for internal nodes).
    pub nodeid: Vec<i32>,
    /// Per-node depth level (`nbvh`).
    pub depth: Vec<i32>,
}

#[derive(Clone, Copy, Debug)]
struct BvhElem {
    id: i32,
    lpos: [f64; 3],
    aamm: [f64; 6],
    orig_index: usize,
}

impl MeshBvh {
    /// Build a face BVH from mesh vertex positions `dvert` (`3 * nvert`), triangle indices `face`
    /// (`3 * nface`), and precomputed face centers `centers` (`3 * nface`).
    ///
    /// Uses a strict weak ordering (`f64::total_cmp` fallback with `orig_index` tie-break) so
    /// zero-area or degenerate triangles never trigger comparator UB (`D-MESH-SPLIT`).
    #[must_use]
    pub fn build_for_mesh(dvert: &[f64], face: &[i32], centers: &[f64]) -> Self {
        let nface = face.len() / 3;
        if nface == 0 {
            return Self::default();
        }

        let mut elems = Vec::with_capacity(nface);
        for f in 0..nface {
            let v0 = face[3 * f] as usize;
            let v1 = face[3 * f + 1] as usize;
            let v2 = face[3 * f + 2] as usize;
            let p0 = [dvert[3 * v0], dvert[3 * v0 + 1], dvert[3 * v0 + 2]];
            let p1 = [dvert[3 * v1], dvert[3 * v1 + 1], dvert[3 * v1 + 2]];
            let p2 = [dvert[3 * v2], dvert[3 * v2 + 1], dvert[3 * v2 + 2]];
            let mut aamm = [
                p0[0].min(p1[0]).min(p2[0]),
                p0[1].min(p1[1]).min(p2[1]),
                p0[2].min(p1[2]).min(p2[2]),
                p0[0].max(p1[0]).max(p2[0]),
                p0[1].max(p1[1]).max(p2[1]),
                p0[2].max(p1[2]).max(p2[2]),
            ];
            for axis in 0..3 {
                if (aamm[axis] - aamm[axis + 3]).abs() < MJ_EPS {
                    aamm[axis] -= MJ_EPS;
                    aamm[axis + 3] += MJ_EPS;
                }
            }
            let lpos = [centers[3 * f], centers[3 * f + 1], centers[3 * f + 2]];
            elems.push(BvhElem {
                id: f as i32,
                lpos,
                aamm,
                orig_index: f,
            });
        }

        let mut bvh = Self {
            nbvh: 0,
            aabb: Vec::with_capacity(6 * (2 * nface)),
            child: Vec::with_capacity(2 * (2 * nface)),
            nodeid: Vec::with_capacity(2 * nface),
            depth: Vec::with_capacity(2 * nface),
        };
        bvh.build_recursive(&mut elems, 0);
        bvh
    }

    fn build_recursive(&mut self, elems: &mut [BvhElem], lev: i32) -> i32 {
        let mut aamm = [
            f64::INFINITY,
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for e in elems.iter() {
            for k in 0..3 {
                aamm[k] = aamm[k].min(e.aamm[k]);
                aamm[k + 3] = aamm[k + 3].max(e.aamm[k + 3]);
            }
        }
        for k in 0..3 {
            if (aamm[k] - aamm[k + 3]).abs() < MJ_EPS {
                aamm[k] -= MJ_EPS;
                aamm[k + 3] += MJ_EPS;
            }
        }

        let index = self.nbvh;
        self.nbvh += 1;
        self.child.push(-1);
        self.child.push(-1);
        self.nodeid.push(-1);
        self.depth.push(lev);
        self.aabb.push(f64_to_real(0.5 * (aamm[3] + aamm[0])));
        self.aabb.push(f64_to_real(0.5 * (aamm[4] + aamm[1])));
        self.aabb.push(f64_to_real(0.5 * (aamm[5] + aamm[2])));
        self.aabb.push(f64_to_real(0.5 * (aamm[3] - aamm[0])));
        self.aabb.push(f64_to_real(0.5 * (aamm[4] - aamm[1])));
        self.aabb.push(f64_to_real(0.5 * (aamm[5] - aamm[2])));

        if elems.len() == 1 {
            self.nodeid[index] = elems[0].id;
            return index as i32;
        }

        let edges = [aamm[3] - aamm[0], aamm[4] - aamm[1], aamm[5] - aamm[2]];
        let mut axis = 0_usize;
        if edges[1] >= edges[0] + MJ_EPS {
            axis = 1;
        }
        if edges[2] >= edges[axis] + MJ_EPS {
            axis = 2;
        }

        let mid = elems.len() / 2;
        elems.select_nth_unstable_by(mid, |a, b| {
            let da = a.lpos[axis];
            let db = b.lpos[axis];
            if da.is_finite() && db.is_finite() {
                if (da - db).abs() > MJ_EPS {
                    da.total_cmp(&db)
                } else {
                    a.orig_index.cmp(&b.orig_index)
                }
            } else {
                da.total_cmp(&db)
                    .then_with(|| a.orig_index.cmp(&b.orig_index))
            }
        });

        let (left_slice, right_slice) = elems.split_at_mut(mid);
        let left_child = self.build_recursive(left_slice, lev + 1);
        let right_child = self.build_recursive(right_slice, lev + 1);
        self.child[2 * index] = left_child;
        self.child[2 * index + 1] = right_child;
        index as i32
    }

    /// Query exact signed distance from `point` to the triangulated mesh using angle-weighted
    /// vertex and edge pseudonormals (`mjCBoundingVolumeHierarchy::QuerySignedDistance`).
    #[must_use]
    pub fn query_signed_distance(
        &self,
        point: [f64; 3],
        dvert: &[f64],
        face: &[i32],
        normals: &MeshPseudonormals,
    ) -> f64 {
        if self.nbvh == 0 {
            return 0.0;
        }
        let mut best_dist_sq = 1e20_f64;
        let mut best_face: i32 = -1;
        let mut best_u = 0.0_f64;
        let mut best_v = 0.0_f64;
        let mut best_feature = TriFeature::Interior;

        self.query_closest_bvh(
            0,
            point,
            dvert,
            face,
            &mut best_dist_sq,
            &mut best_face,
            &mut best_u,
            &mut best_v,
            &mut best_feature,
        );
        let dist = best_dist_sq.sqrt();
        let mut sign = 1.0_f64;
        if best_face >= 0 {
            let fi = best_face as usize;
            let i0 = face[3 * fi] as usize;
            let i1 = face[3 * fi + 1] as usize;
            let i2 = face[3 * fi + 2] as usize;
            let v0 = [dvert[3 * i0], dvert[3 * i0 + 1], dvert[3 * i0 + 2]];
            let v1 = [dvert[3 * i1], dvert[3 * i1 + 1], dvert[3 * i1 + 2]];
            let v2 = [dvert[3 * i2], dvert[3 * i2 + 1], dvert[3 * i2 + 2]];

            let nrm = match best_feature {
                TriFeature::Corner0 => [
                    normals.vertex[3 * i0],
                    normals.vertex[3 * i0 + 1],
                    normals.vertex[3 * i0 + 2],
                ],
                TriFeature::Corner1 => [
                    normals.vertex[3 * i1],
                    normals.vertex[3 * i1 + 1],
                    normals.vertex[3 * i1 + 2],
                ],
                TriFeature::Corner2 => [
                    normals.vertex[3 * i2],
                    normals.vertex[3 * i2 + 1],
                    normals.vertex[3 * i2 + 2],
                ],
                TriFeature::Side01 => {
                    let e = normals.side[3 * fi];
                    [
                        normals.edge[3 * e],
                        normals.edge[3 * e + 1],
                        normals.edge[3 * e + 2],
                    ]
                }
                TriFeature::Side12 => {
                    let e = normals.side[3 * fi + 1];
                    [
                        normals.edge[3 * e],
                        normals.edge[3 * e + 1],
                        normals.edge[3 * e + 2],
                    ]
                }
                TriFeature::Side20 => {
                    let e = normals.side[3 * fi + 2];
                    [
                        normals.edge[3 * e],
                        normals.edge[3 * e + 1],
                        normals.edge[3 * e + 2],
                    ]
                }
                TriFeature::Interior => {
                    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
                    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
                    cross3(e1, e2)
                }
            };

            let closest = [
                v0[0] + best_u * (v1[0] - v0[0]) + best_v * (v2[0] - v0[0]),
                v0[1] + best_u * (v1[1] - v0[1]) + best_v * (v2[1] - v0[1]),
                v0[2] + best_u * (v1[2] - v0[2]) + best_v * (v2[2] - v0[2]),
            ];
            let uvec = [
                point[0] - closest[0],
                point[1] - closest[1],
                point[2] - closest[2],
            ];
            sign = if dot3(uvec, nrm) >= 0.0 { 1.0 } else { -1.0 };
        }
        sign * dist
    }

    #[allow(clippy::too_many_arguments)]
    fn query_closest_bvh(
        &self,
        node_idx: usize,
        p: [f64; 3],
        dvert: &[f64],
        face: &[i32],
        best_dist_sq: &mut f64,
        best_face: &mut i32,
        best_u: &mut f64,
        best_v: &mut f64,
        best_feature: &mut TriFeature,
    ) {
        let base = 6 * node_idx;
        let mut d2 = 0.0_f64;
        for i in 0..3 {
            let c = real_to_f64(self.aabb[base + i]);
            let h = real_to_f64(self.aabb[base + 3 + i]);
            let lo = c - h;
            let hi = c + h;
            if p[i] < lo {
                d2 += (lo - p[i]) * (lo - p[i]);
            } else if p[i] > hi {
                d2 += (p[i] - hi) * (p[i] - hi);
            }
        }
        if d2 >= *best_dist_sq {
            return;
        }

        let left = self.child[2 * node_idx];
        let right = self.child[2 * node_idx + 1];
        if left == -1 && right == -1 {
            let fi = self.nodeid[node_idx];
            if fi >= 0 {
                let fu = fi as usize;
                let i0 = face[3 * fu] as usize;
                let i1 = face[3 * fu + 1] as usize;
                let i2 = face[3 * fu + 2] as usize;
                let v0 = [dvert[3 * i0], dvert[3 * i0 + 1], dvert[3 * i0 + 2]];
                let v1 = [dvert[3 * i1], dvert[3 * i1 + 1], dvert[3 * i1 + 2]];
                let v2 = [dvert[3 * i2], dvert[3 * i2 + 1], dvert[3 * i2 + 2]];
                let (dist_sq, u, v, feat) = point_tri_dist_sq_with_uv(p, v0, v1, v2);
                if dist_sq < *best_dist_sq {
                    *best_dist_sq = dist_sq;
                    *best_face = fi;
                    *best_u = u;
                    *best_v = v;
                    *best_feature = feat;
                }
            }
            return;
        }
        if left >= 0 {
            self.query_closest_bvh(
                left as usize,
                p,
                dvert,
                face,
                best_dist_sq,
                best_face,
                best_u,
                best_v,
                best_feature,
            );
        }
        if right >= 0 {
            self.query_closest_bvh(
                right as usize,
                p,
                dvert,
                face,
                best_dist_sq,
                best_face,
                best_u,
                best_v,
                best_feature,
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TriFeature {
    Corner0,
    Corner1,
    Corner2,
    Side01,
    Side12,
    Side20,
    Interior,
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn point_tri_dist_sq_with_uv(
    p: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
) -> (f64, f64, f64, TriFeature) {
    let ab = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let ac = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let ap = [p[0] - v0[0], p[1] - v0[1], p[2] - v0[2]];

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (dot3(ap, ap), 0.0, 0.0, TriFeature::Corner0);
    }

    let bp = [p[0] - v1[0], p[1] - v1[1], p[2] - v1[2]];
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (dot3(bp, bp), 1.0, 0.0, TriFeature::Corner1);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let u = d1 / (d1 - d3);
        let c = [v0[0] + u * ab[0], v0[1] + u * ab[1], v0[2] + u * ab[2]];
        let diff = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        return (dot3(diff, diff), u, 0.0, TriFeature::Side01);
    }

    let cp = [p[0] - v2[0], p[1] - v2[1], p[2] - v2[2]];
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (dot3(cp, cp), 0.0, 1.0, TriFeature::Corner2);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let v = d2 / (d2 - d6);
        let c = [v0[0] + v * ac[0], v0[1] + v * ac[1], v0[2] + v * ac[2]];
        let diff = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        return (dot3(diff, diff), 0.0, v, TriFeature::Side20);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]];
        let c = [v1[0] + w * bc[0], v1[1] + w * bc[1], v1[2] + w * bc[2]];
        let diff = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        return (dot3(diff, diff), 1.0 - w, w, TriFeature::Side12);
    }

    let denom = 1.0 / (va + vb + vc);
    let u = vb * denom;
    let v = vc * denom;
    let c = [
        v0[0] + u * ab[0] + v * ac[0],
        v0[1] + u * ab[1] + v * ac[1],
        v0[2] + u * ab[2] + v * ac[2],
    ];
    let diff = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    (dot3(diff, diff), u, v, TriFeature::Interior)
}

/// Angle-weighted vertex and edge pseudonormals for robust signed distance queries
/// (`MeshPseudonormals` in `user_objects.cc`).
#[derive(Clone, Debug)]
pub struct MeshPseudonormals {
    /// Angle-weighted vertex pseudonormals (`3 * nvert`).
    pub vertex: Vec<f64>,
    /// Equally-weighted incident-face edge pseudonormals (`3 * nedge`).
    pub edge: Vec<f64>,
    /// Per-face-side index into [`Self::edge`] (`3 * nface`).
    pub side: Vec<usize>,
}

impl MeshPseudonormals {
    /// Compute vertex and edge pseudonormals for triangle mesh `(dvert, face)`.
    #[must_use]
    pub fn build(dvert: &[f64], face: &[i32]) -> Self {
        let nvert = dvert.len() / 3;
        let nface = face.len() / 3;
        let mut vertex = vec![0.0_f64; 3 * nvert];
        let mut edge: Vec<f64> = Vec::new();
        let mut side = vec![0_usize; 3 * nface];
        let mut edge_index: HashMap<u64, usize> = HashMap::with_capacity(3 * nface);

        for f in 0..nface {
            let v = [
                face[3 * f] as usize,
                face[3 * f + 1] as usize,
                face[3 * f + 2] as usize,
            ];
            let p = [
                [dvert[3 * v[0]], dvert[3 * v[0] + 1], dvert[3 * v[0] + 2]],
                [dvert[3 * v[1]], dvert[3 * v[1] + 1], dvert[3 * v[1] + 2]],
                [dvert[3 * v[2]], dvert[3 * v[2] + 1], dvert[3 * v[2] + 2]],
            ];
            let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
            let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
            let nrm = cross3(e1, e2);
            let len = dot3(nrm, nrm).sqrt();

            for k in 0..3 {
                let a_id = v[k];
                let b_id = v[(k + 1) % 3];
                let (lo, hi) = if a_id < b_id {
                    (a_id, b_id)
                } else {
                    (b_id, a_id)
                };
                let key = ((lo as u64) << 32) | (hi as u64);
                let next_e = edge.len() / 3;
                let eidx = *edge_index.entry(key).or_insert_with(|| {
                    edge.extend_from_slice(&[0.0, 0.0, 0.0]);
                    next_e
                });
                side[3 * f + k] = eidx;
                if len == 0.0 {
                    continue;
                }

                let next = p[(k + 1) % 3];
                let prev = p[(k + 2) % 3];
                let a = [next[0] - p[k][0], next[1] - p[k][1], next[2] - p[k][2]];
                let b = [prev[0] - p[k][0], prev[1] - p[k][1], prev[2] - p[k][2]];
                let weight = len.atan2(dot3(a, b));
                for i in 0..3 {
                    vertex[3 * v[k] + i] += weight * nrm[i] / len;
                    edge[3 * eidx + i] += nrm[i] / len;
                }
            }
        }

        Self { vertex, edge, side }
    }
}

// ------------------------------ 4.1 SDF Octree (`mjCOctree`) ------------------------------

/// Compiled mesh SDF octree mirroring `mjCOctree` (`src/user/user_objects.cc`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshOctree {
    /// Number of octree nodes (`noct`).
    pub noct: usize,
    /// Per-node `[cx, cy, cz, hx, hy, hz]` AABBs (`6 * noct`).
    pub aabb: Vec<Real>,
    /// Per-node 8 child node indices (`8 * noct`, `-1` for leaves).
    pub child: Vec<i32>,
    /// Per-node depth level (`noct`).
    pub depth: Vec<i32>,
    /// Per-node 8 trilinear corner SDF coefficients (`8 * noct`).
    pub coeff: Vec<Real>,
}

#[derive(Clone, Debug)]
struct OctNode {
    aamm: [f64; 6],
    child: [i32; 8],
    vertid: [usize; 8],
    coeff: [f64; 8],
    level: i32,
    parent_index: i32,
    child_slot: usize,
}

impl Default for OctNode {
    fn default() -> Self {
        Self {
            aamm: [0.0; 6],
            child: [-1; 8],
            vertid: [0; 8],
            coeff: [0.0; 8],
            level: 0,
            parent_index: -1,
            child_slot: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct QuantizedPoint([i64; 3]);

impl QuantizedPoint {
    fn from_point(p: [f64; 3]) -> Self {
        Self([
            (p[0] / OCT_EPS).round() as i64,
            (p[1] / OCT_EPS).round() as i64,
            (p[2] / OCT_EPS).round() as i64,
        ])
    }
}

fn box_triangle(tri: [[f64; 3]; 3], aamm: [f64; 6]) -> bool {
    for i in 0..3 {
        if tri[0][i] < aamm[i] && tri[1][i] < aamm[i] && tri[2][i] < aamm[i] {
            return false;
        }
        if tri[0][i] > aamm[i + 3] && tri[1][i] > aamm[i + 3] && tri[2][i] > aamm[i + 3] {
            return false;
        }
    }

    let mut e = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            e[i][j] = tri[(i + 1) % 3][j] - tri[i][j];
        }
    }
    let n = cross3(e[0], e[1]);
    let size = [aamm[3] - aamm[0], aamm[4] - aamm[1], aamm[5] - aamm[2]];
    let c = [
        if n[0] > 0.0 { size[0] } else { 0.0 },
        if n[1] > 0.0 { size[1] } else { 0.0 },
        if n[2] > 0.0 { size[2] } else { 0.0 },
    ];
    let c1 = [c[0] - tri[0][0], c[1] - tri[0][1], c[2] - tri[0][2]];
    let c2 = [
        size[0] - c[0] - tri[0][0],
        size[1] - c[1] - tri[0][1],
        size[2] - c[2] - tri[0][2],
    ];
    let aamm_lo = [aamm[0], aamm[1], aamm[2]];
    if (dot3(n, aamm_lo) + dot3(n, c1)) * (dot3(n, aamm_lo) + dot3(n, c2)) > 0.0 {
        return false;
    }

    for a in 0..3 {
        let b = (a + 1) % 3;
        let cc = (a + 2) % 3;
        let sign = if n[a] >= 0.0 { 1.0 } else { -1.0 };
        for i in 0..3 {
            let ne = [-e[i][cc] * sign, e[i][b] * sign];
            let vi = [tri[i][b], tri[i][cc]];
            let d = -(ne[0] * vi[0] + ne[1] * vi[1])
                + (size[b] * ne[0]).max(0.0)
                + (size[cc] * ne[1]).max(0.0);
            if ne[0] * aamm[b] + ne[1] * aamm[cc] + d < 0.0 {
                return false;
            }
        }
    }
    true
}

impl MeshOctree {
    /// Build a 2:1-balanced SDF octree for mesh `(dvert, face, aamm)` using its compiled
    /// [`MeshBvh`], matching `mjCOctree::CreateOctree` + `ComputeSdfCoeffs`.
    #[must_use]
    pub fn build_for_mesh(
        dvert: &[f64],
        face: &[i32],
        aamm: [f64; 6],
        bvh: &MeshBvh,
        max_depth: i32,
        smoothing_iterations: usize,
    ) -> Self {
        let nface = face.len() / 3;
        if nface == 0 || bvh.nbvh == 0 {
            return Self::default();
        }

        let cx = 0.5 * (aamm[0] + aamm[3]);
        let cy = 0.5 * (aamm[1] + aamm[4]);
        let cz = 0.5 * (aamm[2] + aamm[5]);
        let hx = 0.5 * (aamm[3] - aamm[0]);
        let hy = 0.5 * (aamm[4] - aamm[1]);
        let hz = 0.5 * (aamm[5] - aamm[2]);
        let root_box = [
            cx - 1.1 * hx,
            cy - 1.1 * hy,
            cz - 1.1 * hz,
            cx + 1.1 * hx,
            cy + 1.1 * hy,
            cz + 1.1 * hz,
        ];

        let mut tris: Vec<[[f64; 3]; 3]> = Vec::with_capacity(nface);
        for f in 0..nface {
            let i0 = face[3 * f] as usize;
            let i1 = face[3 * f + 1] as usize;
            let i2 = face[3 * f + 2] as usize;
            tris.push([
                [dvert[3 * i0], dvert[3 * i0 + 1], dvert[3 * i0 + 2]],
                [dvert[3 * i1], dvert[3 * i1 + 1], dvert[3 * i1 + 2]],
                [dvert[3 * i2], dvert[3 * i2 + 1], dvert[3 * i2 + 2]],
            ]);
        }

        let mut nodes: Vec<OctNode> = Vec::new();
        let mut verts: Vec<[f64; 3]> = Vec::new();
        let mut vert_map: HashMap<QuantizedPoint, usize> = HashMap::new();

        let register_node_verts =
            |node: &mut OctNode,
             verts: &mut Vec<[f64; 3]>,
             vert_map: &mut HashMap<QuantizedPoint, usize>| {
                for i in 0..8 {
                    let p = [
                        if (i & 1) != 0 {
                            node.aamm[3]
                        } else {
                            node.aamm[0]
                        },
                        if (i & 2) != 0 {
                            node.aamm[4]
                        } else {
                            node.aamm[1]
                        },
                        if (i & 4) != 0 {
                            node.aamm[5]
                        } else {
                            node.aamm[2]
                        },
                    ];
                    let key = QuantizedPoint::from_point(p);
                    let vid = *vert_map.entry(key).or_insert_with(|| {
                        let id = verts.len();
                        verts.push(p);
                        id
                    });
                    node.vertid[i] = vid;
                    node.child[i] = -1;
                }
            };

        let mut root = OctNode {
            aamm: root_box,
            level: 0,
            parent_index: -1,
            child_slot: 0,
            ..OctNode::default()
        };
        register_node_verts(&mut root, &mut verts, &mut vert_map);
        nodes.push(root);

        let mut queue: VecDeque<(usize, i32, Vec<usize>)> = VecDeque::new();
        queue.push_back((0, 0, (0..nface).collect()));

        while let Some((node_idx, lev, elem_ids)) = queue.pop_front() {
            let box_cur = nodes[node_idx].aamm;
            let colliding: Vec<usize> = elem_ids
                .into_iter()
                .filter(|&ti| box_triangle(tris[ti], box_cur))
                .collect();
            if colliding.is_empty() || lev >= max_depth {
                continue;
            }
            for slot in 0..8 {
                let child_idx = nodes.len();
                nodes[node_idx].child[slot] = child_idx as i32;
                let pa = nodes[node_idx].aamm;
                let aamm_c = [
                    if (slot & 1) != 0 {
                        0.5 * (pa[3] + pa[0])
                    } else {
                        pa[0]
                    },
                    if (slot & 2) != 0 {
                        0.5 * (pa[4] + pa[1])
                    } else {
                        pa[1]
                    },
                    if (slot & 4) != 0 {
                        0.5 * (pa[5] + pa[2])
                    } else {
                        pa[2]
                    },
                    if (slot & 1) != 0 {
                        pa[3]
                    } else {
                        0.5 * (pa[0] + pa[3])
                    },
                    if (slot & 2) != 0 {
                        pa[4]
                    } else {
                        0.5 * (pa[1] + pa[4])
                    },
                    if (slot & 4) != 0 {
                        pa[5]
                    } else {
                        0.5 * (pa[2] + pa[5])
                    },
                ];
                let mut child = OctNode {
                    aamm: aamm_c,
                    level: lev + 1,
                    parent_index: node_idx as i32,
                    child_slot: slot,
                    ..OctNode::default()
                };
                register_node_verts(&mut child, &mut verts, &mut vert_map);
                nodes.push(child);
                queue.push_back((child_idx, lev + 1, colliding.clone()));
            }
        }

        // Balance octree so adjacent leaves differ by at most 1 level (`BalanceOctree`).
        loop {
            let mut to_subdivide = Vec::new();
            let nnode = nodes.len();
            for leaf_idx in 0..nnode {
                if nodes[leaf_idx].child[0] != -1 {
                    continue;
                }
                for dir in 0..6 {
                    let nb = find_neighbor(&nodes, leaf_idx, dir);
                    if nb < 0 {
                        continue;
                    }
                    let nb_u = nb as usize;
                    if nodes[nb_u].level > nodes[leaf_idx].level + 1 {
                        to_subdivide.push(leaf_idx);
                    }
                    if nodes[leaf_idx].level > nodes[nb_u].level + 1 {
                        to_subdivide.push(nb_u);
                    }
                }
            }
            if to_subdivide.is_empty() {
                break;
            }
            for node_idx in to_subdivide {
                if nodes[node_idx].child[0] != -1 {
                    continue;
                }
                let lev = nodes[node_idx].level;
                let pa = nodes[node_idx].aamm;
                for slot in 0..8 {
                    let child_idx = nodes.len();
                    nodes[node_idx].child[slot] = child_idx as i32;
                    let aamm_c = [
                        if (slot & 1) != 0 {
                            0.5 * (pa[3] + pa[0])
                        } else {
                            pa[0]
                        },
                        if (slot & 2) != 0 {
                            0.5 * (pa[4] + pa[1])
                        } else {
                            pa[1]
                        },
                        if (slot & 4) != 0 {
                            0.5 * (pa[5] + pa[2])
                        } else {
                            pa[2]
                        },
                        if (slot & 1) != 0 {
                            pa[3]
                        } else {
                            0.5 * (pa[0] + pa[3])
                        },
                        if (slot & 2) != 0 {
                            pa[4]
                        } else {
                            0.5 * (pa[1] + pa[4])
                        },
                        if (slot & 4) != 0 {
                            pa[5]
                        } else {
                            0.5 * (pa[2] + pa[5])
                        },
                    ];
                    let mut child = OctNode {
                        aamm: aamm_c,
                        level: lev + 1,
                        parent_index: node_idx as i32,
                        child_slot: slot,
                        ..OctNode::default()
                    };
                    register_node_verts(&mut child, &mut verts, &mut vert_map);
                    nodes.push(child);
                }
            }
        }

        // Mark hanging vertices (`MarkHangingNodes`).
        let mut hang: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
        for leaf_idx in 0..nodes.len() {
            if nodes[leaf_idx].child[0] != -1 {
                continue;
            }
            for dir in 0..6 {
                let nb = find_neighbor(&nodes, leaf_idx, dir);
                if nb < 0 || nodes[nb as usize].level >= nodes[leaf_idx].level {
                    continue;
                }
                let nb_u = nb as usize;
                let dim = dir / 2;
                let side = dir % 2;
                let d1 = (dim + 1) % 3;
                let d2 = (dim + 2) % 3;

                for i in 0..4 {
                    let v_idx = (side << dim) | ((i & 1) << d1) | (((i >> 1) & 1) << d2);
                    let hv_id = nodes[leaf_idx].vertid[v_idx];
                    if !hang[hv_id].is_empty() {
                        continue;
                    }
                    let hv_pos = verts[hv_id];
                    let na = nodes[nb_u].aamm;
                    let mut is_min = [false; 3];
                    let mut is_max = [false; 3];
                    let mut on_planes = 0_usize;
                    for d in 0..3 {
                        is_min[d] = (hv_pos[d] - na[d]).abs() < OCT_EPS;
                        is_max[d] = (hv_pos[d] - na[d + 3]).abs() < OCT_EPS;
                        if is_min[d] || is_max[d] {
                            on_planes += 1;
                        }
                    }

                    if on_planes == 2 {
                        let d_mid = (0..3).find(|&d| !is_min[d] && !is_max[d]).unwrap_or(0);
                        let mut bits = [0_usize; 3];
                        bits[d_mid] = 0;
                        bits[(d_mid + 1) % 3] = usize::from(is_max[(d_mid + 1) % 3]);
                        bits[(d_mid + 2) % 3] = usize::from(is_max[(d_mid + 2) % 3]);
                        let nv1 = (bits[2] << 2) | (bits[1] << 1) | bits[0];
                        bits[d_mid] = 1;
                        let nv2 = (bits[2] << 2) | (bits[1] << 1) | bits[0];
                        hang[hv_id].push(nodes[nb_u].vertid[nv1]);
                        hang[hv_id].push(nodes[nb_u].vertid[nv2]);
                    } else if on_planes == 1 {
                        let d_face = (0..3).find(|&d| is_min[d] || is_max[d]).unwrap_or(0);
                        let mut bits = [0_usize; 3];
                        bits[d_face] = usize::from(is_max[d_face]);
                        for j in 0..4 {
                            bits[(d_face + 1) % 3] = j & 1;
                            bits[(d_face + 2) % 3] = (j >> 1) & 1;
                            let nv_idx = (bits[2] << 2) | (bits[1] << 1) | bits[0];
                            hang[hv_id].push(nodes[nb_u].vertid[nv_idx]);
                        }
                    }
                }
            }
        }

        // Compute SDF coefficients BFS top-down (`ComputeSdfCoeffs`).
        let normals = MeshPseudonormals::build(dvert, face);
        let mut coeffs = vec![0.0_f64; verts.len()];
        let mut processed = vec![false; verts.len()];
        let mut bfs: VecDeque<usize> = VecDeque::new();
        bfs.push_back(0);
        while let Some(ni) = bfs.pop_front() {
            for j in 0..8 {
                let vid = nodes[ni].vertid[j];
                if processed[vid] {
                    continue;
                }
                if hang[vid].is_empty() {
                    coeffs[vid] = bvh.query_signed_distance(verts[vid], dvert, face, &normals);
                } else {
                    let sum: f64 = hang[vid].iter().map(|&dep| coeffs[dep]).sum();
                    coeffs[vid] = sum / (hang[vid].len() as f64);
                }
                processed[vid] = true;
            }
            for &ch in &nodes[ni].child {
                if ch != -1 {
                    bfs.push_back(ch as usize);
                }
            }
        }

        if smoothing_iterations > 0 {
            const EDGES: [[usize; 2]; 12] = [
                [0, 1],
                [2, 3],
                [4, 5],
                [6, 7],
                [0, 2],
                [1, 3],
                [4, 6],
                [5, 7],
                [0, 4],
                [1, 5],
                [2, 6],
                [3, 7],
            ];
            let mut neighbors: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); verts.len()];
            for node in &nodes {
                for [a, b] in EDGES {
                    let v0 = node.vertid[a];
                    let v1 = node.vertid[b];
                    neighbors[v0].insert(v1);
                    neighbors[v1].insert(v0);
                }
            }
            let alpha = 0.2_f64;
            let mut next = vec![0.0_f64; verts.len()];
            for _ in 0..smoothing_iterations {
                for i in 0..verts.len() {
                    if neighbors[i].is_empty() {
                        next[i] = coeffs[i];
                    } else {
                        let avg: f64 = neighbors[i].iter().map(|&j| coeffs[j]).sum::<f64>()
                            / (neighbors[i].len() as f64);
                        next[i] = (1.0 - alpha) * coeffs[i] + alpha * avg;
                    }
                }
                core::mem::swap(&mut coeffs, &mut next);
            }
        }

        for node in &mut nodes {
            for j in 0..8 {
                node.coeff[j] = coeffs[node.vertid[j]];
            }
        }

        let noct = nodes.len();
        let mut aabb = Vec::with_capacity(6 * noct);
        let mut child = Vec::with_capacity(8 * noct);
        let mut depth = Vec::with_capacity(noct);
        let mut coeff = Vec::with_capacity(8 * noct);
        for node in &nodes {
            aabb.push(f64_to_real(0.5 * (node.aamm[0] + node.aamm[3])));
            aabb.push(f64_to_real(0.5 * (node.aamm[1] + node.aamm[4])));
            aabb.push(f64_to_real(0.5 * (node.aamm[2] + node.aamm[5])));
            aabb.push(f64_to_real(0.5 * (node.aamm[3] - node.aamm[0])));
            aabb.push(f64_to_real(0.5 * (node.aamm[4] - node.aamm[1])));
            aabb.push(f64_to_real(0.5 * (node.aamm[5] - node.aamm[2])));
            child.extend_from_slice(&node.child);
            depth.push(node.level);
            for &c in &node.coeff {
                coeff.push(f64_to_real(c));
            }
        }

        Self {
            noct,
            aabb,
            child,
            depth,
            coeff,
        }
    }
}

fn find_coarse_neighbor(nodes: &[OctNode], node_idx: usize, dir: usize) -> i32 {
    let parent_idx = nodes[node_idx].parent_index;
    if parent_idx < 0 {
        return -1;
    }
    let child_slot = nodes[node_idx].child_slot;
    let dim = dir / 2;
    let side = !dir.is_multiple_of(2);
    let bit = 1_usize << dim;
    if side == ((child_slot & bit) != 0) {
        find_coarse_neighbor(nodes, parent_idx as usize, dir)
    } else {
        nodes[parent_idx as usize].child[child_slot ^ bit]
    }
}

fn find_neighbor(nodes: &[OctNode], node_idx: usize, dir: usize) -> i32 {
    let mut result = find_coarse_neighbor(nodes, node_idx, dir);
    if result < 0 {
        return -1;
    }
    let node_center = [
        0.5 * (nodes[node_idx].aamm[0] + nodes[node_idx].aamm[3]),
        0.5 * (nodes[node_idx].aamm[1] + nodes[node_idx].aamm[4]),
        0.5 * (nodes[node_idx].aamm[2] + nodes[node_idx].aamm[5]),
    ];
    let dim = dir / 2;
    let side = dir % 2;
    let bit = 1_usize << dim;
    let op_side = usize::from(side != 1);

    while nodes[result as usize].child[0] != -1 {
        let rc = &nodes[result as usize].aamm;
        let res_center = [
            0.5 * (rc[0] + rc[3]),
            0.5 * (rc[1] + rc[4]),
            0.5 * (rc[2] + rc[5]),
        ];
        let mut slot = 0_usize;
        if node_center[0] > res_center[0] {
            slot |= 1;
        }
        if node_center[1] > res_center[1] {
            slot |= 2;
        }
        if node_center[2] > res_center[2] {
            slot |= 4;
        }
        slot = (slot & !bit) | (op_side * bit);
        result = nodes[result as usize].child[slot];
        if result < 0 {
            return -1;
        }
    }
    result
}
