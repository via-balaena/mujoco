// Copyright 2026 Via Balaena
// Copyright 2021-2026 DeepMind Technologies Limited (mjCMesh::MakeGraph layout)
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room pure-Rust 3D Quickhull adapted to MuJoCo's mesh_graph format.
// Not affiliated with or endorsed by Google DeepMind.

//! Pure-Rust 3D Quickhull with robust horizon repair, coplanar-face merging, and `Q9`/`TA`
//! furthest-point `maxhullvert` limiting, producing MuJoCo's flat `mesh_graph` format.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use core::fmt;
use std::collections::{HashMap, HashSet, VecDeque};

/// Minimum numeric threshold matching `mjMINVAL` (`1e-15`).
const MJ_MINVAL: f64 = 1e-15;

/// Errors returned when computing a 3D convex hull graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HullError {
    /// `maxhullvert` was provided with a value less than 4 (`!= -1 && < 4`).
    InvalidMaxHullVert(i32),
    /// Input vertex buffer length was not a multiple of 3.
    InvalidVertexBufferLength(usize),
    /// Input vertex contained a non-finite (`NaN` or `Inf`) coordinate.
    NonFiniteCoordinate(usize),
    /// All input vertices are colocated.
    ColocatedVertices,
    /// All input vertices are collinear.
    CollinearVertices,
    /// All input vertices are coplanar.
    CoplanarVertices,
    /// Convex hull construction could not form a closed valid 3D manifold.
    DegenerateHull(&'static str),
}

impl fmt::Display for HullError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMaxHullVert(v) => {
                write!(f, "maxhullvert must be larger than 3 (got {v})")
            }
            Self::InvalidVertexBufferLength(len) => {
                write!(
                    f,
                    "vertex coordinate buffer length {len} is not divisible by 3"
                )
            }
            Self::NonFiniteCoordinate(v) => {
                write!(f, "vertex {v} contains non-finite coordinates")
            }
            Self::ColocatedVertices => {
                write!(f, "mesh has colocated vertices, cannot compute convex hull")
            }
            Self::CollinearVertices => {
                write!(f, "mesh has collinear vertices, cannot compute convex hull")
            }
            Self::CoplanarVertices => {
                write!(f, "mesh has coplanar vertices, cannot compute convex hull")
            }
            Self::DegenerateHull(msg) => write!(f, "convex hull error: {msg}"),
        }
    }
}

impl std::error::Error for HullError {}

/// MuJoCo convex hull adjacency and face graph (`mjModel::mesh_graph` slice for one mesh).
///
/// Flat `i32` layout (`2 + 3 * num_vert + 6 * num_face` integers):
/// - `[0]`: `num_vert`
/// - `[1]`: `num_face`
/// - `[2 .. 2 + num_vert]`: `vert_edgeadr`
/// - `[2 + num_vert .. 2 + 2 * num_vert]`: `vert_globalid`
/// - `[2 + 2 * num_vert .. 2 + 3 * num_vert + 3 * num_face]`: `edge_localid` (`-1` terminated)
/// - `[2 + 3 * num_vert + 3 * num_face ..]`: `face_globalid` (outward CCW triples)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvexHullGraph {
    /// Number of vertices on the convex hull.
    pub num_vert: usize,
    /// Number of triangular faces on the convex hull.
    pub num_face: usize,
    /// Flat MuJoCo `mesh_graph` integer buffer.
    pub graph: Vec<i32>,
}

impl ConvexHullGraph {
    /// Per-hull-vertex offsets into [`Self::edge_localid`].
    #[must_use]
    pub fn vert_edgeadr(&self) -> &[i32] {
        &self.graph[2..2 + self.num_vert]
    }

    /// Global input vertex indices for each hull vertex (`0..num_vert`).
    #[must_use]
    pub fn vert_globalid(&self) -> &[i32] {
        &self.graph[2 + self.num_vert..2 + 2 * self.num_vert]
    }

    /// `-1`-terminated local hull-vertex neighbor lists (`num_vert + 3 * num_face` entries).
    #[must_use]
    pub fn edge_localid(&self) -> &[i32] {
        let start = 2 + 2 * self.num_vert;
        &self.graph[start..start + self.num_vert + 3 * self.num_face]
    }

    /// Outward-oriented CCW triangle global vertex indices (`3 * num_face` entries).
    #[must_use]
    pub fn face_globalid(&self) -> &[i32] {
        let start = 2 + 3 * self.num_vert + 3 * self.num_face;
        &self.graph[start..start + 3 * self.num_face]
    }
}

#[inline]
fn pt(verts: &[f64], i: usize) -> [f64; 3] {
    [verts[3 * i], verts[3 * i + 1], verts[3 * i + 2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm3(sub3(a, b))
}

#[inline]
fn to_i32(x: usize) -> Result<i32, HullError> {
    i32::try_from(x).map_err(|_| HullError::DegenerateHull("hull index overflowed i32"))
}

/// Validate `maxhullvert`, finite coordinates, and non-degeneracy matching `mjCMesh::MakeGraph`.
fn validate_input(verts: &[f64], maxhullvert: Option<i32>) -> Result<usize, HullError> {
    if let Some(mhv) = maxhullvert
        && mhv != -1
        && mhv < 4
    {
        return Err(HullError::InvalidMaxHullVert(mhv));
    }

    if !verts.len().is_multiple_of(3) {
        return Err(HullError::InvalidVertexBufferLength(verts.len()));
    }
    let nvert = verts.len() / 3;
    for i in 0..nvert {
        let p = pt(verts, i);
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(HullError::NonFiniteCoordinate(i));
        }
    }

    if nvert < 4 {
        return Ok(nvert);
    }

    let p0 = pt(verts, 0);
    let mut v1: Option<usize> = None;
    let mut len1 = 0.0_f64;
    for i in 1..nvert {
        let d = dist3(pt(verts, i), p0);
        if d > MJ_MINVAL {
            v1 = Some(i);
            len1 = d;
            break;
        }
    }
    let Some(v1_idx) = v1 else {
        return Err(HullError::ColocatedVertices);
    };

    let edge1 = sub3(pt(verts, v1_idx), p0);
    let mut normal = [0.0_f64; 3];
    let mut collinear = true;
    for i in 1..nvert {
        if i == v1_idx {
            continue;
        }
        let edge2 = sub3(pt(verts, i), p0);
        let len2 = norm3(edge2);
        if len2 < MJ_MINVAL {
            continue;
        }
        let n = cross3(edge1, edge2);
        let nrm = norm3(n);
        if nrm > MJ_MINVAL * len1 * len2 {
            normal = [n[0] / nrm, n[1] / nrm, n[2] / nrm];
            collinear = false;
            break;
        }
    }
    if collinear {
        return Err(HullError::CollinearVertices);
    }

    let d0 = dot3(normal, p0);
    let mut coplanar = true;
    for i in 0..nvert {
        if (dot3(normal, pt(verts, i)) - d0).abs() > MJ_MINVAL * len1 {
            coplanar = false;
            break;
        }
    }
    if coplanar {
        return Err(HullError::CoplanarVertices);
    }

    Ok(nvert)
}

#[derive(Clone, Debug)]
struct Face {
    verts: [usize; 3],
    neighbors: [usize; 3],
    normal: [f64; 3],
    offset: f64,
    outside: Vec<usize>,
    furthest_pt: usize,
    furthest_dist: f64,
    alive: bool,
}

impl Face {
    fn new(verts_buf: &[f64], verts: [usize; 3], interior: [f64; 3]) -> Self {
        let mut f = Self {
            verts,
            neighbors: [usize::MAX; 3],
            normal: [0.0; 3],
            offset: 0.0,
            outside: Vec::new(),
            furthest_pt: usize::MAX,
            furthest_dist: -1.0,
            alive: true,
        };
        f.compute_plane(verts_buf, interior);
        f
    }

    fn compute_plane(&mut self, verts_buf: &[f64], interior: [f64; 3]) {
        let a = pt(verts_buf, self.verts[0]);
        let b = pt(verts_buf, self.verts[1]);
        let c = pt(verts_buf, self.verts[2]);
        let ab = sub3(b, a);
        let ac = sub3(c, a);
        let mut n = cross3(ab, ac);
        let len = norm3(n);
        if len > 0.0 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        }
        let mut off = dot3(n, a);
        // Ensure outward normal points away from strictly interior point.
        if dot3(n, interior) - off > 0.0 {
            n = [-n[0], -n[1], -n[2]];
            off = -off;
            self.verts.swap(1, 2);
        }
        self.normal = n;
        self.offset = off;
    }

    #[inline]
    fn signed_dist(&self, p: [f64; 3]) -> f64 {
        dot3(self.normal, p) - self.offset
    }

    #[inline]
    fn find_edge_slot(&self, u: usize, v: usize) -> Option<usize> {
        (0..3).find(|&k| self.verts[k] == u && self.verts[(k + 1) % 3] == v)
    }

    #[inline]
    fn opposite_vertex(&self, u: usize, v: usize) -> Option<usize> {
        self.verts.iter().find(|&&w| w != u && w != v).copied()
    }

    fn push_outside(&mut self, pid: usize, dist: f64) {
        self.outside.push(pid);
        if dist > self.furthest_dist {
            self.furthest_dist = dist;
            self.furthest_pt = pid;
        }
    }
}

/// Select a well-conditioned initial tetrahedron `[v0, v1, v2, v3]` and characteristic scale.
fn initial_simplex(verts: &[f64], nvert: usize) -> Result<([usize; 4], f64), HullError> {
    // 6 axis-aligned extreme point indices.
    let mut min_idx = [0_usize; 3];
    let mut max_idx = [0_usize; 3];
    let mut min_val = pt(verts, 0);
    let mut max_val = min_val;

    for i in 1..nvert {
        let p = pt(verts, i);
        for axis in 0..3 {
            if p[axis] < min_val[axis] {
                min_val[axis] = p[axis];
                min_idx[axis] = i;
            }
            if p[axis] > max_val[axis] {
                max_val[axis] = p[axis];
                max_idx[axis] = i;
            }
        }
    }

    let diag = norm3(sub3(max_val, min_val));
    let scale = diag.max(MJ_MINVAL);
    let extremes = [
        min_idx[0], max_idx[0], min_idx[1], max_idx[1], min_idx[2], max_idx[2],
    ];

    // 1. Furthest pair among the 6 extreme points.
    let mut v0 = 0_usize;
    let mut v1 = 1_usize;
    let mut best_d2 = -1.0_f64;
    for a in 0..extremes.len() {
        for b in (a + 1)..extremes.len() {
            let ia = extremes[a];
            let ib = extremes[b];
            if ia == ib {
                continue;
            }
            let d = sub3(pt(verts, ib), pt(verts, ia));
            let d2 = dot3(d, d);
            if d2 > best_d2 {
                best_d2 = d2;
                v0 = ia;
                v1 = ib;
            }
        }
    }
    if best_d2 <= MJ_MINVAL * MJ_MINVAL {
        return Err(HullError::ColocatedVertices);
    }

    // 2. Point furthest from the line (v0, v1).
    let p0 = pt(verts, v0);
    let dir = sub3(pt(verts, v1), p0);
    let dir_len = norm3(dir);
    let mut v2 = usize::MAX;
    let mut best_area = -1.0_f64;
    for i in 0..nvert {
        if i == v0 || i == v1 {
            continue;
        }
        let c = cross3(dir, sub3(pt(verts, i), p0));
        let area = norm3(c);
        if area > best_area {
            best_area = area;
            v2 = i;
        }
    }
    if v2 == usize::MAX || best_area <= MJ_MINVAL * dir_len * scale {
        return Err(HullError::CollinearVertices);
    }

    // 3. Point furthest from plane (v0, v1, v2).
    let raw_n = cross3(dir, sub3(pt(verts, v2), p0));
    let n_len = norm3(raw_n);
    let unit_n = [raw_n[0] / n_len, raw_n[1] / n_len, raw_n[2] / n_len];
    let plane_d = dot3(unit_n, p0);

    let mut v3 = usize::MAX;
    let mut best_h = -1.0_f64;
    for i in 0..nvert {
        if i == v0 || i == v1 || i == v2 {
            continue;
        }
        let h = (dot3(unit_n, pt(verts, i)) - plane_d).abs();
        if h > best_h {
            best_h = h;
            v3 = i;
        }
    }
    if v3 == usize::MAX || best_h <= MJ_MINVAL * scale {
        return Err(HullError::CoplanarVertices);
    }

    Ok(([v0, v1, v2, v3], diag))
}

/// Wire twin neighbor pointers among the 4 initial tetrahedron faces.
fn link_tetrahedron(faces: &mut [Face]) -> Result<(), HullError> {
    let mut edge_map: HashMap<(usize, usize), (usize, usize)> = HashMap::with_capacity(12);
    for (fi, face) in faces.iter().enumerate() {
        for k in 0..3 {
            let u = face.verts[k];
            let v = face.verts[(k + 1) % 3];
            edge_map.insert((u, v), (fi, k));
        }
    }
    for fi in 0..faces.len() {
        for k in 0..3 {
            let u = faces[fi].verts[k];
            let v = faces[fi].verts[(k + 1) % 3];
            let Some(&(nb_f, _)) = edge_map.get(&(v, u)) else {
                return Err(HullError::DegenerateHull(
                    "initial tetrahedron edges did not match twins",
                ));
            };
            faces[fi].neighbors[k] = nb_f;
        }
    }
    Ok(())
}

/// Directed boundary edge `(u -> v)` along the horizon between a visible face and its surviving
/// non-visible neighbor `nb_face` (at `nb_slot` in `nb_face.neighbors`).
#[derive(Clone, Copy, Debug)]
struct HorizonEdge {
    u: usize,
    v: usize,
    nb_face: usize,
    nb_slot: usize,
}

/// Extract ordered simple horizon loop around `visible`, repairing convexity defects or pinch
/// vertices by absorbing offending non-visible neighbors into `visible`.
fn build_horizon(
    verts: &[f64],
    faces: &[Face],
    seed_f: usize,
    apex: usize,
    interior: [f64; 3],
    eps: f64,
    alive_count: usize,
) -> Result<(Vec<usize>, Vec<HorizonEdge>), HullError> {
    let p_apex = pt(verts, apex);
    let mut visible_set: HashSet<usize> = HashSet::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    visible_set.insert(seed_f);
    queue.push_back(seed_f);

    // 1. Standard BFS over all faces visible from `apex` (including nearly coplanar ones).
    while let Some(fi) = queue.pop_front() {
        for &nb in &faces[fi].neighbors {
            if nb == usize::MAX || !faces[nb].alive || visible_set.contains(&nb) {
                continue;
            }
            if faces[nb].signed_dist(p_apex) > -eps {
                visible_set.insert(nb);
                queue.push_back(nb);
            }
        }
    }

    // 2. Iterative topological & convexity repair so the horizon is guaranteed to be a single
    //    simple closed cycle and every new cone face `(u, v, apex)` is strictly convex against
    //    its surviving neighbor `nb`.
    let mut repair_iters = 0_usize;
    let max_repairs = alive_count.saturating_add(16);
    loop {
        repair_iters += 1;
        if repair_iters > max_repairs {
            return Err(HullError::DegenerateHull(
                "horizon repair exceeded face count",
            ));
        }
        if visible_set.len() >= alive_count {
            return Err(HullError::DegenerateHull(
                "all hull faces became visible from apex",
            ));
        }

        // Collect all directed boundary edges `(u -> v)` leaving `visible_set`.
        let mut raw_edges: Vec<HorizonEdge> = Vec::new();
        for &fi in &visible_set {
            let f = &faces[fi];
            for k in 0..3 {
                let nb = f.neighbors[k];
                if nb != usize::MAX && faces[nb].alive && !visible_set.contains(&nb) {
                    let u = f.verts[k];
                    let v = f.verts[(k + 1) % 3];
                    let nb_slot =
                        faces[nb]
                            .find_edge_slot(v, u)
                            .ok_or(HullError::DegenerateHull(
                                "non-reciprocal neighbor edge on horizon",
                            ))?;
                    raw_edges.push(HorizonEdge {
                        u,
                        v,
                        nb_face: nb,
                        nb_slot,
                    });
                }
            }
        }

        if raw_edges.len() < 3 {
            return Err(HullError::DegenerateHull("horizon has fewer than 3 edges"));
        }

        // Check (a): any non-visible neighbor that makes the new cone face degenerate or
        // non-convex (the opposite vertex of `nb` lies above or on the new cone face plane,
        // OR `apex` lies above/on `nb`'s plane) must be absorbed into `visible_set`.
        let mut to_absorb: Option<usize> = None;
        for edge in &raw_edges {
            let nb = &faces[edge.nb_face];
            if nb.signed_dist(p_apex) > -eps {
                to_absorb = Some(edge.nb_face);
                break;
            }
            let pu = pt(verts, edge.u);
            let pv = pt(verts, edge.v);
            let mut n = cross3(sub3(pv, pu), sub3(p_apex, pu));
            let nlen = norm3(n);
            if nlen <= eps * eps {
                to_absorb = Some(edge.nb_face);
                break;
            }
            n[0] /= nlen;
            n[1] /= nlen;
            n[2] /= nlen;
            let mut off = dot3(n, pu);
            if dot3(n, interior) - off > 0.0 {
                n = [-n[0], -n[1], -n[2]];
                off = -off;
            }
            if let Some(opp_v) = nb.opposite_vertex(edge.u, edge.v) {
                let opp_d = dot3(n, pt(verts, opp_v)) - off;
                if opp_d > -eps {
                    to_absorb = Some(edge.nb_face);
                    break;
                }
            }
        }

        if let Some(nb_add) = to_absorb
            && visible_set.len() + 1 < alive_count
        {
            visible_set.insert(nb_add);
            continue;
        }

        // Check (b): verify out-degree == 1 for every horizon vertex (no pinch vertices) and
        // single connected cycle (no islands inside `visible_set`).
        let mut out_map: HashMap<usize, Vec<usize>> = HashMap::with_capacity(raw_edges.len());
        for (idx, edge) in raw_edges.iter().enumerate() {
            out_map.entry(edge.u).or_default().push(idx);
        }

        let mut pinch_neighbor: Option<usize> = None;
        for idxs in out_map.values() {
            if idxs.len() > 1 {
                // Absorb the adjacent non-visible face with largest signed distance to `apex`.
                pinch_neighbor = idxs
                    .iter()
                    .map(|&ei| raw_edges[ei].nb_face)
                    .max_by(|&a, &b| {
                        faces[a]
                            .signed_dist(p_apex)
                            .total_cmp(&faces[b].signed_dist(p_apex))
                    });
                break;
            }
        }
        if let Some(nb_add) = pinch_neighbor {
            if visible_set.len() + 1 < alive_count {
                visible_set.insert(nb_add);
                continue;
            }
            return Err(HullError::DegenerateHull("unresolvable horizon pinch"));
        }

        // Walk the cycle starting from the edge with smallest `u` for deterministic ordering.
        let start_edge_idx = raw_edges
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| (e.u, e.v))
            .map_or(0, |(idx, _)| idx);

        let mut ordered: Vec<HorizonEdge> = Vec::with_capacity(raw_edges.len());
        let mut cur_idx = start_edge_idx;
        let mut visited_u: HashSet<usize> = HashSet::with_capacity(raw_edges.len());

        loop {
            let e = raw_edges[cur_idx];
            if !visited_u.insert(e.u) {
                break;
            }
            ordered.push(e);
            if let Some(next_list) = out_map.get(&e.v)
                && next_list.len() == 1
            {
                cur_idx = next_list[0];
                if cur_idx == start_edge_idx {
                    break;
                }
            } else {
                break;
            }
        }

        if ordered.len() == raw_edges.len() && ordered.last().is_some_and(|e| e.v == ordered[0].u) {
            let mut visible_vec: Vec<usize> = visible_set.into_iter().collect();
            visible_vec.sort_unstable();
            return Ok((visible_vec, ordered));
        }

        // Disconnected horizon (multiple boundary loops): absorb the highest-distance neighbor
        // not on the primary cycle so holes inside `visible_set` are filled.
        let cycle_nb: HashSet<usize> = ordered.iter().map(|e| e.nb_face).collect();
        let hole_nb = raw_edges
            .iter()
            .filter(|e| !cycle_nb.contains(&e.nb_face))
            .map(|e| e.nb_face)
            .max_by(|&a, &b| {
                faces[a]
                    .signed_dist(p_apex)
                    .total_cmp(&faces[b].signed_dist(p_apex))
            });
        if let Some(nb_add) = hole_nb
            && visible_set.len() + 1 < alive_count
        {
            visible_set.insert(nb_add);
            continue;
        }
        return Err(HullError::DegenerateHull(
            "horizon did not form a single closed loop",
        ));
    }
}

/// Build the flat MuJoCo `mesh_graph` from the final alive faces.
fn extract_mujoco_graph(nvert: usize, faces: &[Face]) -> Result<ConvexHullGraph, HullError> {
    let alive_faces: Vec<&Face> = faces.iter().filter(|f| f.alive).collect();
    if alive_faces.len() < 4 {
        return Err(HullError::DegenerateHull("hull has fewer than 4 faces"));
    }

    // Collect distinct hull global vertex IDs and assign deterministic local IDs.
    let mut hull_id: Vec<i32> = vec![-1; nvert];
    let mut vert_globalid: Vec<usize> = Vec::new();
    for f in &alive_faces {
        for &v in &f.verts {
            if hull_id[v] < 0 {
                hull_id[v] = to_i32(vert_globalid.len())?;
                vert_globalid.push(v);
            }
        }
    }

    let num_vert = vert_globalid.len();
    let num_face = alive_faces.len();
    if num_vert < 4 || num_face != 2 * num_vert - 4 {
        return Err(HullError::DegenerateHull(
            "hull failed Euler characteristic (2*V - 4 != F)",
        ));
    }

    // Collect incident faces per local vertex for neighbor adjacency construction.
    let mut incident: Vec<Vec<usize>> = vec![Vec::new(); num_vert];
    for (fi, f) in alive_faces.iter().enumerate() {
        for &v in &f.verts {
            let lv = usize::try_from(hull_id[v]).expect("assigned hull_id");
            incident[lv].push(fi);
        }
    }

    let sz_graph = 2 + 3 * num_vert + 6 * num_face;
    let mut graph = vec![0_i32; sz_graph];
    graph[0] = to_i32(num_vert)?;
    graph[1] = to_i32(num_face)?;

    let edge_base = 2 + 2 * num_vert;
    let face_base = 2 + 3 * num_vert + 3 * num_face;

    let mut adr = 0_usize;
    for lv in 0..num_vert {
        let pid = vert_globalid[lv];
        graph[2 + lv] = to_i32(adr)?;
        graph[2 + num_vert + lv] = to_i32(pid)?;

        let start = adr;
        for &fi in &incident[lv] {
            for &v1 in &alive_faces[fi].verts {
                if v1 == pid {
                    continue;
                }
                let local1 = hull_id[v1];
                if local1 < 0 {
                    return Err(HullError::DegenerateHull(
                        "face vertex missing from hull vertex table",
                    ));
                }
                let already = (start..adr).any(|j| graph[edge_base + j] == local1);
                if !already {
                    if adr >= num_vert + 3 * num_face {
                        return Err(HullError::DegenerateHull(
                            "edge adjacency overflowed num_vert + 3*num_face",
                        ));
                    }
                    graph[edge_base + adr] = local1;
                    adr += 1;
                }
            }
        }
        if adr >= num_vert + 3 * num_face {
            return Err(HullError::DegenerateHull(
                "edge terminator overflowed num_vert + 3*num_face",
            ));
        }
        graph[edge_base + adr] = -1;
        adr += 1;
    }

    if adr != num_vert + 3 * num_face {
        return Err(HullError::DegenerateHull(
            "wrong size in convex hull graph adjacency list",
        ));
    }

    for (fi, f) in alive_faces.iter().enumerate() {
        graph[face_base + 3 * fi] = to_i32(f.verts[0])?;
        graph[face_base + 3 * fi + 1] = to_i32(f.verts[1])?;
        graph[face_base + 3 * fi + 2] = to_i32(f.verts[2])?;
    }

    Ok(ConvexHullGraph {
        num_vert,
        num_face,
        graph,
    })
}

/// Construct the 3D convex hull graph of `verts` (`[x0, y0, z0, ...]`) with optional
/// `maxhullvert` vertex budget (`None` or `Some(-1)` for unlimited, `Some(k >= 4)` for limited).
///
/// Returns `Ok(None)` when `nvert < 4` (matching `mjCMesh::MakeGraph`).
pub fn quickhull_3d(
    verts: &[f64],
    maxhullvert: Option<i32>,
) -> Result<Option<ConvexHullGraph>, HullError> {
    let nvert = validate_input(verts, maxhullvert)?;
    if nvert < 4 {
        return Ok(None);
    }

    let max_additions: Option<usize> = match maxhullvert {
        Some(mhv) if mhv >= 4 => Some(usize::try_from(mhv - 4).expect("mhv >= 4")),
        _ => None,
    };

    let (tet, diag) = initial_simplex(verts, nvert)?;
    let eps = 1e-11 * diag.max(MJ_MINVAL);

    let p0 = pt(verts, tet[0]);
    let p1 = pt(verts, tet[1]);
    let p2 = pt(verts, tet[2]);
    let p3 = pt(verts, tet[3]);
    let interior = [
        0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
        0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
        0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
    ];

    let mut faces: Vec<Face> = vec![
        Face::new(verts, [tet[0], tet[1], tet[2]], interior),
        Face::new(verts, [tet[0], tet[3], tet[1]], interior),
        Face::new(verts, [tet[1], tet[3], tet[2]], interior),
        Face::new(verts, [tet[2], tet[3], tet[0]], interior),
    ];
    link_tetrahedron(&mut faces)?;
    let mut alive_count: usize = 4;

    // Assign every non-simplex point to the face with maximum positive distance > eps.
    for i in 0..nvert {
        if i == tet[0] || i == tet[1] || i == tet[2] || i == tet[3] {
            continue;
        }
        let p = pt(verts, i);
        let mut best_f = usize::MAX;
        let mut best_d = eps;
        for (fi, f) in faces.iter().enumerate() {
            let d = f.signed_dist(p);
            if d > best_d {
                best_d = d;
                best_f = fi;
            }
        }
        if best_f != usize::MAX {
            faces[best_f].push_outside(i, best_d);
        }
    }

    let mut additions = 0_usize;
    let mut orphans: Vec<usize> = Vec::new();
    let mut new_face_ids: Vec<usize> = Vec::new();

    loop {
        if let Some(limit) = max_additions
            && additions >= limit
        {
            break;
        }

        // Q9 furthest-point rule: pick the alive face with globally largest `furthest_dist > eps`.
        let mut seed_f = usize::MAX;
        let mut best_dist = eps;
        for (fi, f) in faces.iter().enumerate() {
            if f.alive && f.furthest_dist > best_dist {
                best_dist = f.furthest_dist;
                seed_f = fi;
            }
        }
        if seed_f == usize::MAX {
            break;
        }

        let apex = faces[seed_f].furthest_pt;
        let (visible_faces, horizon) =
            build_horizon(verts, &faces, seed_f, apex, interior, eps, alive_count)?;

        // Collect all outside points from faces being deleted (excluding `apex`).
        orphans.clear();
        for &fi in &visible_faces {
            faces[fi].alive = false;
            alive_count -= 1;
            for pid in faces[fi].outside.drain(..) {
                if pid != apex {
                    orphans.push(pid);
                }
            }
        }

        // Create cone faces around the horizon cycle.
        let m = horizon.len();
        new_face_ids.clear();
        new_face_ids.reserve(m);
        for edge in &horizon {
            let mut nf = Face::new(verts, [edge.u, edge.v, apex], interior);
            // `Face::new` might have swapped `(v, apex)` only if inward, which never happens
            // for an exterior apex and CCW horizon edge; verify `(edge.u, edge.v)` stays slot 0.
            debug_assert_eq!(nf.verts[0], edge.u);
            debug_assert_eq!(nf.verts[1], edge.v);
            nf.neighbors[0] = edge.nb_face;
            let nf_id = faces.len();
            faces.push(nf);
            new_face_ids.push(nf_id);
            alive_count += 1;
        }

        // Link cone faces laterally and attach surviving horizon neighbors to new faces.
        for i in 0..m {
            let nf_id = new_face_ids[i];
            let next_id = new_face_ids[(i + 1) % m];
            let prev_id = new_face_ids[(i + m - 1) % m];
            let edge = horizon[i];

            faces[nf_id].neighbors[1] = next_id;
            faces[nf_id].neighbors[2] = prev_id;
            faces[edge.nb_face].neighbors[edge.nb_slot] = nf_id;
        }

        // Reassign orphaned points to the furthest new cone face above `eps`.
        for &pid in &orphans {
            let p = pt(verts, pid);
            let mut best_f = usize::MAX;
            let mut best_d = eps;
            for &nf_id in &new_face_ids {
                let d = faces[nf_id].signed_dist(p);
                if d > best_d {
                    best_d = d;
                    best_f = nf_id;
                }
            }
            if best_f != usize::MAX {
                faces[best_f].push_outside(pid, best_d);
            }
        }

        additions += 1;
    }

    extract_mujoco_graph(nvert, &faces).map(Some)
}
