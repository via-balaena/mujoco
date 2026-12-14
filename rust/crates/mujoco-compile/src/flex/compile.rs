//! Flex element compilation (`mjCFlex::Compile`, `CreateShell`, `CreateBVH`, and plasticity
//! sizing from `src/user/user_flexcomp.cc`).
//!
//! Includes:
//! - `D-FLEX-NO-ACTIVE`: computes bounding box and `vert0` directly from `vertxpos` when
//!   `activelayers == 0` produces an empty flex BVH, instead of dereferencing empty BVH data.
//! - `D-FLEX-BEND-NONMANIFOLD`: rejects 2D bending meshes where three or more triangles share
//!   an edge when constructing flap stencils.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::collections::{HashMap, HashSet};

use mujoco_engine::core_util::{MJ_ROD_HINGE_SIZE, flex_active_cell};
use mujoco_types::{
    EqualityType, FlexSelf, Integrator, JointType, MJ_MAXTREEDEPTH, MJ_MAXVAL, MJ_MINVAL, MJ_NIMP,
    MJ_NREF, MJ_PI, Real, f64_to_real, real_to_f64,
};

use crate::compile::tree::{CompiledBody, CompiledTree};
use crate::defaults::SpecError;
use crate::flex::elastic::{
    ELEDGE, K_NUM_EDGES, StencilFlap, bind_vertices_to_cage, box_surface_node_count,
    build_box_surface_quads, compute_cell_empty, compute_linear_stiffness, compute_rod_bending,
    compute_shell_bending, compute_snh, compute_stiffness_2d, compute_stiffness_3d,
    compute_unrotated_node_positions, compute_volume_2d, create_flap_stencil,
    eigendecompose_stiffness, grid_size, material_frame_2d, metric_eigenvalue_ratio,
    node_in_empty_cells, triangulate_cage,
};
use crate::spec::{FlexSection, FlexSpec, MjSpec, USER_EPS, cross3, dot3, norm_vec, rot_vec_quat};

/// Compiled dynamic flex BVH (`mjCBoundingVolumeHierarchy` for flex elements).
#[derive(Clone, Debug, Default)]
pub(crate) struct FlexBvh {
    /// Number of BVH nodes (`0` if all elements are inactive).
    pub nbvh: usize,
    /// Node AABBs (`6 * nbvh`, `[cx, cy, cz, hx, hy, hz]`).
    pub aabb: Vec<Real>,
    /// Child indices (`2 * nbvh`, `-1` for leaves).
    pub child: Vec<i32>,
    /// Leaf element ids (`nbvh`, `-1` for internal nodes).
    pub nodeid: Vec<i32>,
    /// Node depths (`nbvh`).
    pub depth: Vec<i32>,
}

/// Compiled deformable flex object (`mjCFlex`).
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct CompiledFlex {
    pub name: String,
    pub contype: i32,
    pub conaffinity: i32,
    pub condim: i32,
    pub priority: i32,
    pub solref: [Real; MJ_NREF],
    pub solimp: [Real; MJ_NIMP],
    pub friction: [f64; 3],
    pub margin: f64,
    pub gap: f64,
    pub adhesion: f64,
    pub adhesionside: i32,
    pub dim: i32,
    pub radius: f64,
    pub size: [f64; 3],
    pub flatskin: bool,
    pub selfcollide: FlexSelf,
    pub passive: i32,
    pub activelayers: i32,
    pub group: i32,
    pub edgestiffness: f64,
    pub edgedamping: f64,
    pub rgba: [f32; 4],
    pub young: f64,
    pub damping: f64,
    pub thickness: f64,
    pub stressyield: [f64; 2],
    pub elastic2d: i32,
    pub cellcount: [i32; 3],
    pub order: i32,
    pub interpolated: bool,
    pub rigid: bool,
    pub centered: bool,
    pub has_strain_eq: bool,
    pub nvert: usize,
    pub nnode: usize,
    pub nedge: usize,
    pub nelem: usize,
    pub vertbodyid: Vec<i32>,
    pub nodebodyid: Vec<i32>,
    pub vert: Vec<f64>,
    pub node: Vec<f64>,
    pub vert0: Vec<f64>,
    pub node0: Vec<f64>,
    pub vertcell: Vec<i32>,
    pub elem: Vec<i32>,
    pub elemmatid: Vec<i32>,
    pub elemlayer: Vec<i32>,
    pub edgeidx: Vec<i32>,
    pub edge: Vec<(i32, i32)>,
    pub flaps: Vec<StencilFlap>,
    pub shell: Vec<i32>,
    pub texcoord: Vec<f32>,
    pub elemtexcoord: Vec<i32>,
    pub stiffness: Vec<f64>,
    pub bending: Vec<f64>,
    pub cell_empty: Vec<bool>,
    pub cage_diag: Vec<bool>,
    pub vertnode: Vec<i32>,
    pub vertweight: Vec<f64>,
    pub bvh: FlexBvh,
}

impl CompiledFlex {
    /// Number of finite cells (volume) or surface quads (shell) for an interpolated flex; `0` otherwise.
    #[must_use]
    pub(crate) fn num_cells(&self) -> usize {
        if !self.interpolated {
            return 0;
        }
        let cx = self.cellcount[0].max(0) as usize;
        let cy = self.cellcount[1].max(0) as usize;
        let cz = self.cellcount[2].max(0) as usize;
        if self.elastic2d != 0 {
            2 * (cx * cy + cy * cz + cx * cz)
        } else {
            cx * cy * cz
        }
    }

    /// Plasticity mode bitmask (`1`: bending, `2`: stretching) matching `mjCFlex::PlasticMode`.
    #[must_use]
    pub(crate) fn plastic_mode(&self) -> i32 {
        if self.rigid {
            return 0;
        }
        if self.interpolated && self.elastic2d == 0 {
            return if self.plastic_num() > 0 { 2 } else { 0 };
        }
        let mut mode = 0_i32;
        let mut has_stretch = false;
        if self.interpolated {
            let nce = 2 * self.num_cells();
            for t in 0..nce {
                if 21 * t >= self.stiffness.len() {
                    break;
                }
                if self.stiffness[21 * t] != 0.0 {
                    has_stretch = true;
                    break;
                }
            }
        } else if self.dim >= 2 && !self.stiffness.is_empty() && self.stiffness[0] != 0.0 {
            has_stretch = true;
        }
        if has_stretch && self.stressyield[0] > 0.0 {
            mode |= 2;
        }
        if (self.dim == 2 || self.elastic2d != 0)
            && !self.bending.is_empty()
            && self.thickness > 0.0
            && self.stressyield[1] > 0.0
        {
            mode |= 1;
        }
        if self.dim == 1
            && !self.interpolated
            && !self.bending.is_empty()
            && self.stressyield[1] > 0.0
        {
            mode |= 1;
        }
        mode
    }

    /// Number of stretching plastic state entries (`mjCFlex::PlasticStretchNum`).
    #[must_use]
    pub(crate) fn plastic_stretch_num(&self) -> usize {
        if self.interpolated {
            if self.elastic2d != 0 && (self.plastic_mode() & 2) != 0 {
                3 * (2 * self.num_cells())
            } else {
                0
            }
        } else if (self.plastic_mode() & 2) != 0 {
            (if self.dim == 2 { 3 } else { 6 }) * self.nelem
        } else {
            0
        }
    }

    /// Total plastic / DER reference state entries for this compiled flex (`mjCFlex::PlasticNum`).
    #[must_use]
    pub(crate) fn plastic_num(&self) -> usize {
        if self.rigid {
            return 0;
        }
        if self.interpolated {
            if self.young <= 0.0 {
                return 0;
            }
            let cx = self.cellcount[0];
            let cy = self.cellcount[1];
            let cz = self.cellcount[2];
            if cx <= 0 || cy <= 0 || cz <= 0 {
                return 0;
            }
            if self.elastic2d == 0 {
                if self.stressyield[0] <= 0.0 || self.has_strain_eq {
                    return 0;
                }
                return 6 * (cx as usize) * (cy as usize) * (cz as usize);
            }
            if self.thickness <= 0.0 {
                return 0;
            }
            let mode = self.plastic_mode();
            let nq = self.num_cells();
            let mut pnum = 0_usize;
            if (mode & 2) != 0 {
                pnum += 3 * (2 * nq);
            }
            if (mode & 1) != 0 {
                pnum += 3 * nq;
            }
            return pnum;
        }
        if self.dim == 1 {
            if self.bending.is_empty() {
                return 0;
            }
            let nhinge = self.bending[0] as usize;
            let is_der = self.bending.len() > MJ_ROD_HINGE_SIZE
                && self.bending[0] > 0.0
                && self.bending[1 + 3] < 0.0
                && (self.bending[1 + 9] != 0.0
                    || self.bending[1 + 7] >= 0.0
                    || self.bending[1 + MJ_ROD_HINGE_SIZE * (nhinge - 1) + 7] >= 0.0);
            if is_der {
                return 6 * (nhinge + 1)
                    + nhinge
                    + if (self.plastic_mode() & 1) != 0 {
                        3 * nhinge
                    } else {
                        0
                    };
            }
            return if (self.plastic_mode() & 1) != 0 {
                self.nvert + self.nedge
            } else {
                0
            };
        }
        self.plastic_stretch_num()
            + if (self.plastic_mode() & 1) != 0 {
                self.nedge
            } else {
                0
            }
    }
}

/// Complete compiled flex table + lookup map.
#[derive(Clone, Debug, Default)]
pub(crate) struct CompiledFlexes {
    pub flexes: Vec<CompiledFlex>,
    pub flex_map: HashMap<String, usize>,
    pub warnings: Vec<String>,
}

/// Check if a compiled body has no geoms/child bodies and only slide joints (exact count if `req > 0`).
fn is_free_slide_only(body: &CompiledBody, tree: &CompiledTree, required_joints: usize) -> bool {
    let count_ok = if required_joints > 0 {
        body.joint_ids.len() == required_joints
    } else {
        !body.joint_ids.is_empty()
    };
    if !count_ok || !body.geom_ids.is_empty() || !body.child_body_ids.is_empty() {
        return false;
    }
    body.joint_ids
        .iter()
        .all(|&jid| tree.joints[jid].kind == JointType::Slide)
}

#[inline]
fn mul_vec_mat_row(v: [f64; 3], m: &[f64; 9]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// Build shell fragments and 3D element surface layers (`mjCFlex::CreateShell`).
pub(crate) fn create_shell(dim: i32, nelem: usize, elem: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let d = dim as usize;
    let nvpe = d + 1;
    let total_frags = nelem * nvpe;
    let mut fragspec: Vec<Vec<i32>> = vec![Vec::with_capacity(2 * d + 1); total_frags];

    for e in 0..nelem {
        let n = e * nvpe;
        let el = &elem[n..n + nvpe];
        let mut add_frag = |slot: usize, verts: &[i32]| {
            let dst = &mut fragspec[n + slot];
            dst.extend_from_slice(verts);
            dst.push(e as i32);
            dst.extend_from_slice(verts);
        };
        if dim == 1 {
            add_frag(0, &[el[0]]);
            add_frag(1, &[el[1]]);
        } else if dim == 2 {
            add_frag(0, &[el[0], el[1]]);
            add_frag(2, &[el[1], el[2]]);
            add_frag(1, &[el[2], el[0]]);
        } else {
            // Outward face order for negatively-oriented tetrahedra (slot order 0, 2, 1, 3).
            add_frag(0, &[el[0], el[1], el[2]]);
            add_frag(2, &[el[0], el[2], el[3]]);
            add_frag(1, &[el[0], el[3], el[1]]);
            add_frag(3, &[el[1], el[3], el[2]]);
        }
    }

    if dim > 1 {
        for frag in &mut fragspec {
            frag[..d].sort_unstable();
        }
    }
    fragspec.sort();

    let mut border = vec![false; nelem];
    let mut borderfrag = vec![false; total_frags];
    let mut connectspec: Vec<(usize, usize)> = Vec::new();

    let mut cnt = 1_usize;
    for n in 1..total_frags {
        if fragspec[n - 1][..d] == fragspec[n][..d] {
            connectspec.push((fragspec[n - 1][d] as usize, fragspec[n][d] as usize));
            cnt += 1;
        } else {
            if cnt == 1 {
                border[fragspec[n - 1][d] as usize] = true;
                borderfrag[n - 1] = true;
            }
            cnt = 1;
        }
    }
    if total_frags > 0 && cnt == 1 {
        border[fragspec[total_frags - 1][d] as usize] = true;
        borderfrag[total_frags - 1] = true;
    }

    let mut shell = Vec::new();
    for (i, &is_border) in borderfrag.iter().enumerate() {
        if is_border {
            shell.extend_from_slice(&fragspec[i][d + 1..]);
        }
    }

    let elemlayer = if dim < 3 {
        vec![0_i32; nelem]
    } else {
        let mut layer = vec![(nelem + 1) as i32; nelem];
        for e in 0..nelem {
            if border[e] {
                layer[e] = 0;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for &(e1, e2) in &connectspec {
                if layer[e1] > layer[e2] + 1 {
                    layer[e1] = layer[e2] + 1;
                    changed = true;
                } else if layer[e2] > layer[e1] + 1 {
                    layer[e2] = layer[e1] + 1;
                    changed = true;
                }
            }
        }
        layer
    };

    (shell, elemlayer)
}

/// Build flex element bounding volume hierarchy (`mjCFlex::CreateBVH`).
pub(crate) fn create_flex_bvh(
    dim: i32,
    nelem: usize,
    elem: &[i32],
    elemlayer: &[i32],
    activelayers: i32,
    radius: f64,
    vertxpos: &[f64],
    warnings: &mut Vec<String>,
) -> FlexBvh {
    #[derive(Clone, Copy)]
    struct BvElem {
        eid: i32,
        aabb: [f64; 6],
        orig: usize,
    }

    let nvpe = (dim + 1) as usize;
    let mut elems: Vec<BvElem> = Vec::with_capacity(nelem);
    for e in 0..nelem {
        if dim == 3 && elemlayer[e] >= activelayers {
            continue;
        }
        let edata = &elem[e * nvpe..(e + 1) * nvpe];
        let v0 = edata[0] as usize;
        let mut xmin = [vertxpos[3 * v0], vertxpos[3 * v0 + 1], vertxpos[3 * v0 + 2]];
        let mut xmax = xmin;
        for &vid in &edata[1..] {
            let v = vid as usize;
            for j in 0..3 {
                xmin[j] = xmin[j].min(vertxpos[3 * v + j]);
                xmax[j] = xmax[j].max(vertxpos[3 * v + j]);
            }
        }
        let aabb = [
            0.5 * (xmax[0] + xmin[0]),
            0.5 * (xmax[1] + xmin[1]),
            0.5 * (xmax[2] + xmin[2]),
            0.5 * (xmax[0] - xmin[0]) + radius,
            0.5 * (xmax[1] - xmin[1]) + radius,
            0.5 * (xmax[2] - xmin[2]) + radius,
        ];
        elems.push(BvElem {
            eid: e as i32,
            aabb,
            orig: elems.len(),
        });
    }

    if elems.is_empty() {
        return FlexBvh::default();
    }

    let eps = USER_EPS;
    let mut bvh = FlexBvh::default();
    let mut warn_depth = false;

    #[allow(clippy::items_after_statements)]
    fn make_node(
        elems: &mut [BvElem],
        lev: i32,
        eps: f64,
        bvh: &mut FlexBvh,
        warn_depth: &mut bool,
    ) -> i32 {
        let mut aamm = [
            f64::MAX,
            f64::MAX,
            f64::MAX,
            -f64::MAX,
            -f64::MAX,
            -f64::MAX,
        ];
        for e in elems.iter() {
            for k in 0..3 {
                aamm[k] = aamm[k].min(e.aabb[k] - e.aabb[k + 3]);
                aamm[k + 3] = aamm[k + 3].max(e.aabb[k] + e.aabb[k + 3]);
            }
        }
        for k in 0..3 {
            if (aamm[k] - aamm[k + 3]).abs() < eps {
                aamm[k] -= eps;
                aamm[k + 3] += eps;
            }
        }

        let idx = bvh.nbvh;
        bvh.nbvh += 1;
        bvh.child.push(-1);
        bvh.child.push(-1);
        bvh.nodeid.push(-1);
        bvh.depth.push(lev);
        bvh.aabb.extend_from_slice(&[
            f64_to_real(0.5 * (aamm[3] + aamm[0])),
            f64_to_real(0.5 * (aamm[4] + aamm[1])),
            f64_to_real(0.5 * (aamm[5] + aamm[2])),
            f64_to_real(0.5 * (aamm[3] - aamm[0])),
            f64_to_real(0.5 * (aamm[4] - aamm[1])),
            f64_to_real(0.5 * (aamm[5] - aamm[2])),
        ]);

        if elems.len() == 1 {
            bvh.nodeid[idx] = elems[0].eid;
            return idx as i32;
        }

        let edges = [aamm[3] - aamm[0], aamm[4] - aamm[1], aamm[5] - aamm[2]];
        let mut axis = 0_usize;
        if edges[1] >= edges[0] + eps {
            axis = 1;
        }
        if edges[2] >= edges[axis] + eps {
            axis = 2;
        }

        let mid = elems.len() / 2;
        elems.select_nth_unstable_by(mid, |a, b| {
            if (a.aabb[axis] - b.aabb[axis]).abs() > eps {
                a.aabb[axis].total_cmp(&b.aabb[axis])
            } else {
                a.orig.cmp(&b.orig)
            }
        });
        let (left_slice, right_slice) = elems.split_at_mut(mid);
        let lchild = make_node(left_slice, lev + 1, eps, bvh, warn_depth);
        let rchild = make_node(right_slice, lev + 1, eps, bvh, warn_depth);
        bvh.child[2 * idx] = lchild;
        bvh.child[2 * idx + 1] = rchild;
        if lev as usize > MJ_MAXTREEDEPTH {
            *warn_depth = true;
        }
        idx as i32
    }

    make_node(&mut elems, 0, eps, &mut bvh, &mut warn_depth);
    if warn_depth {
        warnings.push("max tree depth exceeded in flex BVH".to_owned());
    }
    bvh
}

/// Compile all flexes in `spec` against the compiled kinematic tree (`mjCFlex::Compile`).
///
/// # Errors
/// Returns [`SpecError`] if any flex has invalid topology, material/body references, elasticity
/// parameters, non-manifold bending edges (`D-FLEX-BEND-NONMANIFOLD`), or unsupported node setups.
pub(crate) fn compile_flexes(
    spec: &MjSpec,
    tree: &CompiledTree,
) -> Result<CompiledFlexes, SpecError> {
    let mut out = CompiledFlexes::default();
    let default_radius = FlexSpec::default().radius;
    let minv = real_to_f64(MJ_MINVAL);
    let maxv = real_to_f64(MJ_MAXVAL);
    let pi = real_to_f64(MJ_PI);

    // Pre-pass: compile each flex individually, deferring the cross-flex unpinned empty-cell
    // check until all flexes have resolved `nodebodyid` and `cell_empty` (matching
    // `user_flexcomp.cc:4760-4819`).
    for (fi, fs) in spec.flexes.iter().enumerate() {
        if !fs.name.is_empty() && out.flex_map.insert(fs.name.clone(), fi).is_some() {
            return Err(SpecError::new(format!(
                "repeated name '{}' in flex",
                fs.name
            )));
        }

        let interpolated = !fs.nodebody.is_empty();
        let dim = fs.dim;
        if !(1..=3).contains(&dim) {
            return Err(SpecError::new("dim must be 1, 2 or 3"));
        }
        if !matches!(fs.condim, 1 | 3 | 4 | 6) {
            return Err(SpecError::new("invalid condim in flex"));
        }
        if !fs.adhesion.is_finite() || fs.adhesion < 0.0 || !f64_to_real(fs.adhesion).is_finite() {
            return Err(SpecError::new(
                "flex adhesion must be finite and non-negative",
            ));
        }
        if !fs.gap.is_finite() || fs.gap < 0.0 || !f64_to_real(fs.gap).is_finite() {
            return Err(SpecError::new("flex gap must be finite and non-negative"));
        }
        if !(0..=2).contains(&fs.adhesionside) {
            return Err(SpecError::new(
                "flex adhesionside must be 0 (both), 1 (pos), or 2 (neg)",
            ));
        }
        if fs.elem.is_empty() {
            return Err(SpecError::new("elem is empty"));
        }
        let nvpe = (dim + 1) as usize;
        if !fs.elem.len().is_multiple_of(nvpe) {
            return Err(SpecError::new("elem size must be multiple of (dim+1)"));
        }
        if fs.vertbody.is_empty() && !interpolated {
            return Err(SpecError::new("vertbody and nodebody are both empty"));
        }
        if !fs.vert.len().is_multiple_of(3) {
            return Err(SpecError::new("vert size must be a multiple of 3"));
        }
        if fs.edgestiffness != 0.0 && dim > 1 {
            return Err(SpecError::new(
                "edge stiffness only available for dim=1, please use <elasticity>",
            ));
        }
        let nelem = fs.elem.len() / nvpe;

        // elastic2d checks.
        if fs.elastic2d != 0 {
            if fs.thickness <= 0.0 {
                return Err(SpecError::new("2d elasticity requires positive thickness"));
            }
            if fs.poisson < 0.0 || fs.poisson >= 0.5 {
                return Err(SpecError::new("Poisson ratio must be in [0, 0.5)"));
            }
            if dim < 2 || (dim != 2 && !interpolated) {
                return Err(SpecError::new("2d elasticity requires 2d flex"));
            }
        }

        // elastic3d checks.
        if fs.elastic3d < 0 || fs.elastic3d > 1 {
            return Err(SpecError::new("elastic3d must be 0 (StVK) or 1 (SNH)"));
        }
        if fs.elastic3d == 1 && (dim != 3 || interpolated) {
            return Err(SpecError::new(
                "stable Neo-Hookean elasticity requires a non-interpolated 3d flex",
            ));
        }
        if fs.elastic3d == 1 && spec.option.integrator != (Integrator::Discrete as i32) {
            return Err(SpecError::new(
                "stable Neo-Hookean elasticity requires integrator='discrete'",
            ));
        }

        // yield checks.
        if fs.stressyield[0] < 0.0 || fs.stressyield[1] < 0.0 {
            return Err(SpecError::new("yield cannot be negative"));
        }
        if fs.stressyield[1] > 0.0 && fs.elastic2d == 0 && (interpolated || (dim != 1 && dim != 2))
        {
            return Err(SpecError::new(
                "bending yield requires a 1d rod or 2d shell flex",
            ));
        }

        // nvert, rigid, centered.
        let mut centered = false;
        let mut rigid = false;
        let nvert: usize;
        if fs.vert.is_empty() {
            centered = true;
            nvert = fs.vertbody.len();
        } else {
            nvert = fs.vert.len() / 3;
            if fs.vertbody.len() == 1 {
                rigid = !interpolated;
            } else if fs.vertbody.len() != nvert {
                return Err(SpecError::new("vertbody size must be 1 or nvert"));
            }
        }
        if nvert < nvpe {
            return Err(SpecError::new("not enough vertices"));
        }

        // nnode and order/cellcount validation.
        let nnode = fs.nodebody.len();
        if nnode > 0 && fs.order == 0 {
            return Err(SpecError::new(
                "Interpolation order must be explicitly specified (dof is missing)",
            ));
        }
        if fs.order > 0 {
            if fs.cellcount[0] == 0 || fs.cellcount[1] == 0 || fs.cellcount[2] == 0 {
                return Err(SpecError::new(
                    "cellcount cannot be 0 in any dimension when interpolation order > 0",
                ));
            }
            let mut node_count = [-1_i32; 3];
            for k in 0..3 {
                if fs.cellcount[k] > 0 && fs.cellcount[k] <= (i32::MAX - 1) / fs.order {
                    node_count[k] = fs.cellcount[k] * fs.order + 1;
                }
            }
            let expected_nodes = if fs.elastic2d != 0 {
                box_surface_node_count(node_count[0], node_count[1], node_count[2])
            } else {
                grid_size(node_count)
            }
            .ok_or_else(|| {
                SpecError::new(
                    "cellcount is negative or too large, the number of nodes must fit in an int",
                )
            })?;
            if nnode != expected_nodes {
                return Err(SpecError::new(format!(
                    "number of nodes ({nnode}) does not match cellcount and dof expected ({expected_nodes})"
                )));
            }
        }

        // Check elem vertex ids.
        for &vid in &fs.elem {
            if vid < 0 || (vid as usize) >= nvert {
                return Err(SpecError::new("elem vertex id out of range"));
            }
        }

        // Texcoord checks.
        if !fs.texcoord.len().is_multiple_of(2) {
            return Err(SpecError::new("texcoord size must be even"));
        }
        if !fs.texcoord.is_empty() && fs.texcoord.len() != 2 * nvert && fs.elemtexcoord.is_empty() {
            return Err(SpecError::new(
                "two texture coordinates per vertex expected",
            ));
        }
        let mut elemtexcoord = fs.elemtexcoord.clone();
        if !elemtexcoord.is_empty() {
            if fs.texcoord.is_empty() {
                return Err(SpecError::new("elemtexcoord requires texcoord"));
            }
            if elemtexcoord.len() != nvpe * nelem {
                return Err(SpecError::new("elemtexcoord size must be (dim+1)*nelem"));
            }
            let ntexcoord = (fs.texcoord.len() / 2) as i32;
            for &tc in &elemtexcoord {
                if tc < 0 || tc >= ntexcoord {
                    return Err(SpecError::new("elemtexcoord index out of range"));
                }
            }
        }
        if elemtexcoord.is_empty() && !fs.texcoord.is_empty() {
            elemtexcoord.clone_from(&fs.elem);
        }

        // Material resolution (per-element `flex_matid`).
        if !fs.material.is_empty() && fs.material.len() != 1 && fs.material.len() != nelem {
            return Err(SpecError::new("material size must be 0, 1 or nelem"));
        }
        let mut elemmatid = vec![-1_i32; nelem];
        if !fs.material.is_empty() {
            let mut resolved = vec![-1_i32; fs.material.len()];
            for (i, mname) in fs.material.iter().enumerate() {
                if !mname.is_empty() {
                    let &mid = tree.assets.material_map.get(mname).ok_or_else(|| {
                        SpecError::new(format!("unknown material '{mname}' in flex"))
                    })?;
                    resolved[i] = mid as i32;
                }
            }
            for e in 0..nelem {
                elemmatid[e] = if resolved.len() == 1 {
                    resolved[0]
                } else {
                    resolved[e]
                };
            }
        }

        // Box-section rod radius guard (checked before gauge scaling).
        let box_minor = fs.sectionsize[0].min(fs.sectionsize[1]);
        let box_radius_ok =
            fs.radius == default_radius || (fs.radius - box_minor).abs() <= 1e-6 * box_minor.abs();
        let user_radius = fs.radius;
        let mut radius = fs.radius;

        // Resolve vertbody and nodebody references.
        let mut vertbodyid = Vec::with_capacity(fs.vertbody.len());
        for vb in &fs.vertbody {
            let &bid = tree
                .body_map
                .get(vb)
                .ok_or_else(|| SpecError::new(format!("unknown body '{vb}' in flex")))?;
            vertbodyid.push(bid as i32);
        }
        let mut nodebodyid = Vec::with_capacity(fs.nodebody.len());
        for nb in &fs.nodebody {
            let &bid = tree
                .body_map
                .get(nb)
                .ok_or_else(|| SpecError::new(format!("unknown body '{nb}' in flex")))?;
            nodebodyid.push(bid as i32);
        }

        // Check repeated vertices inside each element.
        let mut elem = fs.elem.clone();
        for e in 0..nelem {
            let mut el: Vec<i32> = elem[e * nvpe..(e + 1) * nvpe].to_vec();
            el.sort_unstable();
            for k in 0..dim as usize {
                if el[k] == el[k + 1] {
                    return Err(SpecError::new("repeated vertex in element"));
                }
            }
        }

        // Determine rigid & centered.
        if !rigid && !interpolated {
            rigid = true;
            for i in 1..vertbodyid.len() {
                if vertbodyid[i] != vertbodyid[0] {
                    rigid = false;
                    break;
                }
            }
        }
        if !centered {
            let coords = if interpolated { &fs.node } else { &fs.vert };
            centered = coords.iter().all(|&c| c == 0.0);
        }

        // Disallow joint damping on free slide-only flex vertex/node bodies.
        if !rigid {
            let bodyids = if interpolated {
                &nodebodyid
            } else {
                &vertbodyid
            };
            let mut body_count: HashMap<i32, usize> = HashMap::new();
            for &bid in bodyids {
                *body_count.entry(bid).or_insert(0) += 1;
            }
            for &bid in bodyids {
                if body_count[&bid] != 1 {
                    continue;
                }
                let pbody = &tree.bodies[bid as usize];
                if !is_free_slide_only(pbody, tree, 0) {
                    continue;
                }
                for &jid in &pbody.joint_ids {
                    let jnt = &tree.joints[jid];
                    let has_damping = (jnt.springdamper[0] > 0.0 && jnt.springdamper[1] > 0.0)
                        || jnt.damping.iter().any(|&d| d != 0.0);
                    if has_damping {
                        return Err(SpecError::new(format!(
                            "flex vertex/node body '{}' cannot have joint damping; use flex elasticity or edge damping instead",
                            pbody.name
                        )));
                    }
                }
            }
        }

        // Compute global vertex & node positions in qpos0.
        let global_positions =
            |count: usize, bodyids: &[i32], local_pos: &[f64], add_offset: bool| -> Vec<f64> {
                let mut xpos = vec![0.0; 3 * count];
                for i in 0..count {
                    let b = if bodyids.len() == 1 {
                        bodyids[0] as usize
                    } else {
                        bodyids[i] as usize
                    };
                    let body = &tree.bodies[b];
                    xpos[3 * i..3 * i + 3].copy_from_slice(&body.xpos0);
                    if add_offset && 3 * i + 2 < local_pos.len() {
                        let off = rot_vec_quat(
                            [local_pos[3 * i], local_pos[3 * i + 1], local_pos[3 * i + 2]],
                            body.xquat0,
                        );
                        xpos[3 * i] += off[0];
                        xpos[3 * i + 1] += off[1];
                        xpos[3 * i + 2] += off[2];
                    }
                }
                xpos
            };

        let vertxpos = global_positions(nvert, &vertbodyid, &fs.vert, !centered || interpolated);
        if interpolated {
            vertbodyid.clear();
            vertbodyid.resize(nvert, -1);
        }
        let nodexpos = global_positions(nnode, &nodebodyid, &fs.node, !centered);

        let (mut nodexpos_local, mut r0) = compute_unrotated_node_positions(
            &nodexpos,
            nnode,
            interpolated,
            fs.elastic2d,
            fs.cellcount,
            fs.order,
            &[],
        )?;

        // Reorder tetrahedra so right-handed faces (0,1,2),(0,2,3),(0,3,1),(1,3,2) face outward.
        if dim == 3 {
            for e in 0..nelem {
                let base = 4 * e;
                let v0 = elem[base] as usize;
                let v1 = elem[base + 1] as usize;
                let v2 = elem[base + 2] as usize;
                let v3 = elem[base + 3] as usize;
                let v01 = [
                    vertxpos[3 * v1] - vertxpos[3 * v0],
                    vertxpos[3 * v1 + 1] - vertxpos[3 * v0 + 1],
                    vertxpos[3 * v1 + 2] - vertxpos[3 * v0 + 2],
                ];
                let v02 = [
                    vertxpos[3 * v2] - vertxpos[3 * v0],
                    vertxpos[3 * v2 + 1] - vertxpos[3 * v0 + 1],
                    vertxpos[3 * v2 + 2] - vertxpos[3 * v0 + 2],
                ];
                let v03 = [
                    vertxpos[3 * v3] - vertxpos[3 * v0],
                    vertxpos[3 * v3 + 1] - vertxpos[3 * v0 + 1],
                    vertxpos[3 * v3 + 2] - vertxpos[3 * v0 + 2],
                ];
                let nrm = cross3(v01, v02);
                if dot3(nrm, v03) > 0.0 {
                    elem.swap(base + 1, base + 2);
                    if !elemtexcoord.is_empty() {
                        elemtexcoord.swap(base + 1, base + 2);
                    }
                }
            }
        }

        // Extract unique edges and per-element edge indices.
        let num_el_edges = K_NUM_EDGES[(dim - 1) as usize];
        let mut edgeidx = vec![0_i32; nelem * num_el_edges];
        let mut edge: Vec<(i32, i32)> = Vec::new();
        let mut edge_map: HashMap<(i32, i32), i32> = HashMap::new();
        for f in 0..nelem {
            let v = &elem[f * nvpe..(f + 1) * nvpe];
            for e in 0..num_el_edges {
                let a = v[ELEDGE[(dim - 1) as usize][e][0] as usize];
                let b = v[ELEDGE[(dim - 1) as usize][e][1] as usize];
                let pair = if a < b { (a, b) } else { (b, a) };
                if let Some(&idx) = edge_map.get(&pair) {
                    edgeidx[f * num_el_edges + e] = idx;
                } else {
                    let idx = edge.len() as i32;
                    edge.push(pair);
                    edge_map.insert(pair, idx);
                    edgeidx[f * num_el_edges + e] = idx;
                }
            }
        }
        let nedge = edge.len();

        // Flap stencils for 2D flexes (`D-FLEX-BEND-NONMANIFOLD` rejects non-manifold bending edges).
        let reject_nonmanifold =
            dim == 2 && fs.young > 0.0 && (fs.elastic2d == 1 || fs.elastic2d == 3) && !interpolated;
        let flaps = if dim == 2 {
            create_flap_stencil(&elem, &edgeidx, reject_nonmanifold)?
        } else {
            Vec::new()
        };

        // Elasticity compilation.
        if fs.shear < 0.0 {
            return Err(SpecError::new("shear modulus must be non-negative"));
        }
        let mut stiffness: Vec<f64> = Vec::new();
        let mut bending: Vec<f64> = Vec::new();

        if fs.young > 0.0 {
            if fs.poisson < 0.0 || fs.poisson >= 0.5 {
                return Err(SpecError::new("Poisson ratio must be in [0, 0.5)"));
            }
            if fs.shear > 0.0 && !interpolated && dim == 2 && fs.elastic2d >= 2 {
                if fs.stressyield[0] > 0.0 {
                    return Err(SpecError::new(
                        "shear modulus of a 2d flex is not supported with stretching yield",
                    ));
                }
                if fs.texcoord.is_empty() {
                    return Err(SpecError::new(
                        "shear modulus of a 2d flex requires texcoord, which defines the material axes",
                    ));
                }
            }

            // Disallow mocap attachments for elastic 2D/3D flexes and damped 1D rods.
            if !rigid && !interpolated && (dim > 1 || fs.damping > 0.0) {
                for &bid in &vertbodyid {
                    let mut cur = bid as usize;
                    loop {
                        if tree.bodies[cur].mocap {
                            return Err(SpecError::new(format!(
                                "flex elasticity does not support mocap attachments, body '{}'",
                                tree.bodies[cur].name
                            )));
                        }
                        if cur == 0 {
                            break;
                        }
                        cur = tree.bodies[cur].parentid;
                    }
                }
            }

            if !interpolated && dim > 1 {
                stiffness = vec![0.0; (if dim == 3 { 24 } else { 21 }) * nelem];
            }

            // Geometrically nonlinear 2D/3D elasticity.
            let mut nsliver = 0_usize;
            let mut sliver_ratio = 1.0_f64;
            if !interpolated {
                for t in 0..nelem {
                    if dim == 2 && fs.elastic2d >= 2 && fs.thickness > 0.0 {
                        let v = &elem[3 * t..3 * t + 3];
                        let frame = if fs.shear > 0.0 {
                            let Some(fr) = material_frame_2d(
                                &vertxpos,
                                v,
                                &fs.texcoord,
                                &elemtexcoord[3 * t..3 * t + 3],
                            ) else {
                                return Err(SpecError::new(format!(
                                    "degenerate triangle or texcoord in element {t}, cannot define the material axes"
                                )));
                            };
                            Some(fr)
                        } else {
                            None
                        };
                        compute_stiffness_2d(
                            &mut stiffness,
                            &vertxpos,
                            v,
                            t,
                            fs.young,
                            fs.poisson,
                            fs.thickness,
                            fs.shear,
                            frame,
                        );
                        if !rigid {
                            let ratio = metric_eigenvalue_ratio(&stiffness[21 * t..21 * t + 6]);
                            if ratio < f64::from(f32::EPSILON) {
                                nsliver += 1;
                                sliver_ratio = sliver_ratio.min(ratio);
                            }
                        }
                    } else if dim == 3 {
                        if fs.elastic3d == 1 {
                            compute_snh(
                                &mut stiffness,
                                &vertxpos,
                                &elem[4 * t..4 * t + 4],
                                t,
                                fs.young,
                                fs.poisson,
                            );
                        } else {
                            compute_stiffness_3d(
                                &mut stiffness,
                                &vertxpos,
                                &elem[4 * t..4 * t + 4],
                                t,
                                fs.young,
                                fs.poisson,
                            );
                        }
                    }
                }
            }
            if nsliver > 0 {
                out.warnings.push(format!(
                    "flex '{}' has sliver triangles ({nsliver} of {nelem}), whose stretching stiffness is too ill-conditioned for single precision (smallest eigenvalue ratio {sliver_ratio:.3e})",
                    fs.name
                ));
            }

            // 1D rod bending and torsion (non-interpolated, non-rigid).
            if dim == 1 && !interpolated && !rigid {
                let (i1, i2, j_tor, psi0) = match fs.section {
                    FlexSection::Circle => {
                        if radius <= 0.0 {
                            return Err(SpecError::new(
                                "1D flex elasticity with circle section requires positive radius",
                            ));
                        }
                        let i1 = pi * radius.powi(4) / 4.0;
                        (i1, i1, 2.0 * i1, 0.0)
                    }
                    FlexSection::Box => {
                        if fs.sectionsize[0] <= 0.0 || fs.sectionsize[1] <= 0.0 {
                            return Err(SpecError::new(
                                "1D flex elasticity with box section requires positive sectionsize",
                            ));
                        }
                        let a = fs.sectionsize[0].max(fs.sectionsize[1]);
                        let b = fs.sectionsize[0].min(fs.sectionsize[1]);
                        let i1 = 4.0 * a * b * b * b / 3.0;
                        let i2 = 4.0 * b * a * a * a / 3.0;
                        let j_tor = a
                            * b
                            * b
                            * b
                            * (16.0 / 3.0 - 3.36 * (b / a) * (1.0 - (b / a).powi(4) / 12.0));
                        let psi0 = if fs.sectionsize[0] < fs.sectionsize[1] {
                            -b
                        } else {
                            b
                        };
                        if !box_radius_ok {
                            return Err(SpecError::new(format!(
                                "1D flex with box section uses the minor half-size of sectionsize as radius; remove radius or set it to that value ({box_minor}, got {user_radius})"
                            )));
                        }
                        radius = b;
                        (i1, i2, j_tor, psi0)
                    }
                };

                let is_twist_body = |jid: usize| -> bool {
                    let bid = tree.joints[jid].bodyid;
                    let body = &tree.bodies[bid];
                    body.parentid == 0
                        && body.joint_ids.len() == 1
                        && body.geom_ids.is_empty()
                        && body.child_body_ids.is_empty()
                };
                let mut has_twist = false;
                if !fs.name.is_empty() {
                    for suffix in ["_twist", "_twist_0", "_twist_1"] {
                        let jname = format!("{}{suffix}", fs.name);
                        if let Some(&jid) = tree.joint_map.get(&jname)
                            && is_twist_body(jid)
                        {
                            has_twist = true;
                        }
                    }
                }
                let der_chain = fs.section == FlexSection::Box || has_twist;
                let preferred_start = elem.first().copied().unwrap_or(-1);
                let g_mod = if fs.shear > 0.0 {
                    fs.shear
                } else {
                    fs.young / (2.0 * (1.0 + fs.poisson))
                };

                bending = compute_rod_bending(
                    &vertxpos,
                    nvert,
                    &edge,
                    fs.young * i1,
                    fs.young * i2,
                    g_mod * j_tor,
                    psi0,
                    der_chain,
                    preferred_start,
                )
                .map_err(|bad| {
                    SpecError::new(format!("degenerate 1D flex hinge at vertex {bad}"))
                })?;
                if bending.first().copied().unwrap_or(0.0) == 0.0 {
                    bending.clear();
                }

                // Open-chain DER validation and per-edge twist joint binding.
                if der_chain {
                    let nhinge = if bending.is_empty() {
                        0
                    } else {
                        bending[0] as usize
                    };
                    let mut open_chain = nhinge > 0 && edge.len() == nhinge + 1;
                    for h in 0..nhinge {
                        if !open_chain {
                            break;
                        }
                        let hinge = &bending[1 + MJ_ROD_HINGE_SIZE * h..];
                        if hinge[3] >= 0.0 {
                            open_chain = false;
                            break;
                        }
                        if h > 0 {
                            let prev = &bending[1 + MJ_ROD_HINGE_SIZE * (h - 1)..];
                            if (hinge[0] as i32) != (prev[1] as i32)
                                || (hinge[1] as i32) != (prev[2] as i32)
                            {
                                open_chain = false;
                            }
                        }
                    }
                    if open_chain {
                        let first = &bending[1..];
                        let last = &bending[1 + MJ_ROD_HINGE_SIZE * (nhinge - 1)..];
                        if (last[1] as i32) == (first[0] as i32)
                            || (last[2] as i32) == (first[0] as i32)
                        {
                            open_chain = false;
                        }
                    }
                    if fs.section == FlexSection::Box && !open_chain {
                        return Err(SpecError::new(
                            "1D flex elasticity with box section requires an open chain",
                        ));
                    }

                    let mut nbound = 0_usize;
                    if open_chain {
                        let last = &bending[1 + MJ_ROD_HINGE_SIZE * (nhinge - 1)..];
                        let root_clamped =
                            vertbodyid[bending[1] as usize] == vertbodyid[bending[2] as usize];
                        let tail_clamped = nhinge >= 2
                            && vertbodyid[last[1] as usize] == vertbodyid[last[2] as usize];
                        let e_start = usize::from(root_clamped);
                        let e_end = if tail_clamped { nhinge - 1 } else { nhinge };

                        let twist_name = |e: usize| -> String {
                            if e < nhinge {
                                format!("{}_twist_{e}", fs.name)
                            } else {
                                format!("{}_twist", fs.name)
                            }
                        };

                        if !fs.name.is_empty() {
                            let mut twist_id = vec![-1_i32; nhinge + 1];
                            for e in 0..=nhinge {
                                let jname = twist_name(e);
                                let Some(&jid) = tree.joint_map.get(&jname) else {
                                    continue;
                                };
                                if !is_twist_body(jid) {
                                    continue;
                                }
                                if tree.joints[jid].kind != JointType::Hinge {
                                    return Err(SpecError::new(format!(
                                        "1D flex twist joint '{jname}' must be a hinge"
                                    )));
                                }
                                if e < e_start || e > e_end {
                                    return Err(SpecError::new(format!(
                                        "1D flex twist joint '{jname}' given for an edge clamped by its pinned vertices"
                                    )));
                                }
                                twist_id[e] = jid as i32;
                                nbound += 1;
                            }
                            if nbound > 0 {
                                for e in e_start..=e_end {
                                    if twist_id[e] < 0 {
                                        return Err(SpecError::new(format!(
                                            "1D flex with per-edge twist joints is missing joint '{}'",
                                            twist_name(e)
                                        )));
                                    }
                                }
                                if e_start == 0 && twist_id[0] != twist_id[1] - 1 {
                                    return Err(SpecError::new(format!(
                                        "1D flex twist joint '{}' must immediately precede the twist joint of the second edge",
                                        twist_name(0)
                                    )));
                                }
                                for e in 1..=nhinge {
                                    bending[1 + MJ_ROD_HINGE_SIZE * (e - 1) + 7] =
                                        f64::from(twist_id[e]);
                                }
                            }
                        }

                        if fs.section == FlexSection::Box && nbound == 0 {
                            if fs.name.is_empty() {
                                return Err(SpecError::new(
                                    "1D flex elasticity with box section requires a named flex with per-edge twist joints",
                                ));
                            }
                            let needed = if e_start == e_end {
                                twist_name(e_start)
                            } else {
                                format!("{}, ..., {}", twist_name(e_start), twist_name(e_end))
                            };
                            return Err(SpecError::new(format!(
                                "1D flex elasticity with box section requires per-edge twist joints {needed}"
                            )));
                        }
                    }
                }
            }

            // 2D shell bending (non-interpolated).
            if dim == 2 && (fs.elastic2d == 1 || fs.elastic2d == 3) && !interpolated {
                let rigidity =
                    fs.young * fs.thickness.powi(3) / (12.0 * (1.0 - fs.poisson * fs.poisson));
                bending =
                    compute_shell_bending(&vertxpos, &elem, &edgeidx, &flaps, rigidity, fs.poisson);
                if fs.stressyield[1] > 0.0 && !stiffness.is_empty() {
                    stiffness[6] = fs.thickness;
                }
            }
        }

        // Shell fragments & 3D element layers.
        let (shell, elemlayer) = create_shell(dim, nelem, &elem);

        // FCM occupancy and subcell quadrature weights (volume interpolated mode).
        let mut cell_empty: Vec<bool> = Vec::new();
        let mut cell_alphas: Vec<Vec<f64>> = Vec::new();
        if interpolated && fs.elastic2d == 0 && grid_size(fs.cellcount).is_some_and(|n| n >= 1) {
            let mut vertxpos_local = vec![0.0; 3 * nvert];
            for j in 0..nvert {
                let p = mul_vec_mat_row(
                    [vertxpos[3 * j], vertxpos[3 * j + 1], vertxpos[3 * j + 2]],
                    &r0,
                );
                vertxpos_local[3 * j..3 * j + 3].copy_from_slice(&p);
            }
            let mut minmax = [maxv, maxv, maxv, -maxv, -maxv, -maxv];
            for i in 0..nnode {
                for k in 0..3 {
                    minmax[k] = minmax[k].min(nodexpos_local[3 * i + k]);
                    minmax[k + 3] = minmax[k + 3].max(nodexpos_local[3 * i + k]);
                }
            }
            let fcm = compute_cell_empty(
                fs.cellcount,
                fs.order,
                &vertxpos_local,
                &elem,
                nelem,
                dim,
                minmax,
            )?;
            cell_empty = fcm.cell_empty;
            cell_alphas = fcm.cell_alphas;

            let (nl, r_new) = compute_unrotated_node_positions(
                &nodexpos,
                nnode,
                interpolated,
                fs.elastic2d,
                fs.cellcount,
                fs.order,
                &cell_empty,
            )?;
            nodexpos_local = nl;
            r0 = r_new;
        }

        // Disallow joints on ancestor bodies of an unpinned 3-slider flex.
        if !rigid {
            let mut common_parent: Option<usize> = None;
            let mut all_free_sliders = true;
            let mut num_active = 0_usize;
            let mut check_body = |bid: i32| -> bool {
                if bid <= 0 {
                    all_free_sliders = false;
                    return false;
                }
                let pbody = &tree.bodies[bid as usize];
                if !is_free_slide_only(pbody, tree, 3) {
                    all_free_sliders = false;
                    return false;
                }
                let par = pbody.parentid;
                if let Some(cp) = common_parent {
                    if cp != par {
                        all_free_sliders = false;
                        return false;
                    }
                } else {
                    common_parent = Some(par);
                }
                num_active += 1;
                true
            };

            if !interpolated || fs.elastic2d != 0 {
                let bodyids = if interpolated {
                    &nodebodyid
                } else {
                    &vertbodyid
                };
                for &bid in bodyids {
                    if !check_body(bid) {
                        break;
                    }
                }
            } else {
                let cx = fs.cellcount[0] as usize;
                let cy = fs.cellcount[1] as usize;
                let cz = fs.cellcount[2] as usize;
                let ord = fs.order as usize;
                let nx = cx * ord + 1;
                let ny = cy * ord + 1;
                let nz = cz * ord + 1;
                'slider_check: for gi in 0..nx {
                    for gj in 0..ny {
                        for gk in 0..nz {
                            if node_in_empty_cells(fs.cellcount, fs.order, &cell_empty, gi, gj, gk)
                            {
                                continue;
                            }
                            if !check_body(nodebodyid[gi * ny * nz + gj * nz + gk]) {
                                break 'slider_check;
                            }
                        }
                    }
                }
            }

            if all_free_sliders
                && num_active > 0
                && let Some(mut anc) = common_parent
            {
                while anc > 0 {
                    if !tree.bodies[anc].joint_ids.is_empty() {
                        return Err(SpecError::new(format!(
                            "body '{}' has joints but no flex vertices/nodes are pinned to it",
                            tree.bodies[anc].name
                        )));
                    }
                    anc = tree.bodies[anc].parentid;
                }
            }
        }

        // Detect `FlexStrain` equality referencing this flex.
        let has_strain_eq = spec
            .equalities
            .iter()
            .any(|eq| eq.kind == EqualityType::FlexStrain && eq.name1 == fs.name);

        // Interpolated elasticity (coarse shell cage vs linear volume FEM).
        let mut vertnode: Vec<i32> = Vec::new();
        let mut vertweight: Vec<f64> = Vec::new();
        let mut cage_diag: Vec<bool> = Vec::new();
        let mut cage_elem: Vec<i32> = Vec::new();

        if interpolated && fs.elastic2d != 0 {
            if fs.order > 1 {
                return Err(SpecError::new(
                    "quadratic interpolation is not supported with elastic2d; use dof='trilinear' with a finer cellcount",
                ));
            }
            if has_strain_eq {
                return Err(SpecError::new(format!(
                    "flex strain equality is not supported for interpolated shell flex '{}'; use elastic2d='both' instead",
                    fs.name
                )));
            }
            let nx = (fs.cellcount[0] * fs.order + 1) as usize;
            let ny = (fs.cellcount[1] * fs.order + 1) as usize;
            let nz = (fs.cellcount[2] * fs.order + 1) as usize;

            let (_grid_to_cage, cage_quads) = build_box_surface_quads(nx, ny, nz);
            let tri_cage = triangulate_cage(fs.cellcount, &nodexpos, &cage_quads);
            cage_diag = tri_cage.cage_diag;
            cage_elem = tri_cage.cage_elem;
            let nctri = cage_elem.len() / 3;

            stiffness.clear();
            bending.clear();

            if fs.young > 0.0 && fs.thickness > 0.0 {
                if (fs.elastic2d & 2) != 0 {
                    if fs.shear > 0.0 && fs.stressyield[0] > 0.0 {
                        return Err(SpecError::new(
                            "shear modulus of a 2d flex is not supported with stretching yield",
                        ));
                    }
                    stiffness = vec![0.0; 21 * nctri];
                    for t in 0..nctri {
                        let v = &cage_elem[3 * t..3 * t + 3];
                        if compute_volume_2d(&nodexpos, v).abs() <= minv {
                            continue;
                        }
                        let mut frame: Option<([f64; 3], [f64; 3])> = None;
                        if fs.shear > 0.0 {
                            let q = cage_quads[tri_cage.tri_quad_id[t]];
                            let p0 = [
                                nodexpos[3 * q[0]],
                                nodexpos[3 * q[0] + 1],
                                nodexpos[3 * q[0] + 2],
                            ];
                            let p1 = [
                                nodexpos[3 * q[1]],
                                nodexpos[3 * q[1] + 1],
                                nodexpos[3 * q[1] + 2],
                            ];
                            let p2 = [
                                nodexpos[3 * q[2]],
                                nodexpos[3 * q[2] + 1],
                                nodexpos[3 * q[2] + 2],
                            ];
                            let p3 = [
                                nodexpos[3 * q[3]],
                                nodexpos[3 * q[3] + 1],
                                nodexpos[3 * q[3] + 2],
                            ];
                            let mut t1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                            let t2 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
                            let mut nrm = cross3(t1, t2);
                            let l1 = norm_vec(&mut t1);
                            let ln = norm_vec(&mut nrm);
                            if l1 > minv && ln > minv {
                                let d1 = t1;
                                let mut d2 = cross3(nrm, d1);
                                norm_vec(&mut d2);
                                frame = Some((d1, d2));
                            } else {
                                let e1 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                                let mut nrm2 = cross3(t1, e1);
                                if l1 > minv && norm_vec(&mut nrm2) > minv {
                                    let d1 = t1;
                                    let mut d2 = cross3(nrm2, d1);
                                    norm_vec(&mut d2);
                                    frame = Some((d1, d2));
                                }
                            }
                        }
                        compute_stiffness_2d(
                            &mut stiffness,
                            &nodexpos,
                            v,
                            t,
                            fs.young,
                            fs.poisson,
                            fs.thickness,
                            if frame.is_some() { fs.shear } else { 0.0 },
                            frame,
                        );
                        if stiffness[21 * t..21 * (t + 1)]
                            .iter()
                            .any(|x| !x.is_finite())
                        {
                            stiffness[21 * t..21 * (t + 1)].fill(0.0);
                        }
                    }
                }
                if (fs.elastic2d & 1) != 0 {
                    let rigidity =
                        fs.young * fs.thickness.powi(3) / (12.0 * (1.0 - fs.poisson * fs.poisson));
                    bending = compute_shell_bending(
                        &nodexpos,
                        &cage_elem,
                        &tri_cage.cage_elemedge,
                        &tri_cage.flaps,
                        rigidity,
                        fs.poisson,
                    );
                    if fs.stressyield[1] > 0.0 {
                        if stiffness.is_empty() {
                            stiffness = vec![0.0; 21 * nctri];
                        }
                        stiffness[6] = fs.thickness;
                    }
                }
            }
        } else if interpolated && (has_strain_eq || fs.young > 0.0) {
            let k_young = if has_strain_eq { 1e1 } else { fs.young };
            let k_poisson = if has_strain_eq { 0.3 } else { fs.poisson };

            let cx = fs.cellcount[0] as usize;
            let cy = fs.cellcount[1] as usize;
            let cz = fs.cellcount[2] as usize;
            let ord = fs.order as usize;
            let ny_global = cy * ord + 1;
            let nz_global = cz * ord + 1;
            let npe = (ord + 1).pow(3);
            let nelem_fe = cx * cy * cz;
            let ndof_elem = 3 * npe;
            let stride = ndof_elem * ndof_elem;

            stiffness = vec![0.0; nelem_fe * stride];
            let mut k_full_cell: Option<Vec<f64>> = None;
            let mut out_full_cell: Option<Vec<f64>> = None;

            for fe in 0..nelem_fe {
                if !cell_empty.is_empty() && cell_empty[fe] {
                    continue;
                }
                let ci = fe / (cy * cz);
                let cj = (fe / cz) % cy;
                let ck = fe % cz;

                let mut elem_pos = vec![0.0; 3 * npe];
                let mut local = 0_usize;
                for li in 0..=ord {
                    for lj in 0..=ord {
                        for lk in 0..=ord {
                            let gi = ci * ord + li;
                            let gj = cj * ord + lj;
                            let gk = ck * ord + lk;
                            let global = gi * ny_global * nz_global + gj * nz_global + gk;
                            elem_pos[3 * local..3 * local + 3]
                                .copy_from_slice(&nodexpos_local[3 * global..3 * global + 3]);
                            local += 1;
                        }
                    }
                }

                let alphas = cell_alphas
                    .get(fe)
                    .filter(|a| !a.is_empty())
                    .map(Vec::as_slice);
                let k_elem = if let Some(a_slice) = alphas {
                    let mut ke = vec![0.0; stride];
                    compute_linear_stiffness(
                        &mut ke,
                        &elem_pos,
                        k_young,
                        k_poisson,
                        ord,
                        Some(a_slice),
                    )?;
                    ke
                } else {
                    if k_full_cell.is_none() {
                        let mut ke = vec![0.0; stride];
                        compute_linear_stiffness(
                            &mut ke, &elem_pos, k_young, k_poisson, ord, None,
                        )?;
                        k_full_cell = Some(ke);
                    }
                    k_full_cell.as_ref().expect("cached full cell").clone()
                };

                let dst = &mut stiffness[fe * stride..(fe + 1) * stride];
                if has_strain_eq {
                    dst.fill(0.0);
                    if alphas.is_none() {
                        if out_full_cell.is_none() {
                            let mut eig = vec![0.0; stride];
                            eigendecompose_stiffness(&k_elem, &mut eig, ndof_elem);
                            out_full_cell = Some(eig);
                        }
                        dst.copy_from_slice(out_full_cell.as_ref().expect("cached eig"));
                    } else {
                        eigendecompose_stiffness(&k_elem, dst, ndof_elem);
                    }
                } else {
                    dst.copy_from_slice(&k_elem);
                }
            }
        }

        // Dynamic flex BVH.
        let bvh = create_flex_bvh(
            dim,
            nelem,
            &elem,
            &elemlayer,
            fs.activelayers,
            radius,
            &vertxpos,
            &mut out.warnings,
        );

        // Compute `size`, `vert0`, `vertcell`, and shell-cage bindings.
        let mut size = [0.0_f64; 3];
        let mut vert0 = vec![0.0_f64; 3 * nvert];
        let mut vertcell = vec![-1_i32; nvert];

        if interpolated && fs.elastic2d == 0 && nnode > 0 {
            let mut vertxpos_local = vec![0.0; 3 * nvert];
            for j in 0..nvert {
                let p = mul_vec_mat_row(
                    [vertxpos[3 * j], vertxpos[3 * j + 1], vertxpos[3 * j + 2]],
                    &r0,
                );
                vertxpos_local[3 * j..3 * j + 3].copy_from_slice(&p);
            }
            let mut lo = [1e30_f64; 3];
            let mut hi = [-1e30_f64; 3];
            for i in 0..nnode {
                for k in 0..3 {
                    lo[k] = lo[k].min(nodexpos_local[3 * i + k]);
                    hi[k] = hi[k].max(nodexpos_local[3 * i + k]);
                }
            }
            for k in 0..3 {
                size[k] = 0.5 * (hi[k] - lo[k]);
            }
            for j in 0..nvert {
                for k in 0..3 {
                    let extent = hi[k] - lo[k];
                    if extent > minv {
                        vert0[3 * j + k] = (vertxpos_local[3 * j + k] - lo[k]) / extent;
                    } else {
                        vert0[3 * j + k] = 0.5;
                    }
                }
            }
            let cellempty_opt = (!cell_empty.is_empty()).then_some(cell_empty.as_slice());
            for j in 0..nvert {
                let coord = [
                    f64_to_real(vert0[3 * j]),
                    f64_to_real(vert0[3 * j + 1]),
                    f64_to_real(vert0[3 * j + 2]),
                ];
                vertcell[j] = flex_active_cell(&coord, &fs.cellcount, cellempty_opt);
            }
        } else {
            // `D-FLEX-NO-ACTIVE`: when `bvh.nbvh == 0` (e.g. `dim == 3 && activelayers == 0`),
            // compute center and half-extents directly from `vertxpos` instead of indexing `bvh.aabb`.
            let (center, half_size) = if bvh.nbvh > 0 {
                (
                    [
                        real_to_f64(bvh.aabb[0]),
                        real_to_f64(bvh.aabb[1]),
                        real_to_f64(bvh.aabb[2]),
                    ],
                    [
                        real_to_f64(bvh.aabb[3]) - radius,
                        real_to_f64(bvh.aabb[4]) - radius,
                        real_to_f64(bvh.aabb[5]) - radius,
                    ],
                )
            } else {
                let mut lo = [vertxpos[0], vertxpos[1], vertxpos[2]];
                let mut hi = lo;
                for j in 1..nvert {
                    for k in 0..3 {
                        lo[k] = lo[k].min(vertxpos[3 * j + k]);
                        hi[k] = hi[k].max(vertxpos[3 * j + k]);
                    }
                }
                (
                    [
                        0.5 * (lo[0] + hi[0]),
                        0.5 * (lo[1] + hi[1]),
                        0.5 * (lo[2] + hi[2]),
                    ],
                    [
                        0.5 * (hi[0] - lo[0]),
                        0.5 * (hi[1] - lo[1]),
                        0.5 * (hi[2] - lo[2]),
                    ],
                )
            };
            size = half_size;
            for j in 0..nvert {
                for k in 0..3 {
                    if size[k] > minv {
                        vert0[3 * j + k] =
                            (vertxpos[3 * j + k] - center[k]) / (2.0 * size[k]) + 0.5;
                    } else {
                        vert0[3 * j + k] = 0.5;
                    }
                }
            }
            if interpolated && fs.elastic2d != 0 && nnode > 0 {
                let (vn, vw, vc) =
                    bind_vertices_to_cage(&vertxpos, nvert, &nodexpos, nnode, &cage_elem);
                vertnode = vn;
                vertweight = vw;
                vertcell = vc;
            }
        }

        out.flexes.push(CompiledFlex {
            name: fs.name.clone(),
            contype: fs.contype,
            conaffinity: fs.conaffinity,
            condim: fs.condim,
            priority: fs.priority,
            solref: fs.solref,
            solimp: fs.solimp,
            friction: fs.friction,
            margin: fs.margin,
            gap: fs.gap,
            adhesion: fs.adhesion,
            adhesionside: fs.adhesionside,
            dim,
            radius,
            size,
            flatskin: fs.flatskin,
            selfcollide: fs.selfcollide,
            passive: fs.passive,
            activelayers: fs.activelayers,
            group: fs.group,
            edgestiffness: fs.edgestiffness,
            edgedamping: fs.edgedamping,
            rgba: fs.rgba,
            young: fs.young,
            damping: fs.damping,
            thickness: fs.thickness,
            stressyield: fs.stressyield,
            elastic2d: fs.elastic2d,
            cellcount: fs.cellcount,
            order: fs.order,
            interpolated,
            rigid,
            centered,
            has_strain_eq,
            nvert,
            nnode,
            nedge,
            nelem,
            vertbodyid,
            nodebodyid,
            vert: fs.vert.clone(),
            node: fs.node.clone(),
            vert0,
            node0: nodexpos_local,
            vertcell,
            elem,
            elemmatid,
            elemlayer,
            edgeidx,
            edge,
            flaps,
            shell,
            texcoord: fs.texcoord.clone(),
            elemtexcoord,
            stiffness,
            bending,
            cell_empty,
            cage_diag,
            vertnode,
            vertweight,
            bvh,
        });
    }

    // Cross-flex check: disallow free slide-only bodies on empty-cell-only volumetric nodes
    // (multiple flexes may share a cage, matching `user_flexcomp.cc:4760-4819`).
    if !out.flexes.is_empty() {
        let mut supported_bodies: HashSet<i32> = HashSet::new();
        for f in &out.flexes {
            if !f.interpolated || f.rigid {
                for &bid in &f.vertbodyid {
                    supported_bodies.insert(bid);
                }
                for &bid in &f.nodebodyid {
                    supported_bodies.insert(bid);
                }
                continue;
            }
            if f.elastic2d != 0 {
                for &bid in &f.nodebodyid {
                    supported_bodies.insert(bid);
                }
                continue;
            }
            let cx = f.cellcount[0] as usize;
            let cy = f.cellcount[1] as usize;
            let cz = f.cellcount[2] as usize;
            let ord = f.order as usize;
            let nx = cx * ord + 1;
            let ny = cy * ord + 1;
            let nz = cz * ord + 1;

            let mut body_count: HashMap<i32, usize> = HashMap::new();
            for &bid in &f.nodebodyid {
                *body_count.entry(bid).or_insert(0) += 1;
            }
            for (&bid, &cnt) in &body_count {
                if cnt > 1 {
                    supported_bodies.insert(bid);
                }
            }
            for gi in 0..nx {
                for gj in 0..ny {
                    for gk in 0..nz {
                        let idx = gi * ny * nz + gj * nz + gk;
                        if !node_in_empty_cells(f.cellcount, f.order, &f.cell_empty, gi, gj, gk) {
                            supported_bodies.insert(f.nodebodyid[idx]);
                        }
                    }
                }
            }
        }

        for f in &out.flexes {
            if !f.interpolated || f.rigid || f.elastic2d != 0 {
                continue;
            }
            let cx = f.cellcount[0] as usize;
            let cy = f.cellcount[1] as usize;
            let cz = f.cellcount[2] as usize;
            let ord = f.order as usize;
            let nx = cx * ord + 1;
            let ny = cy * ord + 1;
            let nz = cz * ord + 1;
            for gi in 0..nx {
                for gj in 0..ny {
                    for gk in 0..nz {
                        let idx = gi * ny * nz + gj * nz + gk;
                        let bid = f.nodebodyid[idx];
                        if bid > 0
                            && !supported_bodies.contains(&bid)
                            && is_free_slide_only(&tree.bodies[bid as usize], tree, 0)
                        {
                            return Err(SpecError::new(format!(
                                "volumetric flex '{}' has unpinned node {idx} in empty cell with free DOFs",
                                f.name
                            )));
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}
