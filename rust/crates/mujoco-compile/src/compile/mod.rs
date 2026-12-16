// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Complete `MjSpec -> MjModel` compiler (`src/user/user_model.cc` port).
//!
//! Compiles an [`MjSpec`] (with optional [`MjVfs`]) through tree/asset resolution, non-tree object
//! compilation, exact CSR sparsity construction, `MjModel` allocation, `set_compiled_const`,
//! automatic spring-damper & lengthrange passes, and one validation step.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

pub(crate) mod objects;
pub(crate) mod tree;

use std::collections::HashSet;

use mujoco_engine::core_util::{body_lca, merge_chain, wrap_body_id};
use mujoco_engine::lengthrange::set_length_range;
use mujoco_engine::setconst::set_compiled_const;
use mujoco_engine::sparse::{make_b_sparse, make_dof_dof_maps, make_dof_dof_sparse};
use mujoco_engine::step::step;
use mujoco_engine::support::{normalize_quat, reset_data, set_totalmass, try_make_data};
use mujoco_types::{
    DisableFlags, EnableFlags, EqualityType, GainType, JointType, LrMode, MJ_LOAD_MULTIPLE,
    MJ_MINVAL, MJ_NBIAS, MJ_NDISTCOEF, MJ_NDYN, MJ_NEQDATA, MJ_NFLUID, MJ_NGAIN, MJ_NIMP, MJ_NPOLY,
    MJ_NREF, MJ_NSENS, MJ_NTEXROLE, MjModel, MjModelSizes, MjSize, Real, SameFrame, SleepPolicy,
    TendonType, TrnType, WrapType, f64_to_real, hash_string, real_to_f64,
};

use crate::defaults::{SpecError, check_tree_depth, discard_visual, fuse_static};
use crate::flex::{CompiledFlexes, K_NUM_EDGES, compile_flexes};
use crate::spec::{KeySpec, MjSpec, USER_EPS, is_defined, norm_vec};
use crate::vfs::MjVfs;

pub(crate) use objects::CompiledObjects;
pub use objects::history_buffer_size;
pub(crate) use tree::{CompiledBody, CompiledTree, compile_tree, resolve_tree_inertials};

/// Result of compiling an [`MjSpec`] into a runtime [`MjModel`].
#[derive(Clone, Debug)]
pub struct CompileOutput {
    /// Compiled runtime simulation model ready for `mujoco-engine`.
    pub model: MjModel,
    /// Non-fatal compiler warnings emitted during compilation.
    pub warnings: Vec<String>,
}

const FRAME_EPS: f64 = 1e-6;

#[inline]
fn is_null_pose(pos: [f64; 3], quat: Option<[f64; 4]>) -> bool {
    if pos[0].abs() >= FRAME_EPS || pos[1].abs() >= FRAME_EPS || pos[2].abs() >= FRAME_EPS {
        return false;
    }
    if let Some(q) = quat {
        let plus = (q[0] - 1.0).abs() < FRAME_EPS
            && q[1].abs() < FRAME_EPS
            && q[2].abs() < FRAME_EPS
            && q[3].abs() < FRAME_EPS;
        let minus = (q[0] + 1.0).abs() < FRAME_EPS
            && q[1].abs() < FRAME_EPS
            && q[2].abs() < FRAME_EPS
            && q[3].abs() < FRAME_EPS;
        return plus || minus;
    }
    true
}

fn simple_body_level(body: &CompiledBody, tree: &CompiledTree) -> u8 {
    let mut rotfound = false;
    let mut slidemask = 0_u8;
    for &jid in &body.joint_ids {
        let pj = &tree.joints[jid];
        if rotfound || !is_null_pose(pj.pos, None) {
            return 0;
        }
        if pj.kind == JointType::Free {
            return 1;
        }
        if pj.kind == JointType::Ball {
            rotfound = true;
            continue;
        }
        let axismask = u8::from(pj.axis[0].abs() > USER_EPS)
            | (u8::from(pj.axis[1].abs() > USER_EPS) << 1)
            | (u8::from(pj.axis[2].abs() > USER_EPS) << 2);
        if axismask != 1 && axismask != 2 && axismask != 4 {
            return 0;
        }
        if pj.kind == JointType::Slide {
            if (slidemask & axismask) != 0 {
                return 0;
            }
            slidemask |= axismask;
        } else if pj.kind == JointType::Hinge {
            rotfound = true;
        }
    }
    if slidemask != 0 && !rotfound { 2 } else { 1 }
}

fn count_mass_nonzeros(dof_parentid: &[i32], mut dof_madr: Option<&mut [i32]>) -> usize {
    let mut count = 0_usize;
    for i in 0..dof_parentid.len() {
        if let Some(ref mut madr) = dof_madr {
            madr[i] = count as i32;
        }
        let mut j = i as i32;
        while j >= 0 {
            count += 1;
            j = dof_parentid[j as usize];
        }
    }
    count
}

fn count_body_jacobian_nonzeros(bodies: &[CompiledBody]) -> usize {
    let mut count = 0_usize;
    for b in bodies {
        count += b.subtreedofs;
        let mut pid = b.parentid;
        while pid > 0 {
            count += bodies[pid].dofnum;
            pid = bodies[pid].parentid;
        }
    }
    count
}

fn check_body_mass_inertia(bodies: &[CompiledBody], bid: usize) -> bool {
    let minv = real_to_f64(MJ_MINVAL);
    let b = &bodies[bid];
    if b.mass >= minv && b.inertia[0] >= minv && b.inertia[1] >= minv && b.inertia[2] >= minv {
        return true;
    }
    for &cid in &b.child_body_ids {
        if !bodies[cid].joint_ids.is_empty() {
            continue;
        }
        if check_body_mass_inertia(bodies, cid) {
            return true;
        }
    }
    false
}

/// Compile `spec` into a standalone runtime [`MjModel`] matching MuJoCo 4.1.1's `mj_compile`.
///
/// # Errors
/// Returns [`SpecError`] if the specification contains invalid parameters, unresolved references,
/// overflowing sizes, or fails validation.
pub fn compile_spec(spec: &MjSpec, vfs: Option<&MjVfs>) -> Result<MjModel, SpecError> {
    compile_spec_with_warnings(spec, vfs).map(|out| out.model)
}

/// Compile `spec` into a runtime [`MjModel`] along with non-fatal compiler warnings.
///
/// # Errors
/// Returns [`SpecError`] if compilation or validation fails.
pub fn compile_spec_with_warnings(
    spec: &MjSpec,
    vfs: Option<&MjVfs>,
) -> Result<CompileOutput, SpecError> {
    check_tree_depth(&spec.world)?;
    let mut work = spec.clone();

    // Apply optional spec-level compiler transforms (`discardvisual`, `fusestatic`).
    if work.compiler.discardvisual {
        discard_visual(&mut work, vfs)?;
    }
    if work.compiler.fusestatic {
        fuse_static(&mut work, vfs)?;
    }

    // Pad missing keyframes when `nkey > keys.len()`.
    let target_nkey = work.nkey.max(0) as usize;
    while work.keys.len() < target_nkey {
        work.keys.push(KeySpec::default());
    }

    // Compile tree & assets, flexes, then non-tree objects.
    let mut tree = compile_tree(&work, vfs, true)?;
    let flexes = compile_flexes(&work, &tree)?;
    let objs = objects::compile_objects(&work, &tree, &flexes)?;
    let mut warnings = Vec::new();
    warnings.extend(tree.warnings.iter().cloned());
    warnings.extend(flexes.warnings.iter().cloned());
    warnings.extend(objs.warnings.iter().cloned());

    // Compute sizes.
    let nbody = tree.bodies.len();
    let njnt = tree.joints.len();
    let ngeom = tree.geoms.len();
    let nsite = tree.sites.len();
    let ncam = tree.cameras.len();
    let nlight = tree.lights.len();
    let nflex = flexes.flexes.len();
    let nmesh = tree.assets.meshes.len();
    let nskin = tree.assets.skins.len();
    let nhfield = tree.assets.hfields.len();
    let ntex = tree.assets.textures.len();
    let nmat = tree.assets.materials.len();
    let npair = objs.pairs.len();
    let nexclude = objs.excludes.len();
    let neq = objs.equalities.len();
    let ntendon = objs.tendons.len();
    let nactuator = objs.actuators.len();
    let nsensor = objs.sensors.len();
    let nnumeric = objs.numerics.len();
    let ntext = objs.texts.len();
    let ntuple = objs.tuples.len();
    let nkey = work.keys.len();

    let mut nq = 0_usize;
    let mut nv = 0_usize;
    let mut ntree = 0_usize;
    for j in &tree.joints {
        nq += j.kind.nq();
        nv += j.kind.nv();
        let par = &tree.bodies[j.bodyid];
        if par.joint_ids.first() == Some(&j.id) {
            let mut static_anc = true;
            let mut anc = par.id;
            while anc != 0 {
                anc = tree.bodies[anc].parentid;
                if !tree.bodies[anc].joint_ids.is_empty() {
                    static_anc = false;
                    break;
                }
            }
            if static_anc {
                ntree += 1;
            }
        }
    }

    let nmocap = tree.bodies.iter().filter(|b| b.mocap).count();

    let mut nu = 0_usize;
    let mut nout = 0_usize;
    let mut na = 0_usize;
    for a in &objs.actuators {
        nu += a.ctrlnum;
        nout += a.outnum;
        na += a.actdim as usize;
    }

    let mut nbvhstatic = 0_usize;
    let mut nbvhdynamic = 0_usize;
    let mut noct = 0_usize;
    for b in &tree.bodies {
        nbvhstatic += b.bvh.nbvh;
    }
    for m in &tree.assets.meshes {
        nbvhstatic += m.bvh.nbvh;
        noct += m.octree.noct;
    }
    for f in &flexes.flexes {
        nbvhdynamic += f.bvh.nbvh;
    }
    let nbvh = nbvhstatic + nbvhdynamic;

    // Flex sizes (`user_model.cc:2329-2381`).
    let mut nflexnode = 0_usize;
    let mut nflexvert = 0_usize;
    let mut nflexedge = 0_usize;
    let mut nflexelem = 0_usize;
    let mut nflexelemdata = 0_usize;
    let mut nflexelemedge = 0_usize;
    let mut nflexshelldata = 0_usize;
    let mut nflexcell = 0_usize;
    let mut nflexcagevert = 0_usize;
    let mut nflextexcoord = 0_usize;
    let mut nflexstiffness = 0_usize;
    let mut nflexbending = 0_usize;
    let mut n_jfe = 0_usize;
    for f in &flexes.flexes {
        nflexnode += f.nnode;
        nflexvert += f.nvert;
        nflexedge += f.nedge;
        nflexelem += f.nelem;
        nflexelemdata += f.nelem * (f.dim as usize + 1);
        nflexelemedge += f.nelem * K_NUM_EDGES[(f.dim - 1) as usize];
        nflexshelldata += f.shell.len();
        nflexcell += f.num_cells();
        if f.interpolated && f.elastic2d != 0 {
            nflexcagevert += f.nvert;
        }
        if !f.texcoord.is_empty() {
            nflextexcoord += f.texcoord.len() / 2;
        }
        nflexstiffness += f.stiffness.len();
        nflexbending += f.bending.len();
        if f.interpolated || f.rigid {
            continue;
        }
        for &(u, v) in &f.edge {
            let mut b1 = Some(f.vertbodyid[u as usize] as usize);
            let mut b2 = Some(f.vertbodyid[v as usize] as usize);
            let mut bodies_in_jac: HashSet<usize> = HashSet::new();
            while b1.is_some() || b2.is_some() {
                if let Some(id1) = b1 {
                    bodies_in_jac.insert(id1);
                    b1 = if id1 == 0 {
                        None
                    } else {
                        Some(tree.bodies[id1].parentid)
                    };
                }
                if let Some(id2) = b2 {
                    bodies_in_jac.insert(id2);
                    b2 = if id2 == 0 {
                        None
                    } else {
                        Some(tree.bodies[id2].parentid)
                    };
                }
            }
            for bid in bodies_in_jac {
                n_jfe += tree.bodies[bid].dofnum;
            }
        }
    }

    let mut nefm_c_vert = 0_usize;
    for f in &flexes.flexes {
        if f.rigid {
            continue;
        }
        if f.interpolated {
            if f.elastic2d != 0 {
                nefm_c_vert += f.nnode;
            }
            continue;
        }
        if (f.dim == 1 && !f.bending.is_empty()) || f.dim >= 2 {
            nefm_c_vert += f.nvert;
        }
    }
    nefm_c_vert = nefm_c_vert.min(nv / 3);

    // Mesh sizes.
    let mut nmeshvert = 0_usize;
    let mut nmeshnormal = 0_usize;
    let mut nmeshtexcoord = 0_usize;
    let mut nmeshface = 0_usize;
    let mut nmeshpoly = 0_usize;
    let mut nmeshpolyvert = 0_usize;
    let mut nmeshpolymap = 0_usize;
    let mut nmeshgraph = 0_usize;
    let mut nmeshhullvert = 0_usize;
    let mut nmeshhullblk = 0_usize;
    for m in &tree.assets.meshes {
        nmeshvert += m.vert.len() / 3;
        nmeshnormal += m.normal.len() / 3;
        nmeshface += m.face.len() / 3;
        if !m.texcoord.is_empty() {
            nmeshtexcoord += m.texcoord.len() / 2;
        }
        nmeshgraph += m.graph.len();
        nmeshhullvert += m.hull_blocks.nhullvert;
        nmeshhullblk += m.hull_blocks.nhullblk;
        nmeshpoly += m.polygons.len();
        nmeshpolyvert += m.polygons.iter().map(Vec::len).sum::<usize>();
        nmeshpolymap += m.polygon_map.iter().map(Vec::len).sum::<usize>();
    }

    // Skin sizes.
    let mut nskinvert = 0_usize;
    let mut nskintexvert = 0_usize;
    let mut nskinface = 0_usize;
    let mut nskinbone = 0_usize;
    let mut nskinbonevert = 0_usize;
    for s in &tree.assets.skins {
        nskinvert += s.vert.len() / 3;
        nskintexvert += s.texcoord.len() / 2;
        nskinface += s.face.len() / 3;
        nskinbone += s.bodyname.len();
        nskinbonevert += s.vertid.iter().map(Vec::len).sum::<usize>();
    }

    // Hfield & texture data sizes (checked 64-bit).
    let mut nhfielddata = 0_i64;
    for h in &tree.assets.hfields {
        if nhfielddata > i64::from(i32::MAX) {
            return Err(SpecError::new("hfield_adr overflows i32"));
        }
        nhfielddata = nhfielddata
            .checked_add(i64::from(h.nrow) * i64::from(h.ncol))
            .ok_or_else(|| SpecError::new("nhfielddata overflow"))?;
    }
    let mut ntexdata = 0_i64;
    for (ti, t) in tree.assets.textures.iter().enumerate() {
        if tree.assets.texture_embedded[ti] {
            ntexdata = ntexdata
                .checked_add(t.data.len() as i64)
                .ok_or_else(|| SpecError::new("ntexdata overflow"))?;
        }
    }

    let nwrap: usize = objs.tendons.iter().map(|t| t.path.len()).sum();
    let nsensordata: usize = objs.sensors.iter().map(|s| s.dim).sum();

    // Checked 64-bit `nhistory` with `<= i32::MAX` guard (`D-HISTORY-SIZE`).
    let mut nhistory: MjSize = 0;
    for a in &objs.actuators {
        if a.nsample > 0 {
            let sz = history_buffer_size(a.nsample, a.ctrlnum)
                .ok_or_else(|| SpecError::new("actuator history buffer size overflow"))?;
            nhistory = nhistory
                .checked_add(sz)
                .ok_or_else(|| SpecError::new("total history buffer size overflow"))?;
        }
    }
    for s in &objs.sensors {
        if s.nsample > 0 {
            let sz = history_buffer_size(s.nsample, s.dim)
                .ok_or_else(|| SpecError::new("sensor history buffer size overflow"))?;
            nhistory = nhistory
                .checked_add(sz)
                .ok_or_else(|| SpecError::new("total history buffer size overflow"))?;
        }
    }
    if nhistory > MjSize::from(i32::MAX) {
        return Err(SpecError::new(format!(
            "total history buffer size {nhistory} exceeds i32::MAX"
        )));
    }
    if nhistory > 0 && real_to_f64(work.option.timestep) <= 0.0 {
        return Err(SpecError::new("history buffers require positive timestep"));
    }

    // Plastic state count.
    let mut nplastic = 0_usize;
    for j in &tree.joints {
        if j.springyield > 0.0 {
            nplastic += j.kind.nq();
        }
    }
    for t in &objs.tendons {
        if t.springyield > 0.0 {
            nplastic += 2;
        }
    }
    for f in &flexes.flexes {
        nplastic += f.plastic_num();
    }

    let nnumericdata: usize = objs.numerics.iter().map(|n| n.data.len()).sum();
    let ntextdata: usize = objs.texts.iter().map(|t| t.data.len() + 1).sum();
    let ntupledata: usize = objs.tuples.iter().map(|t| t.objtype.len()).sum();

    // Sparse sizes (`ComputeSparseSizes`).
    let (n_m, n_d, n_b, n_c, n_jten) = compute_sparse_sizes(&mut tree, &objs, nv, &mut warnings);

    // Validate moving body mass & inertia (`CheckBodyMassInertia`).
    for bid in 1..nbody {
        if !tree.bodies[bid].joint_ids.is_empty() && !check_body_mass_inertia(&tree.bodies, bid) {
            return Err(SpecError::new(format!(
                "mass and inertia of moving body '{}' must be larger than mjMINVAL",
                tree.bodies[bid].name
            )));
        }
    }

    // Name buffer size (`nnames`).
    let mut nnames = work.modelname.len() + 1;
    for b in &tree.bodies {
        nnames += b.name.len() + 1;
    }
    for j in &tree.joints {
        nnames += j.name.len() + 1;
    }
    for g in &tree.geoms {
        nnames += g.name.len() + 1;
    }
    for s in &tree.sites {
        nnames += s.name.len() + 1;
    }
    for c in &tree.cameras {
        nnames += c.name.len() + 1;
    }
    for l in &tree.lights {
        nnames += l.name.len() + 1;
    }
    for f in &flexes.flexes {
        nnames += f.name.len() + 1;
    }
    for name in &tree.assets.mesh_names {
        nnames += name.len() + 1;
    }
    for name in &tree.assets.skin_names {
        nnames += name.len() + 1;
    }
    for name in &tree.assets.hfield_names {
        nnames += name.len() + 1;
    }
    for name in &tree.assets.texture_names {
        nnames += name.len() + 1;
    }
    for m in &tree.assets.materials {
        nnames += m.name.len() + 1;
    }
    for p in &objs.pairs {
        nnames += p.name.len() + 1;
    }
    for e in &objs.excludes {
        nnames += e.name.len() + 1;
    }
    for eq in &objs.equalities {
        nnames += eq.name.len() + 1;
    }
    for t in &objs.tendons {
        nnames += t.name.len() + 1;
    }
    for a in &objs.actuators {
        nnames += a.name.len() + 1;
    }
    for s in &objs.sensors {
        nnames += s.name.len() + 1;
    }
    for n in &objs.numerics {
        nnames += n.name.len() + 1;
    }
    for t in &objs.texts {
        nnames += t.name.len() + 1;
    }
    for tup in &objs.tuples {
        nnames += tup.name.len() + 1;
    }
    for k in &work.keys {
        nnames += k.name.len() + 1;
    }

    // Path buffer size (`npaths`, at least 1 byte).
    let mut npaths = 0_usize;
    for p in &tree.assets.hfield_paths {
        if !p.is_empty() {
            npaths += p.len() + 1;
        }
    }
    for p in &tree.assets.mesh_paths {
        if !p.is_empty() {
            npaths += p.len() + 1;
        }
    }
    for p in &tree.assets.skin_paths {
        if !p.is_empty() {
            npaths += p.len() + 1;
        }
    }
    for p in &tree.assets.texture_paths {
        if !p.is_empty() {
            npaths += p.len() + 1;
        }
    }
    for t in &work.textures {
        if !t.content_type.is_empty() {
            npaths += t.content_type.len() + 1;
        }
    }
    if npaths == 0 {
        npaths = 1;
    }

    let mut nemax = work.nemax;
    for eq in &objs.equalities {
        nemax += match eq.kind {
            EqualityType::Connect => 3,
            EqualityType::Weld => 7,
            _ => 1,
        };
    }

    let sizes = MjModelSizes {
        nq: nq as MjSize,
        nv: nv as MjSize,
        nu: nu as MjSize,
        nactuator: nactuator as MjSize,
        nout: nout as MjSize,
        na: na as MjSize,
        nbody: nbody as MjSize,
        nbvh: nbvh as MjSize,
        nbvhstatic: nbvhstatic as MjSize,
        nbvhdynamic: nbvhdynamic as MjSize,
        noct: noct as MjSize,
        njnt: njnt as MjSize,
        ntree: ntree as MjSize,
        ngeom: ngeom as MjSize,
        nsite: nsite as MjSize,
        ncam: ncam as MjSize,
        nlight: nlight as MjSize,
        nflex: nflex as MjSize,
        nflexnode: nflexnode as MjSize,
        nflexvert: nflexvert as MjSize,
        nflexedge: nflexedge as MjSize,
        nflexelem: nflexelem as MjSize,
        nflexelemdata: nflexelemdata as MjSize,
        nflexstiffness: nflexstiffness as MjSize,
        nflexbending: nflexbending as MjSize,
        nflexelemedge: nflexelemedge as MjSize,
        nflexshelldata: nflexshelldata as MjSize,
        nflexcell: nflexcell as MjSize,
        nflexcagevert: nflexcagevert as MjSize,
        nflextexcoord: nflextexcoord as MjSize,
        nmesh: nmesh as MjSize,
        nmeshvert: nmeshvert as MjSize,
        nmeshnormal: nmeshnormal as MjSize,
        nmeshtexcoord: nmeshtexcoord as MjSize,
        nmeshface: nmeshface as MjSize,
        nmeshgraph: nmeshgraph as MjSize,
        nmeshhullvert: nmeshhullvert as MjSize,
        nmeshhullblk: nmeshhullblk as MjSize,
        nmeshpoly: nmeshpoly as MjSize,
        nmeshpolyvert: nmeshpolyvert as MjSize,
        nmeshpolymap: nmeshpolymap as MjSize,
        nskin: nskin as MjSize,
        nskinvert: nskinvert as MjSize,
        nskintexvert: nskintexvert as MjSize,
        nskinface: nskinface as MjSize,
        nskinbone: nskinbone as MjSize,
        nskinbonevert: nskinbonevert as MjSize,
        nhfield: nhfield as MjSize,
        nhfielddata,
        ntex: ntex as MjSize,
        ntexdata,
        nmat: nmat as MjSize,
        npair: npair as MjSize,
        nexclude: nexclude as MjSize,
        neq: neq as MjSize,
        ntendon: ntendon as MjSize,
        nwrap: nwrap as MjSize,
        nsensor: nsensor as MjSize,
        nnumeric: nnumeric as MjSize,
        nnumericdata: nnumericdata as MjSize,
        ntext: ntext as MjSize,
        ntextdata: ntextdata as MjSize,
        ntuple: ntuple as MjSize,
        ntupledata: ntupledata as MjSize,
        nkey: nkey as MjSize,
        nmocap: nmocap as MjSize,
        nuser_body: tree.nuser.body as MjSize,
        nuser_jnt: tree.nuser.jnt as MjSize,
        nuser_geom: tree.nuser.geom as MjSize,
        nuser_site: tree.nuser.site as MjSize,
        nuser_cam: tree.nuser.cam as MjSize,
        nuser_tendon: tree.nuser.tendon as MjSize,
        nuser_actuator: tree.nuser.actuator as MjSize,
        nuser_sensor: tree.nuser.sensor as MjSize,
        nnames: nnames as MjSize,
        npaths: npaths as MjSize,
        nM: n_m as MjSize,
        nB: n_b as MjSize,
        nC: n_c as MjSize,
        nD: n_d as MjSize,
        nefmCvert: nefm_c_vert as MjSize,
        nJten: n_jten as MjSize,
        nJfe: n_jfe as MjSize,
        nemax: MjSize::from(nemax),
        njmax: MjSize::from(work.njmax),
        nconmax: MjSize::from(work.nconmax),
        nsensordata: nsensordata as MjSize,
        nhistory,
        nplastic: nplastic as MjSize,
        nuserdata: MjSize::from(work.nuserdata),
        ..MjModelSizes::default()
    };

    let mut m = MjModel::make_from_sizes(&sizes)
        .map_err(|e| SpecError::new(format!("model allocation failed: {e}")))?;

    // Default sentinel values for optional id arrays.
    m.body_plugin.fill(-1);
    m.geom_plugin.fill(-1);
    m.actuator_plugin.fill(-1);
    m.sensor_plugin.fill(-1);
    m.jnt_actuatorid.fill(-1);
    m.tendon_actuatorid.fill(-1);

    m.opt = work.option;
    m.vis = work.visual;

    // Copy names, hash map, and paths.
    copy_names(&mut m, &work, &tree, &flexes, &objs)?;
    copy_paths(&mut m, &work, &tree);

    // Copy kinematic tree & objects.
    let body_bvh_end = copy_tree(&mut m, &tree)?;
    copy_objects(
        &mut m,
        &work,
        &tree,
        &flexes,
        &objs,
        body_bvh_end,
        &mut warnings,
    )?;

    // Finalize simple bodies/dofs and verify nC.
    finalize_simple(&mut m)?;

    // Count `nJmom`.
    m.nJmom = count_n_jmom(&m) as MjSize;

    // Deprecated `settotalmass` scaling.
    if work.compiler.settotalmass > 0.0 {
        warnings.push("compiler attribute 'settotalmass' is deprecated".to_owned());
        set_totalmass(&mut m, f64_to_real(work.compiler.settotalmass));
    }

    // Compute arena size (`narena`).
    m.narena = compute_narena(&m, work.memory, work.nstack);

    // Build CSR sparsity structures `D`, `B`, `M`, and `mapM2D`/`mapD2M`/`mapM2M`.
    build_csr_sparsity(&mut m)?;

    // Post-copy engine initialization passes (`set_compiled_const`, `AutoSpringDamper`, `LengthRange`).
    let saved_disable = m.opt.disableflags;
    let saved_enable = m.opt.enableflags;
    m.opt.disableflags |= DisableFlags::CONTACT.bits() as i32;
    m.opt.enableflags &= !(EnableFlags::SLEEP.bits() as i32);

    let mut data =
        try_make_data(&m).map_err(|e| SpecError::new(format!("could not create MjData: {e}")))?;
    reset_data(&m, &mut data);

    // Normalize keyframe quaternions.
    let nq_u = m.nq as usize;
    if nkey > 0 && nq_u > 0 {
        let mut key_qpos = core::mem::take(&mut m.key_qpos);
        for k in 0..nkey {
            normalize_quat(&m, &mut key_qpos[k * nq_u..(k + 1) * nq_u]);
        }
        m.key_qpos = key_qpos;
    }

    // Set compiled constant fields.
    set_compiled_const(&mut m, &mut data);

    // Validate explicit sleep policies against multi-tree tendons (matching `engine_setconst.c:710-719`).
    for i in 0..m.ntendon as usize {
        let treenum = m.tendon_treenum[i];
        if treenum < 2 {
            continue;
        }
        let has_stiff = m.tendon_stiffness[i] != 0.0
            || m.tendon_stiffnesspoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)]
                .iter()
                .any(|&v| v != 0.0);
        let has_damp = m.tendon_damping[i] != 0.0
            || m.tendon_dampingpoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)]
                .iter()
                .any(|&v| v != 0.0);
        if treenum == 2 && !has_stiff && !has_damp {
            continue;
        }
        let t_start = m.tendon_adr[i] as usize;
        let t_end = t_start + (m.tendon_num[i] as usize);
        for j in t_start..t_end {
            let objid = m.wrap_objid[j];
            if objid < 0 {
                continue;
            }
            let bid = match WrapType::try_from(m.wrap_type[j]) {
                Ok(WrapType::Joint) => m.jnt_bodyid[objid as usize],
                Ok(WrapType::Site) => m.site_bodyid[objid as usize],
                Ok(WrapType::Sphere | WrapType::Cylinder | WrapType::Spool) => {
                    m.geom_bodyid[objid as usize]
                }
                _ => continue,
            };
            let tid = m.body_treeid[bid as usize];
            if tid >= 0 {
                let pol = m.tree_sleep_policy[tid as usize];
                if pol == (SleepPolicy::Allowed as i32) || pol == (SleepPolicy::Init as i32) {
                    if treenum > 2 {
                        return Err(SpecError::new(format!(
                            "tree {tid} connected to tendon {i} which spans more than 2 trees, sleeping not allowed"
                        )));
                    }
                    return Err(SpecError::new(format!(
                        "tree {tid} connected to tendon {i} with non-zero stiffness or damping, sleeping not allowed"
                    )));
                }
            }
        }
    }

    // Initialize default or short key_plastic entries from reset plastic state if any.
    if m.nplastic > 0 && nkey > 0 {
        let np = m.nplastic as usize;
        reset_data(&m, &mut data);
        for k in 0..nkey {
            let have = work.keys[k].plastic.len().min(np);
            if have < np {
                m.key_plastic[k * np + have..(k + 1) * np].copy_from_slice(&data.plastic[have..np]);
            }
        }
    }

    // Auto spring-damper adjustment (`AutoSpringDamper`).
    auto_spring_damper(&mut m, &tree);

    // Actuator lengthrange computation (`LengthRange`).
    compute_length_ranges(&mut m, &mut data, &work.compiler.lr_opt)?;

    // Apply explicit user statistic overrides (where defined / non-NaN).
    if is_defined(real_to_f64(work.stat.extent)) {
        m.stat.extent = work.stat.extent;
    }
    if is_defined(real_to_f64(work.stat.meaninertia)) {
        warnings.push("statistic attribute 'meaninertia' is deprecated".to_owned());
        m.stat.meaninertia = work.stat.meaninertia;
    }
    if is_defined(real_to_f64(work.stat.meanmass)) {
        m.stat.meanmass = work.stat.meanmass;
    }
    if is_defined(real_to_f64(work.stat.meansize)) {
        m.stat.meansize = work.stat.meansize;
    }
    if is_defined(real_to_f64(work.stat.center[0])) {
        m.stat.center = work.stat.center;
    }

    // Restore original option flags and run one validation step unless asleep_init.
    let asleep_init = (saved_enable & (EnableFlags::SLEEP.bits() as i32)) != 0
        && m.tree_sleep_policy.contains(&(SleepPolicy::Init as i32));
    if asleep_init {
        m.opt.disableflags = saved_disable;
        m.opt.enableflags = saved_enable;
    }
    let mut val_data = try_make_data(&m)
        .map_err(|e| SpecError::new(format!("could not create validation MjData: {e}")))?;
    reset_data(&m, &mut val_data);
    if !asleep_init {
        step(&m, &mut val_data);
    }
    m.opt.disableflags = saved_disable;
    m.opt.enableflags = saved_enable;

    Ok(CompileOutput { model: m, warnings })
}

// ------------------------------------ Internal Sub-Passes ----------------------------------------

fn compute_sparse_sizes(
    tree: &mut CompiledTree,
    objs: &CompiledObjects,
    nv: usize,
    warnings: &mut Vec<String>,
) -> (usize, usize, usize, usize, usize) {
    if nv == 0 {
        return (0, 0, 0, 0, 0);
    }
    let nbody = tree.bodies.len();
    let mut dof_parentid = vec![-1_i32; nv];
    let mut dof_bodyid = vec![0_usize; nv];
    let mut body_lastdof = vec![-1_i32; nbody];
    for i in 0..nbody {
        let par_id = tree.bodies[i].parentid;
        let mut cur_par_dof = if i == 0 { -1 } else { body_lastdof[par_id] };
        for &jid in &tree.bodies[i].joint_ids {
            let j = &tree.joints[jid];
            for k in 0..j.kind.nv() {
                let d = j.dofadr + k;
                dof_bodyid[d] = i;
                dof_parentid[d] = cur_par_dof;
                cur_par_dof = d as i32;
            }
        }
        body_lastdof[i] = cur_par_dof;
    }

    let n_m = count_mass_nonzeros(&dof_parentid, None);
    let n_d = 2 * n_m - nv;

    for i in (0..nbody).rev() {
        let mut sub = tree.bodies[i].dofnum;
        for &cid in &tree.bodies[i].child_body_ids {
            sub += tree.bodies[cid].subtreedofs;
        }
        tree.bodies[i].subtreedofs = sub;
    }
    let n_b = count_body_jacobian_nonzeros(&tree.bodies);

    // Pre-compute `body_simple` and `nC`.
    let mut body_rootid = vec![0_usize; nbody];
    let mut body_simple = vec![0_u8; nbody];
    for i in 0..nbody {
        let par = tree.bodies[i].parentid;
        body_rootid[i] = if i == 0 || par == 0 {
            i
        } else {
            body_rootid[par]
        };
        let sameframe = is_null_pose(tree.bodies[i].ipos, Some(tree.bodies[i].iquat));
        let ok = sameframe
            && (body_rootid[i] == i
                || (par > 0 && tree.bodies[par].parentid == 0 && tree.bodies[par].dofnum == 0));
        body_simple[i] = u8::from(ok && tree.bodies[i].simple != 0);
    }
    for i in 1..nbody {
        body_simple[tree.bodies[i].parentid] = 0;
    }
    for i in 1..nbody {
        if body_simple[i] != 0 {
            body_simple[i] = simple_body_level(&tree.bodies[i], tree);
        }
    }

    let mut tendon_has_armature = vec![false; objs.tendons.len()];
    for (ti, ten) in objs.tendons.iter().enumerate() {
        let mut arm = ten.armature > 0.0;
        for a in &objs.actuators {
            if a.trntype == TrnType::Tendon && a.trnid[0] == ti as i32 && a.armature != 0.0 {
                arm = true;
            }
        }
        tendon_has_armature[ti] = arm;
        if arm {
            for w in &ten.path {
                if let Some(bid) = compiled_wrap_body_id(w, tree) {
                    body_simple[bid] = 0;
                }
            }
        }
    }

    let mut dof_simplenum = vec![0_i32; nv];
    let mut cnt = 0_i32;
    for i in (0..nv).rev() {
        if body_simple[dof_bodyid[i]] != 0 {
            cnt += 1;
        } else {
            cnt = 0;
        }
        dof_simplenum[i] = cnt;
    }
    let mut n_od = 0_usize;
    for i in 0..nv {
        if dof_simplenum[i] == 0 {
            let mut j = dof_parentid[i];
            while j >= 0 {
                n_od += 1;
                j = dof_parentid[j as usize];
            }
        }
    }
    let n_c = n_od + nv;

    // Count `nJten`.
    let mut n_jten = 0_usize;
    let mut dof_bitmap = vec![false; nv];
    for (ti, ten) in objs.tendons.iter().enumerate() {
        dof_bitmap.fill(false);
        let nnz = if ten.kind == TendonType::Fixed {
            for w in &ten.path {
                dof_bitmap[tree.joints[w.objid as usize].dofadr] = true;
            }
            ten.path.len()
        } else {
            let mut lca: Option<usize> = None;
            for w in &ten.path {
                if let Some(mut bid) = compiled_wrap_body_id(w, tree) {
                    lca = Some(match lca {
                        None => bid,
                        Some(mut cur) => {
                            while cur != bid {
                                if cur > bid {
                                    cur = tree.bodies[cur].parentid;
                                } else {
                                    bid = tree.bodies[bid].parentid;
                                }
                            }
                            cur
                        }
                    });
                }
            }
            let lca = lca.unwrap_or(0);
            for w in &ten.path {
                if let Some(mut bid) = compiled_wrap_body_id(w, tree) {
                    while bid > lca {
                        for &jid in &tree.bodies[bid].joint_ids {
                            let j = &tree.joints[jid];
                            for k in 0..j.kind.nv() {
                                dof_bitmap[j.dofadr + k] = true;
                            }
                        }
                        bid = tree.bodies[bid].parentid;
                    }
                }
            }
            dof_bitmap.iter().filter(|&&b| b).count()
        };
        n_jten += nnz;
        if tendon_has_armature[ti] && nnz > 1 {
            let mut max_dof = nv as i32 - 1;
            while max_dof >= 0 && !dof_bitmap[max_dof as usize] {
                max_dof -= 1;
            }
            let mut on_chain = 0_usize;
            let mut d = max_dof;
            while d >= 0 {
                if dof_bitmap[d as usize] {
                    on_chain += 1;
                }
                d = dof_parentid[d as usize];
            }
            if on_chain < nnz {
                warnings.push(format!(
                    "tendon '{}' armature spans multiple kinematic branches",
                    ten.name
                ));
            }
        }
    }

    (n_m, n_d, n_b, n_c, n_jten)
}

fn compiled_wrap_body_id(w: &objects::CompiledWrap, tree: &CompiledTree) -> Option<usize> {
    if w.objid < 0 {
        return None;
    }
    let id = w.objid as usize;
    match w.kind {
        WrapType::Joint => Some(tree.joints[id].bodyid),
        WrapType::Site => Some(tree.sites[id].bodyid),
        WrapType::Sphere | WrapType::Cylinder | WrapType::Spool => Some(tree.geoms[id].bodyid),
        WrapType::Pulley | WrapType::None => None,
    }
}

fn append_cstr(buf: &mut [u8], adr: &mut usize, text: &str) -> i32 {
    let start = *adr;
    let bytes = text.as_bytes();
    buf[start..start + bytes.len()].copy_from_slice(bytes);
    buf[start + bytes.len()] = 0;
    *adr += bytes.len() + 1;
    start as i32
}

fn fill_namelist<'a, I>(
    names_iter: I,
    count: usize,
    adr: &mut usize,
    name_adr: &mut [i32],
    names_buf: &mut [u8],
    map_slice: &mut [i32],
) where
    I: IntoIterator<Item = &'a str>,
{
    let map_size = (MJ_LOAD_MULTIPLE as usize) * count;
    for (i, name) in names_iter.into_iter().enumerate() {
        if !name.is_empty() && map_size > 0 {
            let mut slot = hash_string(name.as_bytes(), map_size as u64) as usize;
            while map_slice[slot] != -1 {
                slot = (slot + 1) % map_size;
            }
            map_slice[slot] = i as i32;
        }
        name_adr[i] = append_cstr(names_buf, adr, name);
    }
}

fn copy_names(
    m: &mut MjModel,
    spec: &MjSpec,
    tree: &CompiledTree,
    flexes: &CompiledFlexes,
    objs: &CompiledObjects,
) -> Result<(), SpecError> {
    m.names_map.fill(-1);
    let mut adr = 0_usize;
    append_cstr(&mut m.names, &mut adr, &spec.modelname);

    let mut map_off = 0_usize;
    let lm = MJ_LOAD_MULTIPLE as usize;

    macro_rules! copy_cat {
        ($iter:expr, $len:expr, $field:ident) => {{
            let span = lm * $len;
            fill_namelist(
                $iter,
                $len,
                &mut adr,
                &mut m.$field,
                &mut m.names,
                &mut m.names_map[map_off..map_off + span],
            );
            map_off += span;
            let _ = map_off;
        }};
    }

    copy_cat!(
        tree.bodies.iter().map(|x| x.name.as_str()),
        tree.bodies.len(),
        name_bodyadr
    );
    copy_cat!(
        tree.joints.iter().map(|x| x.name.as_str()),
        tree.joints.len(),
        name_jntadr
    );
    copy_cat!(
        tree.geoms.iter().map(|x| x.name.as_str()),
        tree.geoms.len(),
        name_geomadr
    );
    copy_cat!(
        tree.sites.iter().map(|x| x.name.as_str()),
        tree.sites.len(),
        name_siteadr
    );
    copy_cat!(
        tree.cameras.iter().map(|x| x.name.as_str()),
        tree.cameras.len(),
        name_camadr
    );
    copy_cat!(
        tree.lights.iter().map(|x| x.name.as_str()),
        tree.lights.len(),
        name_lightadr
    );
    copy_cat!(
        flexes.flexes.iter().map(|x| x.name.as_str()),
        flexes.flexes.len(),
        name_flexadr
    );
    copy_cat!(
        tree.assets.mesh_names.iter().map(String::as_str),
        tree.assets.mesh_names.len(),
        name_meshadr
    );
    copy_cat!(
        tree.assets.skin_names.iter().map(String::as_str),
        tree.assets.skin_names.len(),
        name_skinadr
    );
    copy_cat!(
        tree.assets.hfield_names.iter().map(String::as_str),
        tree.assets.hfield_names.len(),
        name_hfieldadr
    );
    copy_cat!(
        tree.assets.texture_names.iter().map(String::as_str),
        tree.assets.texture_names.len(),
        name_texadr
    );
    copy_cat!(
        tree.assets.materials.iter().map(|x| x.name.as_str()),
        tree.assets.materials.len(),
        name_matadr
    );
    copy_cat!(
        objs.pairs.iter().map(|x| x.name.as_str()),
        objs.pairs.len(),
        name_pairadr
    );
    copy_cat!(
        objs.excludes.iter().map(|x| x.name.as_str()),
        objs.excludes.len(),
        name_excludeadr
    );
    copy_cat!(
        objs.equalities.iter().map(|x| x.name.as_str()),
        objs.equalities.len(),
        name_eqadr
    );
    copy_cat!(
        objs.tendons.iter().map(|x| x.name.as_str()),
        objs.tendons.len(),
        name_tendonadr
    );
    copy_cat!(
        objs.actuators.iter().map(|x| x.name.as_str()),
        objs.actuators.len(),
        name_actuatoradr
    );
    copy_cat!(
        objs.sensors.iter().map(|x| x.name.as_str()),
        objs.sensors.len(),
        name_sensoradr
    );
    copy_cat!(
        objs.numerics.iter().map(|x| x.name.as_str()),
        objs.numerics.len(),
        name_numericadr
    );
    copy_cat!(
        objs.texts.iter().map(|x| x.name.as_str()),
        objs.texts.len(),
        name_textadr
    );
    copy_cat!(
        objs.tuples.iter().map(|x| x.name.as_str()),
        objs.tuples.len(),
        name_tupleadr
    );
    copy_cat!(
        spec.keys.iter().map(|x| x.name.as_str()),
        spec.keys.len(),
        name_keyadr
    );
    copy_cat!(core::iter::empty::<&str>(), 0, name_pluginadr);

    if adr != m.nnames as usize {
        return Err(SpecError::new(format!(
            "names size mismatch: expected {}, got {adr}",
            m.nnames
        )));
    }
    Ok(())
}

fn copy_paths(m: &mut MjModel, spec: &MjSpec, tree: &CompiledTree) {
    let mut adr = 0_usize;
    if !m.paths.is_empty() {
        m.paths[0] = 0;
    }
    for (i, p) in tree.assets.hfield_paths.iter().enumerate() {
        m.hfield_pathadr[i] = if p.is_empty() {
            -1
        } else {
            append_cstr(&mut m.paths, &mut adr, p)
        };
    }
    for (i, p) in tree.assets.mesh_paths.iter().enumerate() {
        m.mesh_pathadr[i] = if p.is_empty() {
            -1
        } else {
            append_cstr(&mut m.paths, &mut adr, p)
        };
    }
    for (i, p) in tree.assets.skin_paths.iter().enumerate() {
        m.skin_pathadr[i] = if p.is_empty() {
            -1
        } else {
            append_cstr(&mut m.paths, &mut adr, p)
        };
    }
    for (i, p) in tree.assets.texture_paths.iter().enumerate() {
        m.tex_pathadr[i] = if p.is_empty() {
            -1
        } else {
            append_cstr(&mut m.paths, &mut adr, p)
        };
    }
    for (i, t) in spec.textures.iter().enumerate() {
        m.tex_contenttypeadr[i] = if t.content_type.is_empty() {
            -1
        } else {
            append_cstr(&mut m.paths, &mut adr, &t.content_type)
        };
    }
}

fn copy_tree(m: &mut MjModel, tree: &CompiledTree) -> Result<usize, SpecError> {
    let nbody = tree.bodies.len();
    let nv = m.nv as usize;
    let mut jntadr = 0_usize;
    let mut dofadr = 0_usize;
    let mut qposadr = 0_usize;
    let mut bvh_adr = 0_usize;
    let mut plasticadr = 0_i32;
    let mut lastdof = vec![-1_i32; nbody];

    m.body_sameframe[0] = SameFrame::Body as u8;

    for i in 0..nbody {
        let pb = &tree.bodies[i];
        m.body_parentid[i] = pb.parentid as i32;
        m.body_weldid[i] = pb.weldid as i32;
        m.body_mocapid[i] = pb.mocapid;
        m.body_jntnum[i] = pb.joint_ids.len() as i32;
        m.body_jntadr[i] = if pb.joint_ids.is_empty() {
            -1
        } else {
            jntadr as i32
        };
        m.body_dofnum[i] = pb.dofnum as i32;
        m.body_dofadr[i] = if pb.dofnum == 0 { -1 } else { dofadr as i32 };
        m.body_geomnum[i] = pb.geom_ids.len() as i32;
        m.body_geomadr[i] = if pb.geom_ids.is_empty() {
            -1
        } else {
            pb.geom_ids[0] as i32
        };

        for k in 0..3 {
            m.body_pos[3 * i + k] = f64_to_real(pb.pos[k]);
            m.body_ipos[3 * i + k] = f64_to_real(pb.ipos[k]);
            m.body_inertia[3 * i + k] = f64_to_real(pb.inertia[k]);
        }
        for k in 0..4 {
            m.body_quat[4 * i + k] = f64_to_real(pb.quat[k]);
            m.body_iquat[4 * i + k] = f64_to_real(pb.iquat[k]);
        }
        m.body_mass[i] = f64_to_real(pb.mass);
        m.body_gravcomp[i] = f64_to_real(pb.gravcomp);
        for k in 0..tree.nuser.body {
            m.body_user[tree.nuser.body * i + k] = f64_to_real(pb.userdata[k]);
        }

        // Body BVH (AABB is computed by `set_compiled_const`).
        let nb = pb.bvh.nbvh;
        m.body_bvhadr[i] = if nb > 0 { bvh_adr as i32 } else { -1 };
        m.body_bvhnum[i] = nb as i32;
        if nb > 0 {
            m.bvh_child[2 * bvh_adr..2 * (bvh_adr + nb)].copy_from_slice(&pb.bvh.child);
            m.bvh_depth[bvh_adr..bvh_adr + nb].copy_from_slice(&pb.bvh.depth);
            m.bvh_nodeid[bvh_adr..bvh_adr + nb].copy_from_slice(&pb.bvh.nodeid);
            bvh_adr += nb;
        }

        // rootid
        m.body_rootid[i] = if i == 0 || pb.parentid == 0 {
            i as i32
        } else {
            m.body_rootid[pb.parentid]
        };

        lastdof[i] = if i == 0 { -1 } else { lastdof[pb.parentid] };

        let parentid = pb.parentid;
        let simple_ok = is_null_pose(pb.ipos, Some(pb.iquat))
            && (m.body_rootid[i] == i as i32
                || (parentid > 0
                    && m.body_parentid[parentid] == 0
                    && m.body_dofnum[parentid] == 0));
        m.body_simple[i] = u8::from(simple_ok && pb.simple != 0);
        if parentid > 0 {
            m.body_simple[parentid] = 0;
        }

        for &jid in &pb.joint_ids {
            let pj = &tree.joints[jid];
            m.jnt_type[jid] = pj.kind as i32;
            m.jnt_group[jid] = pj.group;
            m.jnt_plasticadr[jid] = if pj.springyield > 0.0 {
                let a = plasticadr;
                plasticadr += pj.kind.nq() as i32;
                a
            } else {
                -1
            };
            m.jnt_limited[jid] = pj.limited;
            m.jnt_actfrclimited[jid] = pj.actfrclimited;
            m.jnt_actgravcomp[jid] = pj.actgravcomp;
            m.jnt_qposadr[jid] = pj.qposadr as i32;
            m.jnt_dofadr[jid] = pj.dofadr as i32;
            m.jnt_bodyid[jid] = pb.id as i32;
            for k in 0..3 {
                m.jnt_pos[3 * jid + k] = f64_to_real(pj.pos[k]);
                m.jnt_axis[3 * jid + k] = f64_to_real(pj.axis[k]);
            }
            m.jnt_stiffness[jid] = f64_to_real(pj.stiffness[0]);
            for k in 0..MJ_NPOLY {
                m.jnt_stiffnesspoly[MJ_NPOLY * jid + k] = f64_to_real(pj.stiffness[k + 1]);
            }
            m.jnt_springyield[jid] = f64_to_real(pj.springyield);
            m.jnt_range[2 * jid] = f64_to_real(pj.range[0]);
            m.jnt_range[2 * jid + 1] = f64_to_real(pj.range[1]);
            m.jnt_actfrcrange[2 * jid] = f64_to_real(pj.actfrcrange[0]);
            m.jnt_actfrcrange[2 * jid + 1] = f64_to_real(pj.actfrcrange[1]);
            m.jnt_solref[MJ_NREF * jid..MJ_NREF * (jid + 1)].copy_from_slice(&pj.solref_limit);
            m.jnt_solimp[MJ_NIMP * jid..MJ_NIMP * (jid + 1)].copy_from_slice(&pj.solimp_limit);
            m.jnt_margin[jid] = f64_to_real(pj.margin);
            for k in 0..tree.nuser.jnt {
                m.jnt_user[tree.nuser.jnt * jid + k] = f64_to_real(pj.userdata[k]);
            }

            match pj.kind {
                JointType::Free => {
                    for k in 0..3 {
                        m.qpos0[qposadr + k] = f64_to_real(pb.pos[k]);
                    }
                    for k in 0..4 {
                        m.qpos0[qposadr + 3 + k] = f64_to_real(pb.quat[k]);
                    }
                    for k in 0..7 {
                        m.qpos_spring[qposadr + k] = m.qpos0[qposadr + k];
                    }
                }
                JointType::Ball => {
                    m.qpos0[qposadr] = 1.0 as Real;
                    m.qpos0[qposadr + 1] = 0.0 as Real;
                    m.qpos0[qposadr + 2] = 0.0 as Real;
                    m.qpos0[qposadr + 3] = 0.0 as Real;
                    for k in 0..4 {
                        m.qpos_spring[qposadr + k] = m.qpos0[qposadr + k];
                    }
                }
                JointType::Slide | JointType::Hinge => {
                    m.qpos0[qposadr] = f64_to_real(pj.ref_val);
                    m.qpos_spring[qposadr] = f64_to_real(pj.springref);
                }
            }

            for _ in 0..pj.kind.nv() {
                m.dof_bodyid[dofadr] = pb.id as i32;
                m.dof_jntid[dofadr] = jid as i32;
                m.dof_solref[MJ_NREF * dofadr..MJ_NREF * (dofadr + 1)]
                    .copy_from_slice(&pj.solref_friction);
                m.dof_solimp[MJ_NIMP * dofadr..MJ_NIMP * (dofadr + 1)]
                    .copy_from_slice(&pj.solimp_friction);
                m.dof_frictionloss[dofadr] = f64_to_real(pj.frictionloss);
                m.dof_armature[dofadr] = f64_to_real(pj.armature);
                m.dof_damping[dofadr] = f64_to_real(pj.damping[0]);
                for k in 0..MJ_NPOLY {
                    m.dof_dampingpoly[MJ_NPOLY * dofadr + k] = f64_to_real(pj.damping[k + 1]);
                }
                m.dof_parentid[dofadr] = lastdof[i];
                lastdof[i] = dofadr as i32;
                dofadr += 1;
            }

            jntadr += 1;
            qposadr += pj.kind.nq();
        }

        if m.body_simple[i] != 0 {
            m.body_simple[i] = simple_body_level(pb, tree);
        }

        for &gid in &pb.geom_ids {
            let pg = &tree.geoms[gid];
            m.geom_type[gid] = pg.kind as i32;
            m.geom_contype[gid] = pg.contype;
            m.geom_conaffinity[gid] = pg.conaffinity;
            m.geom_condim[gid] = pg.condim;
            m.geom_bodyid[gid] = pg.bodyid as i32;
            m.geom_dataid[gid] = pg.dataid;
            m.geom_matid[gid] = pg.matid;
            m.geom_group[gid] = pg.group;
            m.geom_priority[gid] = pg.priority;
            m.geom_castshadow[gid] = pg.castshadow;
            for k in 0..3 {
                m.geom_size[3 * gid + k] = f64_to_real(pg.size[k]);
                m.geom_pos[3 * gid + k] = f64_to_real(pg.pos[k]);
                m.geom_friction[3 * gid + k] = f64_to_real(pg.friction[k]);
            }
            for k in 0..6 {
                m.geom_aabb[6 * gid + k] = f64_to_real(pg.aabb[k]);
                m.geom_surfacevel[6 * gid + k] = f64_to_real(pg.surfacevel[k]);
            }
            for k in 0..4 {
                m.geom_quat[4 * gid + k] = f64_to_real(pg.quat[k]);
            }
            m.geom_solref[MJ_NREF * gid..MJ_NREF * (gid + 1)].copy_from_slice(&pg.solref);
            m.geom_solimp[MJ_NIMP * gid..MJ_NIMP * (gid + 1)].copy_from_slice(&pg.solimp);
            m.geom_margin[gid] = f64_to_real(pg.margin);
            m.geom_gap[gid] = f64_to_real(pg.gap);
            m.geom_adhesion[gid] = f64_to_real(pg.adhesion);
            m.geom_fluid[MJ_NFLUID * gid..MJ_NFLUID * (gid + 1)].copy_from_slice(&pg.fluid);
            for k in 0..tree.nuser.geom {
                m.geom_user[tree.nuser.geom * gid + k] = f64_to_real(pg.userdata[k]);
            }
            m.geom_rgba[4 * gid..4 * (gid + 1)].copy_from_slice(&pg.rgba);
            m.geom_rbound[gid] = f64_to_real(pg.rbound);
        }

        for &sid in &pb.site_ids {
            let ps = &tree.sites[sid];
            m.site_type[sid] = ps.kind as i32;
            m.site_bodyid[sid] = ps.bodyid as i32;
            m.site_dataid[sid] = ps.dataid;
            m.site_matid[sid] = ps.matid;
            m.site_group[sid] = ps.group;
            for k in 0..3 {
                m.site_size[3 * sid + k] = f64_to_real(ps.size[k]);
                m.site_pos[3 * sid + k] = f64_to_real(ps.pos[k]);
            }
            for k in 0..4 {
                m.site_quat[4 * sid + k] = f64_to_real(ps.quat[k]);
            }
            for k in 0..tree.nuser.site {
                m.site_user[tree.nuser.site * sid + k] = f64_to_real(ps.userdata[k]);
            }
            m.site_rgba[4 * sid..4 * (sid + 1)].copy_from_slice(&ps.rgba);
        }

        for &cid in &pb.cam_ids {
            let pc = &tree.cameras[cid];
            m.cam_bodyid[cid] = pc.bodyid as i32;
            m.cam_mode[cid] = pc.mode as i32;
            m.cam_targetbodyid[cid] = pc.targetbodyid;
            for k in 0..3 {
                m.cam_pos[3 * cid + k] = f64_to_real(pc.pos[k]);
            }
            for k in 0..4 {
                m.cam_quat[4 * cid + k] = f64_to_real(pc.quat[k]);
            }
            m.cam_projection[cid] = pc.proj as i32;
            m.cam_fovy[cid] = f64_to_real(pc.fovy);
            m.cam_ipd[cid] = f64_to_real(pc.ipd);
            m.cam_resolution[2 * cid..2 * (cid + 1)].copy_from_slice(&pc.resolution);
            m.cam_output[cid] = pc.output;
            m.cam_sensorsize[2 * cid..2 * (cid + 1)].copy_from_slice(&pc.sensor_size);
            m.cam_intrinsic[4 * cid..4 * (cid + 1)].copy_from_slice(&pc.intrinsic);
            m.cam_distortion[MJ_NDISTCOEF * cid..MJ_NDISTCOEF * (cid + 1)]
                .copy_from_slice(&pc.distortion);
            for k in 0..tree.nuser.cam {
                m.cam_user[tree.nuser.cam * cid + k] = f64_to_real(pc.userdata[k]);
            }
        }

        for &lid in &pb.light_ids {
            let pl = &tree.lights[lid];
            m.light_bodyid[lid] = pl.bodyid as i32;
            m.light_mode[lid] = pl.mode as i32;
            m.light_targetbodyid[lid] = pl.targetbodyid;
            m.light_type[lid] = pl.kind as i32;
            m.light_texid[lid] = pl.texid;
            m.light_castshadow[lid] = pl.castshadow;
            m.light_active[lid] = pl.active;
            for k in 0..3 {
                m.light_pos[3 * lid + k] = f64_to_real(pl.pos[k]);
                m.light_dir[3 * lid + k] = f64_to_real(pl.dir[k]);
            }
            m.light_bulbradius[lid] = pl.bulbradius;
            m.light_intensity[lid] = pl.intensity;
            m.light_range[lid] = pl.range;
            m.light_attenuation[3 * lid..3 * (lid + 1)].copy_from_slice(&pl.attenuation);
            m.light_cutoff[lid] = pl.cutoff;
            m.light_softness[lid] = pl.softness;
            m.light_exponent[lid] = pl.exponent;
            m.light_ambient[3 * lid..3 * (lid + 1)].copy_from_slice(&pl.ambient);
            m.light_diffuse[3 * lid..3 * (lid + 1)].copy_from_slice(&pl.diffuse);
            m.light_specular[3 * lid..3 * (lid + 1)].copy_from_slice(&pl.specular);
        }
    }

    // Trees & sleep policy.
    let mut tree_count = 0_i32;
    for i in 0..nv {
        if m.dof_parentid[i] == -1 {
            tree_count += 1;
        }
        m.dof_treeid[i] = tree_count - 1;
    }
    for i in 0..nbody {
        let wid = m.body_weldid[i] as usize;
        m.body_treeid[i] = if m.body_dofnum[wid] > 0 {
            m.dof_treeid[m.body_dofadr[wid] as usize]
        } else {
            -1
        };
    }
    m.tree_sleep_policy.fill(SleepPolicy::Auto as i32);
    for i in 1..nbody {
        let pol = tree.bodies[i].sleep;
        if pol != SleepPolicy::Auto {
            let tid = m.body_treeid[i];
            if tid == -1 || tid == m.body_treeid[i - 1] {
                return Err(SpecError::new(
                    "sleep policy only allowed for movable root bodies",
                ));
            }
            m.tree_sleep_policy[tid as usize] = pol as i32;
        }
    }

    // Populate `dof_Madr`.
    let n_m_post = count_mass_nonzeros(&m.dof_parentid, Some(&mut m.dof_Madr));
    if n_m_post != m.nM as usize {
        return Err(SpecError::new("internal nM mismatch"));
    }

    Ok(bvh_adr)
}

fn copy_objects(
    m: &mut MjModel,
    spec: &MjSpec,
    tree: &CompiledTree,
    flexes: &CompiledFlexes,
    objs: &CompiledObjects,
    mut bvh_adr: usize,
    warnings: &mut Vec<String>,
) -> Result<(), SpecError> {
    // 1. Meshes.
    let mut oct_adr = 0_usize;
    let mut vert_adr = 0_usize;
    let mut normal_adr = 0_usize;
    let mut texcoord_adr = 0_usize;
    let mut face_adr = 0_usize;
    let mut graph_adr = 0_usize;
    let mut hullvert_adr = 0_usize;
    let mut hullblk_adr = 0_usize;
    let mut poly_adr = 0_usize;
    let mut polyvert_adr = 0_usize;
    let mut polymap_adr = 0_usize;

    for (i, pme) in tree.assets.meshes.iter().enumerate() {
        let nvert = pme.vert.len() / 3;
        let nnormal = pme.normal.len() / 3;
        let nface = pme.face.len() / 3;
        let ntexc = pme.texcoord.len() / 2;
        let npoly = pme.polygons.len();

        m.mesh_polyadr[i] = poly_adr as i32;
        m.mesh_polynum[i] = npoly as i32;
        m.mesh_vertadr[i] = vert_adr as i32;
        m.mesh_vertnum[i] = nvert as i32;
        m.mesh_normaladr[i] = normal_adr as i32;
        m.mesh_normalnum[i] = nnormal as i32;
        m.mesh_texcoordadr[i] = if ntexc > 0 { texcoord_adr as i32 } else { -1 };
        m.mesh_texcoordnum[i] = ntexc as i32;
        m.mesh_faceadr[i] = face_adr as i32;
        m.mesh_facenum[i] = nface as i32;
        m.mesh_graphadr[i] = if pme.graph.is_empty() {
            -1
        } else {
            graph_adr as i32
        };
        m.mesh_hullvertadr[i] = if pme.hull_blocks.nhullvert > 0 {
            hullvert_adr as i32
        } else {
            -1
        };
        m.mesh_bvhnum[i] = pme.bvh.nbvh as i32;
        m.mesh_bvhadr[i] = if pme.bvh.nbvh > 0 { bvh_adr as i32 } else { -1 };
        let noct_nodes = pme.octree.noct;
        m.mesh_octnum[i] = noct_nodes as i32;
        m.mesh_octadr[i] = if noct_nodes > 0 { oct_adr as i32 } else { -1 };

        for k in 0..3 {
            m.mesh_scale[3 * i + k] = f64_to_real(spec.meshes[i].scale[k]);
            m.mesh_pos[3 * i + k] = pme.pos[k];
        }
        for k in 0..4 {
            m.mesh_quat[4 * i + k] = pme.quat[k];
        }

        m.mesh_vert[3 * vert_adr..3 * (vert_adr + nvert)].copy_from_slice(&pme.vert);
        m.mesh_normal[3 * normal_adr..3 * (normal_adr + nnormal)].copy_from_slice(&pme.normal);
        m.mesh_face[3 * face_adr..3 * (face_adr + nface)].copy_from_slice(&pme.face);
        m.mesh_facenormal[3 * face_adr..3 * (face_adr + nface)].copy_from_slice(&pme.facenormal);
        if ntexc > 0 {
            m.mesh_texcoord[2 * texcoord_adr..2 * (texcoord_adr + ntexc)]
                .copy_from_slice(&pme.texcoord);
            m.mesh_facetexcoord[3 * face_adr..3 * (face_adr + nface)]
                .copy_from_slice(&pme.facetexcoord);
        }
        m.mesh_extrema[27 * i..27 * (i + 1)].copy_from_slice(&pme.extrema);

        if !pme.graph.is_empty() {
            m.mesh_graph[graph_adr..graph_adr + pme.graph.len()].copy_from_slice(&pme.graph);
        }
        if pme.hull_blocks.nhullvert > 0 {
            for v in 0..pme.hull_blocks.nhullvert {
                m.mesh_hullblk[2 * (hullvert_adr + v)] =
                    pme.hull_blocks.hullblk[2 * v] + hullblk_adr as i32;
                m.mesh_hullblk[2 * (hullvert_adr + v) + 1] =
                    pme.hull_blocks.hullblk[2 * v + 1] + hullblk_adr as i32;
            }
            let nb = pme.hull_blocks.nhullblk;
            m.mesh_hulledge_vert[12 * hullblk_adr..12 * (hullblk_adr + nb)]
                .copy_from_slice(&pme.hull_blocks.hulledge_vert);
            m.mesh_hulledge_id[4 * hullblk_adr..4 * (hullblk_adr + nb)]
                .copy_from_slice(&pme.hull_blocks.hulledge_id);
            hullblk_adr += nb;
        }

        // Polygons & vertex-to-polygon map.
        for p in 0..npoly {
            for k in 0..3 {
                m.mesh_polynormal[3 * (poly_adr + p) + k] = pme.polygon_normals[3 * p + k];
            }
            let pv = &pme.polygons[p];
            m.mesh_polyvertadr[poly_adr + p] = polyvert_adr as i32;
            m.mesh_polyvertnum[poly_adr + p] = pv.len() as i32;
            m.mesh_polyvert[polyvert_adr..polyvert_adr + pv.len()].copy_from_slice(pv);
            polyvert_adr += pv.len();
        }
        for (v, plist) in pme.polygon_map.iter().enumerate() {
            m.mesh_polymapadr[vert_adr + v] = polymap_adr as i32;
            m.mesh_polymapnum[vert_adr + v] = plist.len() as i32;
            m.mesh_polymap[polymap_adr..polymap_adr + plist.len()].copy_from_slice(plist);
            polymap_adr += plist.len();
        }

        // Mesh BVH.
        let nbvh = pme.bvh.nbvh;
        if nbvh > 0 {
            m.bvh_aabb[6 * bvh_adr..6 * (bvh_adr + nbvh)].copy_from_slice(&pme.bvh.aabb);
            m.bvh_child[2 * bvh_adr..2 * (bvh_adr + nbvh)].copy_from_slice(&pme.bvh.child);
            m.bvh_depth[bvh_adr..bvh_adr + nbvh].copy_from_slice(&pme.bvh.depth);
            m.bvh_nodeid[bvh_adr..bvh_adr + nbvh].copy_from_slice(&pme.bvh.nodeid);
        }

        // Mesh Octree.
        if noct_nodes > 0 {
            m.oct_aabb[6 * oct_adr..6 * (oct_adr + noct_nodes)].copy_from_slice(&pme.octree.aabb);
            m.oct_child[8 * oct_adr..8 * (oct_adr + noct_nodes)].copy_from_slice(&pme.octree.child);
            m.oct_depth[oct_adr..oct_adr + noct_nodes].copy_from_slice(&pme.octree.depth);
            m.oct_coeff[8 * oct_adr..8 * (oct_adr + noct_nodes)].copy_from_slice(&pme.octree.coeff);
        }

        poly_adr += npoly;
        vert_adr += nvert;
        normal_adr += nnormal;
        texcoord_adr += ntexc;
        face_adr += nface;
        graph_adr += pme.graph.len();
        hullvert_adr += pme.hull_blocks.nhullvert;
        bvh_adr += nbvh;
        oct_adr += noct_nodes;
    }

    // 1b. Flexes (`user_model.cc:3530-3803`).
    {
        let mut f_vert_adr = 0_usize;
        let mut f_node_adr = 0_usize;
        let mut f_edge_adr = 0_usize;
        let mut f_elem_adr = 0_usize;
        let mut f_elemdata_adr = 0_usize;
        let mut f_elemedge_adr = 0_usize;
        let mut f_shelldata_adr = 0_usize;
        let mut f_cell_adr = 0_usize;
        let mut f_cagevert_adr = 0_usize;
        let mut f_texcoord_adr = 0_usize;
        let mut f_stiffness_adr = 0_usize;
        let mut f_bending_adr = 0_usize;
        let mut flex_padr: i32 = tree
            .joints
            .iter()
            .filter(|j| j.springyield > 0.0)
            .map(|j| j.kind.nq() as i32)
            .sum();
        for ten in &objs.tendons {
            if ten.springyield > 0.0 {
                flex_padr += 2;
            }
        }

        for (i, pfl) in flexes.flexes.iter().enumerate() {
            m.flex_contype[i] = pfl.contype;
            m.flex_conaffinity[i] = pfl.conaffinity;
            m.flex_condim[i] = pfl.condim;
            m.flex_matid[f_elem_adr..f_elem_adr + pfl.nelem].copy_from_slice(&pfl.elemmatid);
            m.flex_group[i] = pfl.group;
            m.flex_priority[i] = pfl.priority;
            m.flex_solref[MJ_NREF * i..MJ_NREF * (i + 1)].copy_from_slice(&pfl.solref);
            m.flex_solimp[MJ_NIMP * i..MJ_NIMP * (i + 1)].copy_from_slice(&pfl.solimp);
            m.flex_radius[i] = f64_to_real(pfl.radius);
            for k in 0..3 {
                m.flex_size[3 * i + k] = f64_to_real(pfl.size[k]);
                m.flex_friction[3 * i + k] = f64_to_real(pfl.friction[k]);
            }
            m.flex_margin[i] = f64_to_real(pfl.margin);
            m.flex_gap[i] = f64_to_real(pfl.gap);
            m.flex_rgba[4 * i..4 * (i + 1)].copy_from_slice(&pfl.rgba);

            // Elasticity & plasticity.
            if pfl.stiffness.is_empty() {
                m.flex_stiffnessadr[i] = -1;
            } else {
                m.flex_stiffnessadr[i] = f_stiffness_adr as i32;
                for (k, &v) in pfl.stiffness.iter().enumerate() {
                    m.flex_stiffness[f_stiffness_adr + k] = f64_to_real(v);
                }
            }
            if pfl.bending.is_empty() {
                m.flex_bendingadr[i] = -1;
            } else {
                m.flex_bendingadr[i] = f_bending_adr as i32;
                for (k, &v) in pfl.bending.iter().enumerate() {
                    m.flex_bending[f_bending_adr + k] = f64_to_real(v);
                }
            }
            m.flex_damping[i] = f64_to_real(pfl.damping);
            m.flex_yield[2 * i] = f64_to_real(pfl.stressyield[0]);
            m.flex_yield[2 * i + 1] = f64_to_real(pfl.stressyield[1]);
            let flex_pnum = pfl.plastic_num();
            m.flex_plasticadr[i] = if flex_pnum > 0 { flex_padr } else { -1 };
            m.flex_plasticmode[i] = if flex_pnum > 0 { pfl.plastic_mode() } else { 0 };
            flex_padr += flex_pnum as i32;

            // Mesh-like fields.
            m.flex_dim[i] = pfl.dim;
            m.flex_vertadr[i] = f_vert_adr as i32;
            m.flex_vertnum[i] = pfl.nvert as i32;
            m.flex_nodeadr[i] = f_node_adr as i32;
            m.flex_nodenum[i] = pfl.nnode as i32;
            m.flex_edgeadr[i] = f_edge_adr as i32;
            m.flex_edgenum[i] = pfl.nedge as i32;
            m.flex_elemadr[i] = f_elem_adr as i32;
            m.flex_elemdataadr[i] = f_elemdata_adr as i32;
            m.flex_elemedgeadr[i] = f_elemedge_adr as i32;
            let shellnum = pfl.shell.len() / (pfl.dim as usize);
            m.flex_shellnum[i] = shellnum as i32;
            m.flex_shelldataadr[i] = if shellnum > 0 {
                f_shelldata_adr as i32
            } else {
                -1
            };
            if pfl.texcoord.is_empty() {
                m.flex_texcoordadr[i] = -1;
                m.flex_elemtexcoord[f_elemdata_adr..f_elemdata_adr + pfl.elem.len()]
                    .copy_from_slice(&pfl.elem);
            } else {
                m.flex_texcoordadr[i] = f_texcoord_adr as i32;
                m.flex_texcoord[2 * f_texcoord_adr..2 * f_texcoord_adr + pfl.texcoord.len()]
                    .copy_from_slice(&pfl.texcoord);
                m.flex_elemtexcoord[f_elemdata_adr..f_elemdata_adr + pfl.elemtexcoord.len()]
                    .copy_from_slice(&pfl.elemtexcoord);
            }
            m.flex_elemnum[i] = pfl.nelem as i32;
            m.flex_elem[f_elemdata_adr..f_elemdata_adr + pfl.elem.len()].copy_from_slice(&pfl.elem);
            m.flex_elemedge[f_elemedge_adr..f_elemedge_adr + pfl.edgeidx.len()]
                .copy_from_slice(&pfl.edgeidx);
            m.flex_elemlayer[f_elem_adr..f_elem_adr + pfl.nelem].copy_from_slice(&pfl.elemlayer);
            if shellnum > 0 {
                m.flex_shell[f_shelldata_adr..f_shelldata_adr + pfl.shell.len()]
                    .copy_from_slice(&pfl.shell);
            }
            m.flex_edgestiffness[i] = f64_to_real(pfl.edgestiffness);
            m.flex_edgedamping[i] = f64_to_real(pfl.edgedamping);
            m.flex_rigid[i] = pfl.rigid;
            m.flex_centered[i] = pfl.centered;
            m.flex_flatskin[i] = pfl.flatskin;
            m.flex_selfcollide[i] = pfl.selfcollide as i32;
            m.flex_activelayers[i] = pfl.activelayers;
            m.flex_passive[i] = pfl.passive;
            m.flex_adhesion[i] = f64_to_real(pfl.adhesion);
            m.flex_adhesionside[i] = pfl.adhesionside;
            let nbvh = pfl.bvh.nbvh;
            m.flex_bvhnum[i] = nbvh as i32;
            m.flex_bvhadr[i] = if nbvh > 0 { bvh_adr as i32 } else { -1 };

            // Equality constraint referencing this flex.
            m.flex_edgeequality[i] = 0;
            for eq in &spec.equalities {
                if eq.name1 == pfl.name {
                    if eq.kind == EqualityType::Flex {
                        m.flex_edgeequality[i] = 1;
                        break;
                    }
                    if eq.kind == EqualityType::FlexStrain {
                        m.flex_edgeequality[i] = 3;
                        break;
                    }
                }
            }
            if !pfl.rigid
                && m.flex_edgeequality[i] == 0
                && pfl.edgestiffness == 0.0
                && pfl.edgedamping == 0.0
                && pfl.damping == 0.0
                && pfl.bending.is_empty()
            {
                warnings.push(format!(
                    "flex '{}' is not rigid and has no equality constraints or passive forces",
                    pfl.name
                ));
            }

            // Copy dynamic flex BVH topology (`copy_aabb = false`: dynamic AABBs live in MjData).
            if nbvh > 0 {
                m.bvh_child[2 * bvh_adr..2 * (bvh_adr + nbvh)].copy_from_slice(&pfl.bvh.child);
                m.bvh_depth[bvh_adr..bvh_adr + nbvh].copy_from_slice(&pfl.bvh.depth);
                m.bvh_nodeid[bvh_adr..bvh_adr + nbvh].copy_from_slice(&pfl.bvh.nodeid);
            }

            // `flex_vert` and `flex_node`.
            if pfl.centered && !pfl.interpolated {
                m.flex_vert[3 * f_vert_adr..3 * (f_vert_adr + pfl.nvert)].fill(0.0 as Real);
            } else {
                for k in 0..3 * pfl.nvert {
                    m.flex_vert[3 * f_vert_adr + k] = f64_to_real(pfl.vert[k]);
                }
            }
            if pfl.centered && pfl.interpolated {
                m.flex_node[3 * f_node_adr..3 * (f_node_adr + pfl.nnode)].fill(0.0 as Real);
            } else if pfl.interpolated {
                for k in 0..3 * pfl.nnode {
                    m.flex_node[3 * f_node_adr + k] = f64_to_real(pfl.node[k]);
                }
            }

            // `flex_vert0` and `flex_vertcell`.
            for k in 0..3 * pfl.nvert {
                m.flex_vert0[3 * f_vert_adr + k] = f64_to_real(pfl.vert0[k]);
            }
            m.flex_vertcell[f_vert_adr..f_vert_adr + pfl.nvert].copy_from_slice(&pfl.vertcell);

            // `flex_cellempty` and `flex_cagediag`.
            let ncell = pfl.num_cells();
            m.flex_celladr[i] = if ncell > 0 { f_cell_adr as i32 } else { -1 };
            if pfl.interpolated && pfl.elastic2d != 0 {
                let has_diag = pfl.cage_diag.len() == ncell;
                for k in 0..ncell {
                    m.flex_cellempty[f_cell_adr + k] = false;
                    m.flex_cagediag[f_cell_adr + k] = has_diag && pfl.cage_diag[k];
                }
            } else {
                let has_empty = pfl.cell_empty.len() == ncell;
                for k in 0..ncell {
                    m.flex_cellempty[f_cell_adr + k] = has_empty && pfl.cell_empty[k];
                    m.flex_cagediag[f_cell_adr + k] = false;
                }
            }
            f_cell_adr += ncell;

            // Shell cage vertex binding.
            if pfl.interpolated && pfl.elastic2d != 0 {
                m.flex_cagevertadr[i] = if pfl.nvert > 0 {
                    f_cagevert_adr as i32
                } else {
                    -1
                };
                if pfl.nvert > 0 {
                    m.flex_vertnode[4 * f_cagevert_adr..4 * (f_cagevert_adr + pfl.nvert)]
                        .copy_from_slice(&pfl.vertnode);
                    for k in 0..4 * pfl.nvert {
                        m.flex_vertweight[4 * f_cagevert_adr + k] = f64_to_real(pfl.vertweight[k]);
                    }
                }
                f_cagevert_adr += pfl.nvert;
            } else {
                m.flex_cagevertadr[i] = -1;
            }

            // `flex_node0`.
            for k in 0..3 * pfl.nnode {
                m.flex_node0[3 * f_node_adr + k] = f64_to_real(pfl.node0[k]);
            }

            // `flex_vertbodyid` and `flex_nodebodyid`.
            if pfl.rigid {
                m.flex_vertbodyid[f_vert_adr..f_vert_adr + pfl.nvert].fill(pfl.vertbodyid[0]);
                if pfl.nnode > 0 {
                    m.flex_nodebodyid[f_node_adr..f_node_adr + pfl.nnode].fill(pfl.nodebodyid[0]);
                }
            } else {
                m.flex_vertbodyid[f_vert_adr..f_vert_adr + pfl.nvert]
                    .copy_from_slice(&pfl.vertbodyid);
                if pfl.nnode > 0 {
                    m.flex_nodebodyid[f_node_adr..f_node_adr + pfl.nnode]
                        .copy_from_slice(&pfl.nodebodyid);
                }
            }

            // `flex_interp`: positive = volumetric, negative = shell cage.
            m.flex_interp[i] = if pfl.elastic2d != 0 {
                -pfl.order
            } else {
                pfl.order
            };

            if m.flex_passive[i] != 0 && (m.flex_rigid[i] || m.flex_dim[i] < 2) {
                warnings.push(format!(
                    "flex '{}' has passive contact, which is not supported for rigid or 1D flexes: attribute ignored",
                    pfl.name
                ));
            }

            m.flex_cellnum[3 * i] = pfl.cellcount[0];
            m.flex_cellnum[3 * i + 1] = pfl.cellcount[1];
            m.flex_cellnum[3 * i + 2] = pfl.cellcount[2];

            // Edges, flaps, and `flexedge_rigid`.
            for k in 0..pfl.nedge {
                let (e0, e1) = pfl.edge[k];
                m.flex_edge[2 * (f_edge_adr + k)] = e0;
                m.flex_edge[2 * (f_edge_adr + k) + 1] = e1;
                if pfl.dim == 2 && !pfl.flaps.is_empty() {
                    m.flex_edgeflap[2 * (f_edge_adr + k)] = pfl.flaps[k].vertices[2];
                    m.flex_edgeflap[2 * (f_edge_adr + k) + 1] = pfl.flaps[k].vertices[3];
                } else {
                    m.flex_edgeflap[2 * (f_edge_adr + k)] = -1;
                    m.flex_edgeflap[2 * (f_edge_adr + k) + 1] = -1;
                }
                m.flexedge_rigid[f_edge_adr + k] = if pfl.rigid {
                    true
                } else if !pfl.interpolated {
                    let b1 = pfl.vertbodyid[e0 as usize] as usize;
                    let b2 = pfl.vertbodyid[e1 as usize] as usize;
                    tree.bodies[b1].weldid == tree.bodies[b2].weldid
                } else {
                    false
                };
            }

            f_vert_adr += pfl.nvert;
            f_node_adr += pfl.nnode;
            f_edge_adr += pfl.nedge;
            f_elem_adr += pfl.nelem;
            f_elemdata_adr += (pfl.dim as usize + 1) * pfl.nelem;
            f_elemedge_adr += K_NUM_EDGES[(pfl.dim - 1) as usize] * pfl.nelem;
            f_shelldata_adr += pfl.shell.len();
            f_texcoord_adr += pfl.texcoord.len() / 2;
            bvh_adr += nbvh;
            f_stiffness_adr += pfl.stiffness.len();
            f_bending_adr += pfl.bending.len();
        }
    }

    // 2. Skins.
    let mut s_vadr = 0_usize;
    let mut s_fadr = 0_usize;
    let mut s_tadr = 0_usize;
    let mut s_badr = 0_usize;
    let mut s_bvadr = 0_usize;
    for (i, sk) in tree.assets.skins.iter().enumerate() {
        let nv = sk.vert.len() / 3;
        let nf = sk.face.len() / 3;
        let nt = sk.texcoord.len() / 2;
        let nb = sk.bodyname.len();
        m.skin_matid[i] = tree.assets.skin_matids[i];
        m.skin_group[i] = tree.assets.skin_group[i];
        m.skin_rgba[4 * i..4 * (i + 1)].copy_from_slice(&tree.assets.skin_rgba[i]);
        m.skin_inflate[i] = tree.assets.skin_inflate[i];
        m.skin_vertadr[i] = s_vadr as i32;
        m.skin_vertnum[i] = nv as i32;
        m.skin_texcoordadr[i] = if nt > 0 { s_tadr as i32 } else { -1 };
        m.skin_faceadr[i] = s_fadr as i32;
        m.skin_facenum[i] = nf as i32;
        m.skin_boneadr[i] = s_badr as i32;
        m.skin_bonenum[i] = nb as i32;

        m.skin_vert[3 * s_vadr..3 * (s_vadr + nv)].copy_from_slice(&sk.vert);
        if nt > 0 {
            m.skin_texcoord[2 * s_tadr..2 * (s_tadr + nt)].copy_from_slice(&sk.texcoord);
        }
        m.skin_face[3 * s_fadr..3 * (s_fadr + nf)].copy_from_slice(&sk.face);
        m.skin_bonebindpos[3 * s_badr..3 * (s_badr + nb)].copy_from_slice(&sk.bindpos);
        m.skin_bonebindquat[4 * s_badr..4 * (s_badr + nb)].copy_from_slice(&sk.bindquat);
        m.skin_bonebodyid[s_badr..s_badr + nb].copy_from_slice(&tree.assets.skin_bodyids[i]);
        for j in 0..nb {
            let cnt = sk.vertid[j].len();
            m.skin_bonevertadr[s_badr + j] = s_bvadr as i32;
            m.skin_bonevertnum[s_badr + j] = cnt as i32;
            m.skin_bonevertid[s_bvadr..s_bvadr + cnt].copy_from_slice(&sk.vertid[j]);
            m.skin_bonevertweight[s_bvadr..s_bvadr + cnt].copy_from_slice(&sk.vertweight[j]);
            s_bvadr += cnt;
        }
        s_vadr += nv;
        s_tadr += nt;
        s_fadr += nf;
        s_badr += nb;
    }

    // 3. HFields.
    let mut hf_adr = 0_usize;
    for (i, hf) in tree.assets.hfields.iter().enumerate() {
        for k in 0..4 {
            m.hfield_size[4 * i + k] = f64_to_real(tree.assets.hfield_size[i][k]);
        }
        m.hfield_nrow[i] = hf.nrow;
        m.hfield_ncol[i] = hf.ncol;
        m.hfield_adr[i] = hf_adr as i32;
        m.hfield_data[hf_adr..hf_adr + hf.data.len()].copy_from_slice(&hf.data);
        hf_adr += hf.data.len();
    }

    // 4. Textures.
    let mut tex_adr = 0_i64;
    for (i, tex) in tree.assets.textures.iter().enumerate() {
        m.tex_type[i] = tree.assets.texture_types[i] as i32;
        m.tex_colorspace[i] = tree.assets.texture_colorspaces[i] as i32;
        m.tex_height[i] = tex.height;
        m.tex_width[i] = tex.width;
        m.tex_nchannel[i] = tex.nchannel;
        if tree.assets.texture_embedded[i] {
            m.tex_adr[i] = tex_adr;
            let start = tex_adr as usize;
            m.tex_data[start..start + tex.data.len()].copy_from_slice(&tex.data);
            tex_adr += tex.data.len() as i64;
        } else {
            m.tex_adr[i] = -1;
        }
    }

    // 5. Materials.
    for (i, mat) in tree.assets.materials.iter().enumerate() {
        m.mat_texid[MJ_NTEXROLE * i..MJ_NTEXROLE * (i + 1)].copy_from_slice(&mat.texid);
        m.mat_texuniform[i] = mat.texuniform;
        m.mat_texrepeat[2 * i..2 * (i + 1)].copy_from_slice(&mat.texrepeat);
        m.mat_emission[i] = mat.emission;
        m.mat_specular[i] = mat.specular;
        m.mat_shininess[i] = mat.shininess;
        m.mat_reflectance[i] = mat.reflectance;
        m.mat_metallic[i] = mat.metallic;
        m.mat_roughness[i] = mat.roughness;
        m.mat_rgba[4 * i..4 * (i + 1)].copy_from_slice(&mat.rgba);
    }

    // 6. Pairs & Excludes.
    for (i, p) in objs.pairs.iter().enumerate() {
        m.pair_dim[i] = p.condim;
        m.pair_geom1[i] = p.geom1 as i32;
        m.pair_geom2[i] = p.geom2 as i32;
        m.pair_signature[i] = p.signature;
        m.pair_solref[MJ_NREF * i..MJ_NREF * (i + 1)].copy_from_slice(&p.solref);
        m.pair_solreffriction[MJ_NREF * i..MJ_NREF * (i + 1)].copy_from_slice(&p.solreffriction);
        m.pair_solimp[MJ_NIMP * i..MJ_NIMP * (i + 1)].copy_from_slice(&p.solimp);
        m.pair_margin[i] = f64_to_real(p.margin);
        m.pair_gap[i] = f64_to_real(p.gap);
        m.pair_adhesion[i] = f64_to_real(p.adhesion);
        for k in 0..5 {
            m.pair_friction[5 * i + k] = f64_to_real(p.friction[k]);
        }
    }
    for (i, ex) in objs.excludes.iter().enumerate() {
        m.exclude_signature[i] = ex.signature;
    }

    // 7. Equalities.
    for (i, eq) in objs.equalities.iter().enumerate() {
        m.eq_type[i] = eq.kind as i32;
        m.eq_obj1id[i] = eq.obj1id;
        m.eq_obj2id[i] = eq.obj2id;
        m.eq_objtype[i] = eq.objtype as i32;
        m.eq_active0[i] = eq.active0;
        m.eq_solref[MJ_NREF * i..MJ_NREF * (i + 1)].copy_from_slice(&eq.solref);
        m.eq_solimp[MJ_NIMP * i..MJ_NIMP * (i + 1)].copy_from_slice(&eq.solimp);
        for k in 0..MJ_NEQDATA {
            m.eq_data[MJ_NEQDATA * i + k] = f64_to_real(eq.data[k]);
        }
    }

    // 8. Tendons & wraps.
    let mut wadr = 0_usize;
    let mut plastic_adr: i32 = tree
        .joints
        .iter()
        .filter(|j| j.springyield > 0.0)
        .map(|j| j.kind.nq() as i32)
        .sum();
    for (i, ten) in objs.tendons.iter().enumerate() {
        m.tendon_type[i] = ten.kind as i32;
        m.tendon_adr[i] = wadr as i32;
        m.tendon_num[i] = ten.path.len() as i32;
        m.tendon_matid[i] = ten.matid;
        m.tendon_group[i] = ten.group;
        m.tendon_plasticadr[i] = if ten.springyield > 0.0 {
            let a = plastic_adr;
            plastic_adr += 2;
            a
        } else {
            -1
        };
        m.tendon_limited[i] = ten.limited;
        m.tendon_actfrclimited[i] = ten.actfrclimited;
        m.tendon_width[i] = f64_to_real(ten.width);
        m.tendon_solref_lim[MJ_NREF * i..MJ_NREF * (i + 1)].copy_from_slice(&ten.solref_limit);
        m.tendon_solimp_lim[MJ_NIMP * i..MJ_NIMP * (i + 1)].copy_from_slice(&ten.solimp_limit);
        m.tendon_solref_fri[MJ_NREF * i..MJ_NREF * (i + 1)].copy_from_slice(&ten.solref_friction);
        m.tendon_solimp_fri[MJ_NIMP * i..MJ_NIMP * (i + 1)].copy_from_slice(&ten.solimp_friction);
        m.tendon_range[2 * i] = f64_to_real(ten.range[0]);
        m.tendon_range[2 * i + 1] = f64_to_real(ten.range[1]);
        m.tendon_actfrcrange[2 * i] = f64_to_real(ten.actfrcrange[0]);
        m.tendon_actfrcrange[2 * i + 1] = f64_to_real(ten.actfrcrange[1]);
        m.tendon_margin[i] = f64_to_real(ten.margin);
        m.tendon_stiffness[i] = f64_to_real(ten.stiffness[0]);
        for k in 0..MJ_NPOLY {
            m.tendon_stiffnesspoly[MJ_NPOLY * i + k] = f64_to_real(ten.stiffness[k + 1]);
            m.tendon_dampingpoly[MJ_NPOLY * i + k] = f64_to_real(ten.damping[k + 1]);
        }
        m.tendon_damping[i] = f64_to_real(ten.damping[0]);
        m.tendon_armature[i] = f64_to_real(ten.armature);
        m.tendon_frictionloss[i] = f64_to_real(ten.frictionloss);
        m.tendon_lengthspring[2 * i] = f64_to_real(ten.springlength[0]);
        m.tendon_lengthspring[2 * i + 1] = f64_to_real(ten.springlength[1]);
        m.tendon_springyield[i] = f64_to_real(ten.springyield);
        for k in 0..tree.nuser.tendon {
            m.tendon_user[tree.nuser.tendon * i + k] = f64_to_real(ten.userdata[k]);
        }
        m.tendon_rgba[4 * i..4 * (i + 1)].copy_from_slice(&ten.rgba);

        for (j, w) in ten.path.iter().enumerate() {
            m.wrap_type[wadr + j] = w.kind as i32;
            m.wrap_objid[wadr + j] = w.objid;
            m.wrap_prm[wadr + j] = match w.kind {
                WrapType::Sphere | WrapType::Cylinder => f64_to_real(f64::from(w.sideid)),
                WrapType::Spool => f64_to_real(2.0 * core::f64::consts::PI * w.turns),
                _ => f64_to_real(w.prm),
            };
        }
        wadr += ten.path.len();
    }

    // 9. Actuators.
    let mut act_adr = 0_i32;
    let mut delay_adr = 0_i32;
    let mut ctrladr = 0_usize;
    let mut outadr = 0_usize;
    for (i, a) in objs.actuators.iter().enumerate() {
        m.actuator_trntype[i] = a.trntype as i32;
        m.actuator_dyntype[i] = a.dyntype as i32;
        m.actuator_gaintype[i] = a.gaintype as i32;
        m.actuator_biastype[i] = a.biastype as i32;
        m.actuator_trnid[2 * i] = a.trnid[0];
        m.actuator_trnid[2 * i + 1] = a.trnid[1];
        m.actuator_actnum[i] = a.actdim;
        m.actuator_actadr[i] = if a.actdim > 0 { act_adr } else { -1 };
        act_adr += a.actdim;
        m.actuator_group[i] = a.group;

        m.actuator_ctrladr[i] = ctrladr as i32;
        m.actuator_ctrlnum[i] = a.ctrlnum as i32;
        m.actuator_ctrlspec[i] = a.ctrlspec;
        for k in 0..a.ctrlnum {
            let j = ctrladr + k;
            m.actuator_ctrllimited[j] = a.ctrllimiteds[k];
            m.actuator_ctrlrange[2 * j] = f64_to_real(a.ctrlranges[k][0]);
            m.actuator_ctrlrange[2 * j + 1] = f64_to_real(a.ctrlranges[k][1]);
        }
        ctrladr += a.ctrlnum;

        m.actuator_outadr[i] = outadr as i32;
        m.actuator_outnum[i] = a.outnum as i32;
        for j in outadr..outadr + a.outnum {
            for k in 0..6 {
                m.actuator_gear[6 * j + k] = f64_to_real(a.gear[k]);
            }
            m.actuator_lengthrange[2 * j] = f64_to_real(a.lengthrange[0]);
            m.actuator_lengthrange[2 * j + 1] = f64_to_real(a.lengthrange[1]);
        }
        outadr += a.outnum;

        m.actuator_delay[i] = f64_to_real(a.delay);
        m.actuator_history[2 * i] = a.nsample;
        m.actuator_history[2 * i + 1] = a.interp;
        if a.nsample > 0 {
            m.actuator_historyadr[i] = delay_adr;
            let sz = history_buffer_size(a.nsample, a.ctrlnum).expect("validated") as i32;
            delay_adr += sz;
        } else {
            m.actuator_historyadr[i] = -1;
        }

        m.actuator_actlimited[i] = a.actlimited;
        m.actuator_actearly[i] = a.actearly;
        m.actuator_cranklength[i] = f64_to_real(a.cranklength);
        m.actuator_damping[i] = f64_to_real(a.damping[0]);
        for k in 0..MJ_NPOLY {
            m.actuator_dampingpoly[MJ_NPOLY * i + k] = f64_to_real(a.damping[k + 1]);
        }
        m.actuator_armature[i] = f64_to_real(a.armature);
        for k in 0..MJ_NDYN {
            m.actuator_dynprm[MJ_NDYN * i + k] = f64_to_real(a.dynprm[k]);
        }
        for k in 0..MJ_NGAIN {
            m.actuator_gainprm[MJ_NGAIN * i + k] = f64_to_real(a.gainprm[k]);
        }
        for k in 0..MJ_NBIAS {
            m.actuator_biasprm[MJ_NBIAS * i + k] = f64_to_real(a.biasprm[k]);
        }
        m.actuator_actrange[2 * i] = f64_to_real(a.actrange[0]);
        m.actuator_actrange[2 * i + 1] = f64_to_real(a.actrange[1]);
        m.actuator_forcelimited[i] = a.forcelimited;
        m.actuator_forcerange[2 * i] = f64_to_real(a.forcerange[0]);
        m.actuator_forcerange[2 * i + 1] = f64_to_real(a.forcerange[1]);
        for k in 0..tree.nuser.actuator {
            m.actuator_user[tree.nuser.actuator * i + k] = f64_to_real(a.userdata[k]);
        }
    }

    // 10. Sensors.
    let mut sadr = 0_usize;
    for (i, s) in objs.sensors.iter().enumerate() {
        m.sensor_type[i] = s.kind as i32;
        m.sensor_datatype[i] = s.datatype as i32;
        m.sensor_needstage[i] = s.needstage as i32;
        m.sensor_objtype[i] = s.objtype as i32;
        m.sensor_objid[i] = s.objid;
        m.sensor_reftype[i] = s.reftype as i32;
        m.sensor_refid[i] = s.refid;
        m.sensor_intprm[MJ_NSENS * i..MJ_NSENS * (i + 1)].copy_from_slice(&s.intprm);
        m.sensor_dim[i] = s.dim as i32;
        m.sensor_adr[i] = sadr as i32;
        m.sensor_cutoff[i] = f64_to_real(s.cutoff);
        m.sensor_noise[i] = f64_to_real(s.noise);
        m.sensor_delay[i] = f64_to_real(s.delay);
        m.sensor_history[2 * i] = s.nsample;
        m.sensor_history[2 * i + 1] = s.interp;
        m.sensor_interval[2 * i] = f64_to_real(s.interval[0]);
        m.sensor_interval[2 * i + 1] = f64_to_real(s.interval[1]);
        if s.nsample > 0 {
            m.sensor_historyadr[i] = delay_adr;
            let sz = history_buffer_size(s.nsample, s.dim).expect("validated") as i32;
            delay_adr += sz;
        } else {
            m.sensor_historyadr[i] = -1;
        }
        for k in 0..tree.nuser.sensor {
            m.sensor_user[tree.nuser.sensor * i + k] = f64_to_real(s.userdata[k]);
        }
        sadr += s.dim;
    }

    // 11. Numerics, Texts, Tuples.
    let mut nadr = 0_usize;
    for (i, n) in objs.numerics.iter().enumerate() {
        m.numeric_adr[i] = nadr as i32;
        m.numeric_size[i] = n.data.len() as i32;
        for (j, &v) in n.data.iter().enumerate() {
            m.numeric_data[nadr + j] = f64_to_real(v);
        }
        nadr += n.data.len();
    }

    let mut tadr = 0_usize;
    for (i, t) in objs.texts.iter().enumerate() {
        m.text_adr[i] = tadr as i32;
        m.text_size[i] = (t.data.len() + 1) as i32;
        append_cstr(&mut m.text_data, &mut tadr, &t.data);
    }

    let mut tup_adr = 0_usize;
    for (i, tup) in objs.tuples.iter().enumerate() {
        m.tuple_adr[i] = tup_adr as i32;
        m.tuple_size[i] = tup.objtype.len() as i32;
        for j in 0..tup.objtype.len() {
            m.tuple_objtype[tup_adr + j] = tup.objtype[j] as i32;
            m.tuple_objid[tup_adr + j] = tup.objid[j];
            m.tuple_objprm[tup_adr + j] = f64_to_real(tup.objprm[j]);
        }
        tup_adr += tup.objtype.len();
    }

    // 12. Keyframes.
    {
        let mut key_names = std::collections::HashSet::new();
        for key in &spec.keys {
            if !key.name.is_empty() && !key_names.insert(key.name.as_str()) {
                return Err(SpecError::new(format!(
                    "repeated name '{}' in key",
                    key.name
                )));
            }
        }
    }
    let nq = m.nq as usize;
    let nv = m.nv as usize;
    let na = m.na as usize;
    let nu = m.nu as usize;
    let nmocap = m.nmocap as usize;
    let nplastic = m.nplastic as usize;
    for (i, key) in spec.keys.iter().enumerate() {
        m.key_time[i] = f64_to_real(key.time);

        if let Some(tag) = &key.pending_tag {
            for k in 0..nq {
                m.key_qpos[i * nq + k] = m.qpos0[k];
            }
            for j in &tree.joints {
                if let Some((_, vals)) = j.pending_qpos.iter().find(|(t, _)| t == tag) {
                    let cnt = vals.len().min(j.kind.nq());
                    for k in 0..cnt {
                        m.key_qpos[i * nq + j.qposadr + k] = f64_to_real(vals[k]);
                    }
                }
                if let Some((_, vals)) = j.pending_qvel.iter().find(|(t, _)| t == tag) {
                    let cnt = vals.len().min(j.kind.nv());
                    for k in 0..cnt {
                        m.key_qvel[i * nv + j.dofadr + k] = f64_to_real(vals[k]);
                    }
                }
            }
            for (ai, a) in objs.actuators.iter().enumerate() {
                if let Some((_, vals)) = a.pending_act.iter().find(|(t, _)| t == tag) {
                    let adr = m.actuator_actadr[ai];
                    let dim = m.actuator_actnum[ai].max(0) as usize;
                    if adr >= 0 {
                        let cnt = vals.len().min(dim);
                        for k in 0..cnt {
                            m.key_act[i * na + adr as usize + k] = f64_to_real(vals[k]);
                        }
                    }
                }
                if let Some((_, vals)) = a.pending_ctrl.iter().find(|(t, _)| t == tag) {
                    let adr = m.actuator_ctrladr[ai];
                    let dim = m.actuator_ctrlnum[ai].max(0) as usize;
                    if adr >= 0 {
                        let cnt = vals.len().min(dim);
                        for k in 0..cnt {
                            m.key_ctrl[i * nu + adr as usize + k] = f64_to_real(vals[k]);
                        }
                    }
                }
            }
            if nmocap > 0 {
                for b in &tree.bodies {
                    let mid = m.body_mocapid[b.id];
                    if mid >= 0 {
                        let mu = mid as usize;
                        if let Some((_, pos)) = b.pending_mpos.iter().find(|(t, _)| t == tag) {
                            for k in 0..3 {
                                m.key_mpos[i * 3 * nmocap + 3 * mu + k] = f64_to_real(pos[k]);
                            }
                        } else {
                            m.key_mpos[i * 3 * nmocap + 3 * mu..i * 3 * nmocap + 3 * (mu + 1)]
                                .copy_from_slice(&m.body_pos[3 * b.id..3 * (b.id + 1)]);
                        }
                        if let Some((_, quat)) = b.pending_mquat.iter().find(|(t, _)| t == tag) {
                            let mut q = *quat;
                            norm_vec(&mut q);
                            for k in 0..4 {
                                m.key_mquat[i * 4 * nmocap + 4 * mu + k] = f64_to_real(q[k]);
                            }
                        } else {
                            m.key_mquat[i * 4 * nmocap + 4 * mu..i * 4 * nmocap + 4 * (mu + 1)]
                                .copy_from_slice(&m.body_quat[4 * b.id..4 * (b.id + 1)]);
                        }
                    }
                }
            }
            continue;
        }

        if key.qpos.len() <= nq {
            let have = key.qpos.len();
            for k in 0..have {
                m.key_qpos[i * nq + k] = f64_to_real(key.qpos[k]);
            }
            for k in have..nq {
                m.key_qpos[i * nq + k] = m.qpos0[k];
            }
        } else {
            return Err(SpecError::new(format!(
                "keyframe '{}': invalid qpos size (expected {nq}, got {})",
                key.name,
                key.qpos.len()
            )));
        }

        if !key.qvel.is_empty() {
            if key.qvel.len() > nv {
                return Err(SpecError::new(format!(
                    "keyframe '{}': invalid qvel size (expected {nv}, got {})",
                    key.name,
                    key.qvel.len()
                )));
            }
            for k in 0..key.qvel.len() {
                m.key_qvel[i * nv + k] = f64_to_real(key.qvel[k]);
            }
        }

        if !key.act.is_empty() {
            if key.act.len() > na {
                return Err(SpecError::new(format!(
                    "keyframe '{}': invalid act size (expected {na}, got {})",
                    key.name,
                    key.act.len()
                )));
            }
            for k in 0..key.act.len() {
                m.key_act[i * na + k] = f64_to_real(key.act[k]);
            }
        }

        if nmocap == 0 {
            if !key.mpos.is_empty() {
                return Err(SpecError::new(format!(
                    "keyframe '{}': invalid mpos size",
                    key.name
                )));
            }
            if !key.mquat.is_empty() {
                return Err(SpecError::new(format!(
                    "keyframe '{}': invalid mquat size",
                    key.name
                )));
            }
        } else {
            if key.mpos.len() <= 3 * nmocap
                && (key.mpos.len() == 3 * nmocap || key.mpos.len() / 3 < nmocap)
            {
                let have_mc = key.mpos.len() / 3;
                for k in 0..key.mpos.len() {
                    m.key_mpos[i * 3 * nmocap + k] = f64_to_real(key.mpos[k]);
                }
                if have_mc < nmocap {
                    for b in 0..m.nbody as usize {
                        let mid = m.body_mocapid[b];
                        if mid >= 0 && (mid as usize) >= have_mc {
                            let mu = mid as usize;
                            m.key_mpos[i * 3 * nmocap + 3 * mu..i * 3 * nmocap + 3 * (mu + 1)]
                                .copy_from_slice(&m.body_pos[3 * b..3 * (b + 1)]);
                        }
                    }
                }
            } else {
                return Err(SpecError::new(format!(
                    "keyframe '{}': invalid mpos size",
                    key.name
                )));
            }

            if key.mquat.len() <= 4 * nmocap
                && (key.mquat.len() == 4 * nmocap || key.mquat.len() / 4 < nmocap)
            {
                let have_mc = key.mquat.len() / 4;
                for mu in 0..have_mc {
                    let mut q = [
                        key.mquat[4 * mu],
                        key.mquat[4 * mu + 1],
                        key.mquat[4 * mu + 2],
                        key.mquat[4 * mu + 3],
                    ];
                    norm_vec(&mut q);
                    for k in 0..4 {
                        m.key_mquat[i * 4 * nmocap + 4 * mu + k] = f64_to_real(q[k]);
                    }
                }
                if have_mc < nmocap {
                    for b in 0..m.nbody as usize {
                        let mid = m.body_mocapid[b];
                        if mid >= 0 && (mid as usize) >= have_mc {
                            let mu = mid as usize;
                            m.key_mquat[i * 4 * nmocap + 4 * mu..i * 4 * nmocap + 4 * (mu + 1)]
                                .copy_from_slice(&m.body_quat[4 * b..4 * (b + 1)]);
                        }
                    }
                }
            } else {
                return Err(SpecError::new(format!(
                    "keyframe '{}': invalid mquat size",
                    key.name
                )));
            }
        }

        if !key.ctrl.is_empty() {
            if key.ctrl.len() > nu {
                return Err(SpecError::new(format!(
                    "keyframe '{}': invalid ctrl size (expected {nu}, got {})",
                    key.name,
                    key.ctrl.len()
                )));
            }
            for k in 0..key.ctrl.len() {
                m.key_ctrl[i * nu + k] = f64_to_real(key.ctrl[k]);
            }
        }

        if !key.plastic.is_empty() {
            if key.plastic.len() > nplastic {
                return Err(SpecError::new(format!(
                    "keyframe '{}': invalid plastic size (expected {nplastic}, got {})",
                    key.name,
                    key.plastic.len()
                )));
            }
            for k in 0..key.plastic.len() {
                m.key_plastic[i * nplastic + k] = f64_to_real(key.plastic[k]);
            }
        }
    }

    Ok(())
}

fn finalize_simple(m: &mut MjModel) -> Result<(), SpecError> {
    let ntendon = m.ntendon as usize;
    let nactuator = m.nactuator as usize;
    let nv = m.nv as usize;

    for i in 0..ntendon {
        let mut arm = real_to_f64(m.tendon_armature[i]) != 0.0;
        for k in 0..nactuator {
            if m.actuator_trntype[k] == (TrnType::Tendon as i32)
                && m.actuator_trnid[2 * k] == i as i32
                && real_to_f64(m.actuator_armature[k]) != 0.0
            {
                arm = true;
            }
        }
        if !arm {
            continue;
        }
        let adr = m.tendon_adr[i] as usize;
        let num = m.tendon_num[i] as usize;
        for j in adr..adr + num {
            if let Some(bid) = wrap_body_id(m, j) {
                m.body_simple[bid] = 0;
            }
        }
    }

    let mut cnt = 0_i32;
    for i in (0..nv).rev() {
        if m.body_simple[m.dof_bodyid[i] as usize] != 0 {
            cnt += 1;
        } else {
            cnt = 0;
        }
        m.dof_simplenum[i] = cnt;
    }

    let mut n_od = 0_usize;
    for i in 0..nv {
        if m.dof_simplenum[i] == 0 {
            let mut j = m.dof_parentid[i];
            while j >= 0 {
                if j != i as i32 {
                    n_od += 1;
                }
                j = m.dof_parentid[j as usize];
            }
        }
    }
    if n_od + nv != m.nC as usize {
        return Err(SpecError::new(format!(
            "internal nC mismatch: pre={}, post={}",
            m.nC,
            n_od + nv
        )));
    }
    Ok(())
}

fn count_tendon_dofs(m: &MjModel, id: usize) -> usize {
    let nv = m.nv as usize;
    let adr = m.tendon_adr[id] as usize;
    let num = m.tendon_num[id] as usize;
    if m.tendon_type[id] == (TendonType::Fixed as i32) {
        return num;
    }
    let mut lca: Option<usize> = None;
    for j in 0..num {
        if let Some(bid) = wrap_body_id(m, adr + j) {
            lca = Some(match lca {
                None => bid,
                Some(cur) => body_lca(m, cur, bid),
            });
        }
    }
    let lca = lca.unwrap_or(0);
    let mut used = vec![false; nv];
    for j in 0..num {
        if let Some(mut bid) = wrap_body_id(m, adr + j) {
            while bid > lca {
                let da = m.body_dofadr[bid];
                let dn = m.body_dofnum[bid] as usize;
                if da >= 0 {
                    for k in 0..dn {
                        used[da as usize + k] = true;
                    }
                }
                bid = m.body_parentid[bid] as usize;
            }
        }
    }
    used.into_iter().filter(|&b| b).count()
}

fn count_n_jmom(m: &MjModel) -> usize {
    let nactuator = m.nactuator as usize;
    let nv = m.nv as usize;
    let mut count = 0_usize;
    for i in 0..nactuator {
        let id = m.actuator_trnid[2 * i] as usize;
        let Ok(trn) = TrnType::try_from(m.actuator_trntype[i]) else {
            continue;
        };
        match trn {
            TrnType::So3 => {
                count += if m.actuator_trnid[2 * i + 1] >= 0 {
                    3 * nv
                } else {
                    3
                };
            }
            TrnType::Joint | TrnType::JointInParent => {
                if let Ok(jt) = JointType::try_from(m.jnt_type[id]) {
                    count += jt.nv();
                }
            }
            TrnType::SliderCrank => {
                let id_slider = m.actuator_trnid[2 * i + 1] as usize;
                count += merge_chain(
                    m,
                    None,
                    m.site_bodyid[id] as usize,
                    m.site_bodyid[id_slider] as usize,
                    false,
                );
            }
            TrnType::Tendon => {
                count += count_tendon_dofs(m, id);
            }
            TrnType::Site => {
                let refid = m.actuator_trnid[2 * i + 1];
                let ref_body = if refid >= 0 {
                    m.site_bodyid[refid as usize] as usize
                } else {
                    0
                };
                count += merge_chain(m, None, m.site_bodyid[id] as usize, ref_body, true);
            }
            TrnType::Body => count += nv,
            TrnType::Undefined => {}
        }
    }
    count
}

fn compute_narena(m: &MjModel, memory: MjSize, nstack: MjSize) -> MjSize {
    if memory != -1 {
        return memory.max(0);
    }
    let nconmax = if m.nconmax == -1 {
        100_usize
    } else {
        m.nconmax as usize
    };
    let njmax = if m.njmax == -1 {
        500_usize
    } else {
        m.njmax as usize
    };
    let real_sz = core::mem::size_of::<Real>();
    let i32_sz = core::mem::size_of::<i32>();
    let contact_sz = core::mem::size_of::<mujoco_types::MjContact>();

    let mut narena = if nstack == -1 {
        let ndense = njmax + m.neq as usize + m.nv as usize;
        let nlinear = (m.nq
            + m.nv
            + m.nu
            + m.na
            + m.nbody
            + m.njnt
            + m.ngeom
            + m.nsite
            + m.neq
            + m.ntendon
            + m.nwrap) as usize;
        real_sz * (5 * ndense * ndense + 20 * nlinear).max(1000)
    } else {
        real_sz * (nstack.max(0) as usize)
    };
    let arena_bytes = nconmax * contact_sz
        + njmax * (8 * i32_sz + 14 * real_sz)
        + (m.nv as usize) * (3 * i32_sz)
        + njmax * (m.nv as usize) * (2 * i32_sz + 2 * real_sz)
        + njmax * njmax * (i32_sz + real_sz);
    narena += arena_bytes;
    let mb = 1_usize << 20;
    let rounded = narena.div_ceil(mb) * mb;
    rounded as MjSize
}

fn build_csr_sparsity(m: &mut MjModel) -> Result<(), SpecError> {
    let nv = m.nv as usize;
    let nbody = m.nbody as usize;
    let n_c = m.nC as usize;
    let n_d = m.nD as usize;
    let n_m = m.nM as usize;
    let n_b = m.nB as usize;

    let mut scratch = vec![0_i32; nv];
    let mut count = vec![0_i32; nbody];
    let mut m_idx = vec![0_i32; n_m];

    make_dof_dof_sparse(
        nv,
        n_c,
        n_d,
        n_m,
        &m.dof_parentid,
        &m.dof_simplenum,
        &mut m.D_rownnz,
        &mut m.D_rowadr,
        Some(&mut m.D_diag),
        &mut m.D_colind,
        false,
        true,
        &mut scratch,
    )
    .map_err(|e| SpecError::new(format!("D sparsity error: {e:?}")))?;

    make_b_sparse(
        nv,
        nbody,
        n_b,
        &m.body_dofnum,
        &m.body_parentid,
        &m.body_dofadr,
        &mut m.B_rownnz,
        &mut m.B_rowadr,
        &mut m.B_colind,
        &mut count,
    )
    .map_err(|e| SpecError::new(format!("B sparsity error: {e:?}")))?;

    make_dof_dof_sparse(
        nv,
        n_c,
        n_d,
        n_m,
        &m.dof_parentid,
        &m.dof_simplenum,
        &mut m.M_rownnz,
        &mut m.M_rowadr,
        None,
        &mut m.M_colind,
        true,
        false,
        &mut scratch,
    )
    .map_err(|e| SpecError::new(format!("M sparsity error: {e:?}")))?;

    make_dof_dof_maps(
        nv,
        n_m,
        n_c,
        &m.dof_Madr,
        &m.dof_simplenum,
        &m.dof_parentid,
        &m.D_rownnz,
        &m.D_rowadr,
        &m.D_colind,
        &m.M_rownnz,
        &m.M_rowadr,
        &m.M_colind,
        &mut m.mapM2D,
        &mut m.mapD2M,
        &mut m.mapM2M,
        &mut m_idx,
        &mut scratch,
    )
    .map_err(|e| SpecError::new(format!("M/D map error: {e:?}")))?;

    Ok(())
}

fn auto_spring_damper(m: &mut MjModel, tree: &CompiledTree) {
    for (n, j) in tree.joints.iter().enumerate() {
        let tc = f64_to_real(j.springdamper[0]);
        let dr = f64_to_real(j.springdamper[1]);
        if tc <= (0.0 as Real) || dr <= (0.0 as Real) {
            continue;
        }
        let adr = m.jnt_dofadr[n] as usize;
        let ndim = j.kind.nv();
        let mut invw = 0.0 as Real;
        for i in 0..ndim {
            invw += m.dof_invweight0[adr + i];
        }
        let inertia = (ndim as Real) / invw.max(MJ_MINVAL);
        let stiff = inertia / (tc * tc * dr * dr).max(MJ_MINVAL);
        let damp = (2.0 as Real) * inertia / tc.max(MJ_MINVAL);
        m.jnt_stiffness[n] = stiff;
        for i in 0..ndim {
            m.dof_damping[adr + i] = damp;
        }
    }
}

fn compute_length_ranges(
    m: &mut MjModel,
    data: &mut mujoco_types::MjData,
    lr_opt: &mujoco_types::MjLROpt,
) -> Result<(), SpecError> {
    if lr_opt.mode == (LrMode::None as i32) || m.nactuator == 0 {
        return Ok(());
    }
    let save_opt = m.opt;
    m.opt.disableflags = (DisableFlags::FRICTIONLOSS
        | DisableFlags::CONTACT
        | DisableFlags::SPRING
        | DisableFlags::DAMPER
        | DisableFlags::GRAVITY
        | DisableFlags::ACTUATION)
        .bits() as i32;
    if lr_opt.timestep > (0.0 as Real) {
        m.opt.timestep = lr_opt.timestep;
    }

    let nact = m.nactuator as usize;
    for i in 0..nact {
        let ismuscle = m.actuator_gaintype[i] == (GainType::Muscle as i32)
            || m.actuator_biastype[i] == (mujoco_types::BiasType::Muscle as i32);
        let isuser = m.actuator_gaintype[i] == (GainType::User as i32)
            || m.actuator_biastype[i] == (mujoco_types::BiasType::User as i32);
        if (lr_opt.mode == (LrMode::Muscle as i32) && !ismuscle)
            || (lr_opt.mode == (LrMode::MuscleUser as i32) && !ismuscle && !isuser)
        {
            continue;
        }
        let out = m.actuator_outadr[i] as usize;
        if lr_opt.useexisting != 0
            && m.actuator_lengthrange[2 * out] < m.actuator_lengthrange[2 * out + 1]
        {
            continue;
        }
        set_length_range(m, data, i, lr_opt)
            .map_err(|e| SpecError::new(format!("lengthrange failed on actuator {i}: {e}")))?;
    }

    m.opt = save_opt;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use crate::defaults::{ReplicateOptions, attach_spec, replicate_into_body};
    use crate::spec::{
        ActuatorSpec, BodySpec, EqualitySpec, GeomSpec, JointSpec, KeySpec, SensorSpec, SiteSpec,
        TendonSpec,
    };
    use mujoco_types::{EqualityType, GeomType, JointType, ObjType, SensorType, TrnType};

    #[test]
    fn compile_pendulum_with_tendon_actuator_sensor_and_keyframe() {
        let mut spec = MjSpec::new("pendulum");
        spec.option.timestep = 0.002 as Real;

        // Add a custom default class inheriting from main.
        spec.defaults
            .add_default("arm_class", None)
            .expect("add default")
            .geom
            .rgba = [0.2, 0.7, 0.3, 1.0];

        let mut floor = GeomSpec::default();
        floor.name = "floor".to_owned();
        floor.kind = GeomType::Plane;
        floor.size = [5.0, 5.0, 0.1];
        spec.world.add_geom(floor);

        let mut arm = BodySpec::new("arm");
        arm.pos = [0.0, 0.0, 1.0];
        let mut j = JointSpec::default();
        j.name = "hinge0".to_owned();
        j.kind = JointType::Hinge;
        j.axis = [0.0, 1.0, 0.0];
        j.range = [-90.0, 90.0];
        j.damping[0] = 0.1;
        arm.add_joint(j);

        let mut cap = spec.default_geom("arm_class");
        cap.name = "link0".to_owned();
        cap.kind = GeomType::Capsule;
        cap.fromto = [0.0, 0.0, 0.0, 0.0, 0.0, -0.5];
        cap.size[0] = 0.05;
        arm.add_geom(cap);

        let mut tip = SiteSpec::default();
        tip.name = "tip".to_owned();
        tip.pos = [0.0, 0.0, -0.5];
        arm.add_site(tip);

        spec.world.add_body(arm);

        let mut ten = TendonSpec::default();
        ten.name = "ten0".to_owned();
        ten.wrap_joint("hinge0", 1.0);
        spec.tendons.push(ten);

        let mut act = ActuatorSpec::default();
        act.name = "pos0".to_owned();
        act.trntype = TrnType::Joint;
        act.target = "hinge0".to_owned();
        act.set_to_position(50.0, Some(2.0), None, None, 1.0)
            .expect("position servo");
        spec.actuators.push(act);

        let mut sens = SensorSpec::default();
        sens.name = "tip_pos".to_owned();
        sens.kind = SensorType::FramePos;
        sens.objtype = ObjType::Site;
        sens.objname = "tip".to_owned();
        spec.sensors.push(sens);

        let mut key = KeySpec::default();
        key.name = "home".to_owned();
        key.qpos = vec![0.3];
        spec.keys.push(key);

        let model = compile_spec(&spec, None).expect("compile pendulum");
        assert_eq!(model.nbody, 2);
        assert_eq!(model.njnt, 1);
        assert_eq!(model.nq, 1);
        assert_eq!(model.nv, 1);
        assert_eq!(model.ntendon, 1);
        assert_eq!(model.nactuator, 1);
        assert_eq!(model.nsensor, 1);
        assert_eq!(model.nkey, 1);
        assert_eq!(model.name2id(ObjType::Body, "arm"), Some(1));
        assert_eq!(model.name2id(ObjType::Joint, "hinge0"), Some(0));
        assert_eq!(model.name2id(ObjType::Site, "tip"), Some(0));
        assert_eq!(model.name2id(ObjType::Actuator, "pos0"), Some(0));
        assert!(model.body_mass[1] > (0.0 as Real));
        assert!(model.jnt_limited[0]);
        assert!(model.actuator_ctrllimited[0]);
    }

    #[test]
    fn replicate_attach_fusestatic_discardvisual_and_safety_guards_work() {
        // 1. Replicate + attach.
        let mut parent = MjSpec::new("parent");
        let mut tmpl = BodySpec::new("tmpl");
        let mut b = BodySpec::new("box");
        let mut g = GeomSpec::default();
        g.name = "g".to_owned();
        g.kind = GeomType::Box;
        g.size = [0.1, 0.1, 0.1];
        b.add_geom(g);
        tmpl.add_body(b);

        replicate_into_body(
            &mut parent.world,
            None,
            &tmpl,
            true,
            *b"xyz",
            ReplicateOptions {
                count: 3,
                offset: [0.5, 0.0, 0.0],
                euler: [0.0, 0.0, 0.0],
                separator: "_",
            },
        )
        .expect("replicate");
        let model = compile_spec(&parent, None).expect("compile replicated");
        assert_eq!(model.nbody, 4);
        assert_eq!(model.name2id(ObjType::Body, "box_0"), Some(1));
        assert_eq!(model.name2id(ObjType::Body, "box_2"), Some(3));

        // 2. Attach child spec.
        let mut child = MjSpec::new("child");
        let mut cb = BodySpec::new("ball");
        cb.pos = [0.0, 0.0, 2.0];
        let mut cg = GeomSpec::default();
        cg.name = "s".to_owned();
        cg.kind = GeomType::Sphere;
        cg.size[0] = 0.2;
        cb.add_geom(cg);
        child.world.add_body(cb);
        let mut eq = EqualitySpec::default();
        eq.kind = EqualityType::Connect;
        eq.objtype = ObjType::Body;
        eq.name1 = "ball".to_owned();
        child.equalities.push(eq);

        attach_spec(&mut parent, "world", None, &child, "c_", "").expect("attach");
        let m2 = compile_spec(&parent, None).expect("compile attached");
        assert_eq!(m2.nbody, 5);
        assert_eq!(m2.neq, 1);
        assert_eq!(m2.name2id(ObjType::Body, "c_ball"), Some(4));

        // 3. FuseStatic fuses unreferenced static bodies into parent.
        let mut fuse_spec = MjSpec::new("fuse");
        let mut base = BodySpec::new("base");
        let mut j = JointSpec::default();
        j.kind = JointType::Hinge;
        base.add_joint(j);
        let mut g1 = GeomSpec::default();
        g1.kind = GeomType::Box;
        g1.size = [0.1, 0.1, 0.1];
        base.add_geom(g1);
        let mut child_static = BodySpec::new("static_child");
        child_static.pos = [0.2, 0.0, 0.0];
        let mut g2 = GeomSpec::default();
        g2.kind = GeomType::Sphere;
        g2.size[0] = 0.05;
        child_static.add_geom(g2);
        base.add_body(child_static);
        fuse_spec.world.add_body(base);

        let m_unfused = compile_spec(&fuse_spec, None).expect("unfused");
        fuse_spec.compiler.fusestatic = true;
        let m_fused = compile_spec(&fuse_spec, None).expect("fused");
        assert_eq!(m_unfused.nbody, 3);
        assert_eq!(m_fused.nbody, 2);
        assert_eq!(m_fused.ngeom, 2);
        assert!(
            (real_to_f64(m_fused.body_mass[1])
                - real_to_f64(m_unfused.body_mass[1] + m_unfused.body_mass[2]))
            .abs()
                < 1e-12
        );

        // 4. DiscardVisual preserves inferred inertia while removing visual geoms.
        let mut dv_spec = MjSpec::new("dv");
        let mut bdv = BodySpec::new("b");
        let mut jdv = JointSpec::default();
        jdv.kind = JointType::Hinge;
        bdv.add_joint(jdv);
        let mut vis = GeomSpec::default();
        vis.kind = GeomType::Box;
        vis.size = [0.2, 0.2, 0.2];
        vis.contype = 0;
        vis.conaffinity = 0;
        bdv.add_geom(vis);
        dv_spec.world.add_body(bdv);
        let m_before = compile_spec(&dv_spec, None).expect("before discard");
        dv_spec.compiler.discardvisual = true;
        let m_after = compile_spec(&dv_spec, None).expect("after discard");
        assert_eq!(m_before.ngeom, 1);
        assert_eq!(m_after.ngeom, 0);
        assert!(
            (real_to_f64(m_after.body_mass[1]) - real_to_f64(m_before.body_mass[1])).abs() < 1e-12
        );

        // 5. D-CODE-BUILT (`nuser_* < -1`), D-TREE-DEPTH, D-HISTORY-SIZE.
        let mut bad_nuser = MjSpec::new("bad_nuser");
        bad_nuser.nuser_body = -5;
        assert!(compile_spec(&bad_nuser, None).is_err());

        let mut deep = MjSpec::new("deep");
        let mut leaf = BodySpec::new("leaf");
        for i in 0..1026 {
            let mut next = BodySpec::new(format!("b{i}"));
            next.add_body(leaf);
            leaf = next;
        }
        deep.world.add_body(leaf);
        assert!(compile_spec(&deep, None).is_err());

        assert!(history_buffer_size(1 << 24, 200).unwrap() > MjSize::from(i32::MAX));
    }
}
