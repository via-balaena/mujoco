// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Kinematic tree and asset compilation passes (`mjCBody`, `mjCFrame`, `mjCJoint`, `mjCGeom`,
//! `mjCSite`, `mjCCamera`, `mjCLight`, `mjCBoundingVolumeHierarchy`, plus mesh/hfield/texture/skin
//! asset indexing).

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

use std::collections::{HashMap, HashSet};
use std::path::Path;

use mujoco_types::{
    CamLightMode, ColorSpace, GeomType, JointType, LightType, MJ_MAXTREEDEPTH, MJ_MAXVAL,
    MJ_NDISTCOEF, MJ_NFLUID, MJ_NGEOMTYPES, MJ_NIMP, MJ_NPOLY, MJ_NREF, MJ_NTEXROLE,
    ProjectionType, Real, SleepPolicy, TextureType, f64_to_real, real_to_f64,
};

use crate::asset::{
    CompiledHField, CompiledSkin, CompiledTexture, HFieldCompileInput, TextureCompileInput,
    compile_hfield, compile_texture, decode_and_normalize_skn, normalize_skin,
};
use crate::defaults::{SpecError, check_tree_depth};
use crate::mesh::{
    CompiledMesh, MeshCompileInput, MeshInertia, RawMeshData, compile_mesh, decode_msh, decode_obj,
    decode_stl, eig3, make_builtin_mesh,
};
use crate::spec::{
    AlignFree, BodySpec, Embed, FrameSpec, GeomInertia, GeomSpec, InertiaFromGeom, Limited, MjSpec,
    OrientationType, USER_EPS, cross3, frame_accum, frame_invert, global_inertia, is_defined,
    mul_quat, norm_vec, offcenter_inertia, passthrough, quat2mat, resolve_orientation,
    rot_vec_quat, z2quat,
};
use crate::vfs::{FilePath, MjVfs};

/// Number of required positive size parameters per [`GeomType`] (`mjGEOMINFO`).
const GEOM_INFO_SIZE_COUNT: [usize; MJ_NGEOMTYPES] = [3, 0, 1, 2, 3, 2, 3, 0, 0];

/// Resolved body inertial snapshot used by `DiscardVisual` and `FuseStatic`.
#[derive(Clone, Debug)]
pub struct ResolvedBodyInertial {
    /// Compiled body position in parent coordinates.
    pub pos: [f64; 3],
    /// Compiled body quaternion in parent coordinates.
    pub quat: [f64; 4],
    /// Compiled mass.
    pub mass: f64,
    /// Compiled inertial frame position.
    pub ipos: [f64; 3],
    /// Compiled inertial frame quaternion.
    pub iquat: [f64; 4],
    /// Compiled principal diagonal inertia.
    pub inertia: [f64; 3],
    /// Whether `boundmass` / `boundinertia` / `balanceinertia` adjusted inertia.
    pub inertia_adjusted: bool,
}

/// Snapshot returned by [`resolve_tree_inertials`].
#[derive(Clone, Debug)]
pub struct ResolvedTreeInertials {
    /// One entry per body in pre-order (world at index 0).
    pub bodies: Vec<ResolvedBodyInertial>,
    /// Per-body inferred geom masses aligned with `BodySpec::geoms`.
    pub body_geom_masses: Vec<Vec<f64>>,
}

/// Compiled body-level geom BVH (`mjCBoundingVolumeHierarchy`).
#[derive(Clone, Debug, Default)]
pub struct BodyBvh {
    /// Number of BVH nodes (`0` if body has no colliding geoms).
    pub nbvh: usize,
    /// Node AABBs (`6 * nbvh`, `[cx, cy, cz, hx, hy, hz]`).
    pub aabb: Vec<Real>,
    /// Child indices (`2 * nbvh`, `-1` for leaves).
    pub child: Vec<i32>,
    /// Leaf geom ids (`nbvh`, `-1` for internal nodes).
    pub nodeid: Vec<i32>,
    /// Node depths (`nbvh`).
    pub depth: Vec<i32>,
}

/// Compiled body record.
#[derive(Clone, Debug)]
pub struct CompiledBody {
    pub id: usize,
    pub name: String,
    pub parentid: usize,
    pub weldid: usize,
    pub mocap: bool,
    pub mocapid: i32,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub ipos: [f64; 3],
    pub iquat: [f64; 4],
    pub mass: f64,
    pub inertia: [f64; 3],
    pub gravcomp: f64,
    pub sleep: SleepPolicy,
    pub simple: u8,
    pub userdata: Vec<f64>,
    pub xpos0: [f64; 3],
    pub xquat0: [f64; 4],
    pub joint_ids: Vec<usize>,
    pub geom_ids: Vec<usize>,
    pub site_ids: Vec<usize>,
    pub cam_ids: Vec<usize>,
    pub light_ids: Vec<usize>,
    pub child_body_ids: Vec<usize>,
    pub dofnum: usize,
    pub subtreedofs: usize,
    pub bvh: BodyBvh,
    pub inertia_adjusted: bool,
    pub pending_mpos: Vec<(String, [f64; 3])>,
    pub pending_mquat: Vec<(String, [f64; 4])>,
}

/// Compiled joint record.
#[derive(Clone, Debug)]
pub struct CompiledJoint {
    pub id: usize,
    pub name: String,
    pub bodyid: usize,
    pub kind: JointType,
    pub pos: [f64; 3],
    pub axis: [f64; 3],
    pub ref_val: f64,
    pub springref: f64,
    pub stiffness: [f64; MJ_NPOLY + 1],
    pub springyield: f64,
    pub springdamper: [f64; 2],
    pub limited: bool,
    pub range: [f64; 2],
    pub margin: f64,
    pub solref_limit: [Real; MJ_NREF],
    pub solimp_limit: [Real; MJ_NIMP],
    pub actfrclimited: bool,
    pub actfrcrange: [f64; 2],
    pub armature: f64,
    pub damping: [f64; MJ_NPOLY + 1],
    pub frictionloss: f64,
    pub solref_friction: [Real; MJ_NREF],
    pub solimp_friction: [Real; MJ_NIMP],
    pub group: i32,
    pub actgravcomp: bool,
    pub userdata: Vec<f64>,
    pub qposadr: usize,
    pub dofadr: usize,
    pub pending_qpos: Vec<(String, Vec<f64>)>,
    pub pending_qvel: Vec<(String, Vec<f64>)>,
}

/// Compiled geom record.
#[derive(Clone, Debug)]
pub struct CompiledGeom {
    pub name: String,
    pub bodyid: usize,
    pub kind: GeomType,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub size: [f64; 3],
    pub aabb: [f64; 6],
    pub rbound: f64,
    pub contype: i32,
    pub conaffinity: i32,
    pub condim: i32,
    pub priority: i32,
    pub friction: [f64; 3],
    pub solref: [Real; MJ_NREF],
    pub solimp: [Real; MJ_NIMP],
    pub margin: f64,
    pub gap: f64,
    pub surfacevel: [f64; 6],
    pub adhesion: f64,
    pub fluid: [Real; MJ_NFLUID],
    pub matid: i32,
    pub dataid: i32,
    pub group: i32,
    pub castshadow: bool,
    pub rgba: [f32; 4],
    pub userdata: Vec<f64>,
    pub mass: f64,
    pub inertia: [f64; 3],
}

/// Compiled site record.
#[derive(Clone, Debug)]
pub struct CompiledSite {
    pub name: String,
    pub bodyid: usize,
    pub kind: GeomType,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub size: [f64; 3],
    pub matid: i32,
    pub dataid: i32,
    pub group: i32,
    pub rgba: [f32; 4],
    pub userdata: Vec<f64>,
}

/// Compiled camera record.
#[derive(Clone, Debug)]
pub struct CompiledCamera {
    pub name: String,
    pub bodyid: usize,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub mode: CamLightMode,
    pub targetbodyid: i32,
    pub proj: ProjectionType,
    pub resolution: [i32; 2],
    pub output: i32,
    pub fovy: f64,
    pub ipd: f64,
    pub sensor_size: [f32; 2],
    pub intrinsic: [f32; 4],
    pub distortion: [f32; MJ_NDISTCOEF],
    pub userdata: Vec<f64>,
}

/// Compiled light record.
#[derive(Clone, Debug)]
pub struct CompiledLight {
    pub name: String,
    pub bodyid: usize,
    pub pos: [f64; 3],
    pub dir: [f64; 3],
    pub mode: CamLightMode,
    pub targetbodyid: i32,
    pub active: bool,
    pub kind: LightType,
    pub texid: i32,
    pub castshadow: bool,
    pub bulbradius: f32,
    pub intensity: f32,
    pub range: f32,
    pub attenuation: [f32; 3],
    pub cutoff: f32,
    pub softness: f32,
    pub exponent: f32,
    pub ambient: [f32; 3],
    pub diffuse: [f32; 3],
    pub specular: [f32; 3],
}

/// Compiled material record.
#[derive(Clone, Debug)]
pub struct CompiledMaterial {
    pub name: String,
    pub texid: [i32; MJ_NTEXROLE],
    pub texuniform: bool,
    pub texrepeat: [f32; 2],
    pub emission: f32,
    pub specular: f32,
    pub shininess: f32,
    pub reflectance: f32,
    pub metallic: f32,
    pub roughness: f32,
    pub rgba: [f32; 4],
}

/// Compiled asset table produced before/during tree compilation.
#[derive(Clone, Debug, Default)]
pub struct CompiledAssets {
    pub meshes: Vec<CompiledMesh>,
    pub mesh_names: Vec<String>,
    pub mesh_paths: Vec<String>,
    pub mesh_materials: Vec<String>,
    pub mesh_map: HashMap<String, usize>,

    pub hfields: Vec<CompiledHField>,
    pub hfield_names: Vec<String>,
    pub hfield_paths: Vec<String>,
    pub hfield_size: Vec<[f64; 4]>,
    pub hfield_map: HashMap<String, usize>,

    pub textures: Vec<CompiledTexture>,
    pub texture_names: Vec<String>,
    pub texture_paths: Vec<String>,
    pub texture_types: Vec<TextureType>,
    pub texture_colorspaces: Vec<ColorSpace>,
    pub texture_embedded: Vec<bool>,
    pub texture_map: HashMap<String, usize>,

    pub materials: Vec<CompiledMaterial>,
    pub material_map: HashMap<String, usize>,

    pub skins: Vec<CompiledSkin>,
    pub skin_names: Vec<String>,
    pub skin_paths: Vec<String>,
    pub skin_matids: Vec<i32>,
    pub skin_rgba: Vec<[f32; 4]>,
    pub skin_inflate: Vec<f32>,
    pub skin_group: Vec<i32>,
    pub skin_bodyids: Vec<Vec<i32>>,
    pub skin_map: HashMap<String, usize>,
}

/// Resolved `nuser_*` dimensions (`SetNuser`).
#[derive(Clone, Copy, Debug, Default)]
pub struct NuserSizes {
    pub body: usize,
    pub jnt: usize,
    pub geom: usize,
    pub site: usize,
    pub cam: usize,
    pub tendon: usize,
    pub actuator: usize,
    pub sensor: usize,
}

/// Complete compiled kinematic tree + assets + lookup maps.
#[derive(Clone, Debug)]
pub struct CompiledTree {
    pub assets: CompiledAssets,
    pub nuser: NuserSizes,
    pub bodies: Vec<CompiledBody>,
    pub joints: Vec<CompiledJoint>,
    pub geoms: Vec<CompiledGeom>,
    pub sites: Vec<CompiledSite>,
    pub cameras: Vec<CompiledCamera>,
    pub lights: Vec<CompiledLight>,
    pub body_map: HashMap<String, usize>,
    pub joint_map: HashMap<String, usize>,
    pub geom_map: HashMap<String, usize>,
    pub site_map: HashMap<String, usize>,
    pub cam_map: HashMap<String, usize>,
    pub light_map: HashMap<String, usize>,
    pub warnings: Vec<String>,
}

/// Check `nuser_*` bounds (`D-CODE-BUILT`: reject `< -1` cleanly instead of `std::length_error`)
/// and resolve `-1` to the maximum authored userdata length across elements of that type.
pub(crate) fn compute_nuser(
    spec: &MjSpec,
    flat_bodies: &[&BodySpec],
) -> Result<NuserSizes, SpecError> {
    let resolve = |configured: i32, field: &str, max_len: usize| -> Result<usize, SpecError> {
        if configured < -1 {
            return Err(SpecError::new(format!(
                "{field} must be >= -1, got {configured}"
            )));
        }
        if configured == -1 {
            Ok(max_len)
        } else {
            Ok(configured as usize)
        }
    };

    let max_body = flat_bodies
        .iter()
        .map(|b| b.userdata.len())
        .max()
        .unwrap_or(0);
    let max_jnt = flat_bodies
        .iter()
        .flat_map(|b| b.joints.iter())
        .map(|j| j.userdata.len())
        .max()
        .unwrap_or(0);
    let max_geom = flat_bodies
        .iter()
        .flat_map(|b| b.geoms.iter())
        .map(|g| g.userdata.len())
        .max()
        .unwrap_or(0);
    let max_site = flat_bodies
        .iter()
        .flat_map(|b| b.sites.iter())
        .map(|s| s.userdata.len())
        .max()
        .unwrap_or(0);
    let max_cam = flat_bodies
        .iter()
        .flat_map(|b| b.cameras.iter())
        .map(|c| c.userdata.len())
        .max()
        .unwrap_or(0);
    let max_ten = spec
        .tendons
        .iter()
        .map(|t| t.userdata.len())
        .max()
        .unwrap_or(0);
    let max_act = spec
        .actuators
        .iter()
        .map(|a| a.userdata.len())
        .max()
        .unwrap_or(0);
    let max_sens = spec
        .sensors
        .iter()
        .map(|s| s.userdata.len())
        .max()
        .unwrap_or(0);

    Ok(NuserSizes {
        body: resolve(spec.nuser_body, "nuser_body", max_body)?,
        jnt: resolve(spec.nuser_jnt, "nuser_jnt", max_jnt)?,
        geom: resolve(spec.nuser_geom, "nuser_geom", max_geom)?,
        site: resolve(spec.nuser_site, "nuser_site", max_site)?,
        cam: resolve(spec.nuser_cam, "nuser_cam", max_cam)?,
        tendon: resolve(spec.nuser_tendon, "nuser_tendon", max_ten)?,
        actuator: resolve(spec.nuser_actuator, "nuser_actuator", max_act)?,
        sensor: resolve(spec.nuser_sensor, "nuser_sensor", max_sens)?,
    })
}

/// Iteratively flatten `world` in exact pre-order (`(body_ref, parent_id)`).
pub(crate) fn flatten_bodies_preorder(world: &BodySpec) -> Vec<(&BodySpec, usize)> {
    let mut out: Vec<(&BodySpec, usize)> = Vec::new();
    let mut stack: Vec<(&BodySpec, usize)> = vec![(world, 0)];
    while let Some((body, parent_id)) = stack.pop() {
        let my_id = out.len();
        out.push((body, parent_id));
        for child in body.bodies.iter().rev() {
            stack.push((child, my_id));
        }
    }
    out
}

/// Resolve an asset file path against `modelfiledir` + `assetdir` and read bytes from VFS or disk.
pub(crate) fn load_asset_bytes(
    filename: &str,
    modelfiledir: &str,
    assetdir: &str,
    strippath: bool,
    vfs: Option<&MjVfs>,
) -> Result<(Vec<u8>, String), SpecError> {
    let raw = if strippath {
        FilePath::new(filename).strip_path().to_owned()
    } else {
        filename.to_owned()
    };
    let mut full = FilePath::new(modelfiledir);
    if !assetdir.is_empty() {
        full = FilePath::combine(full.as_str(), assetdir);
    }
    let resolved = FilePath::combine(full.as_str(), &raw);
    let resolved_str = resolved.as_str().to_owned();

    if let Some(v) = vfs {
        if let Some(bytes) = v.get(&resolved_str) {
            return Ok((bytes.to_vec(), resolved_str));
        }
        if let Some(bytes) = v.get(&raw) {
            return Ok((bytes.to_vec(), raw));
        }
    }
    let path = Path::new(&resolved_str);
    if path.exists() {
        let bytes = std::fs::read(path)
            .map_err(|e| SpecError::new(format!("cannot read asset '{resolved_str}': {e}")))?;
        return Ok((bytes, resolved_str));
    }
    let fallback = Path::new(&raw);
    if fallback.exists() {
        let bytes = std::fs::read(fallback)
            .map_err(|e| SpecError::new(format!("cannot read asset '{raw}': {e}")))?;
        return Ok((bytes, raw));
    }
    Err(SpecError::new(format!(
        "asset file '{resolved_str}' not found"
    )))
}

fn build_unique_name_map<'a, I>(kind: &str, names: I) -> Result<HashMap<String, usize>, SpecError>
where
    I: IntoIterator<Item = (usize, &'a str)>,
{
    let mut map = HashMap::new();
    for (id, name) in names {
        if name.is_empty() {
            // Match upstream `mjCModel::ProcessLists` (`ids[type][list[i]->name] = i`):
            // empty-string lookups resolve to the last unnamed element of the category.
            map.insert(String::new(), id);
        } else if map.insert(name.to_owned(), id).is_some() {
            return Err(SpecError::new(format!("repeated name '{name}' in {kind}")));
        }
    }
    Ok(map)
}

/// Compile kinematic tree and assets; when `compile_textures` is `false` (used by `DiscardVisual`),
/// textures are skipped for speed.
///
/// # Errors
/// Returns [`SpecError`] on any invalid tree structure, missing reference, or asset failure.
pub fn compile_tree(
    spec: &MjSpec,
    vfs: Option<&MjVfs>,
    compile_textures: bool,
) -> Result<CompiledTree, SpecError> {
    compile_tree_inner(spec, vfs, compile_textures, true)
}

fn compile_tree_inner(
    spec: &MjSpec,
    vfs: Option<&MjVfs>,
    compile_textures: bool,
    validate_topology: bool,
) -> Result<CompiledTree, SpecError> {
    check_tree_depth(&spec.world)?;

    if !spec.world.joints.is_empty() {
        return Err(SpecError::new("joint found in world body"));
    }

    let flat_pairs = flatten_bodies_preorder(&spec.world);
    let flat_bodies: Vec<&BodySpec> = flat_pairs.iter().map(|&(b, _)| b).collect();
    if flat_bodies.len() + spec.flexes.len() >= 65534 {
        return Err(SpecError::new(
            "number of bodies plus flexes must be less than 65534",
        ));
    }

    let nuser = compute_nuser(spec, &flat_bodies)?;

    // Build pre-order name maps for tree elements so references resolve cleanly.
    let body_map = build_unique_name_map(
        "body",
        flat_bodies
            .iter()
            .enumerate()
            .map(|(i, b)| (i, b.name.as_str())),
    )?;

    let mut geom_names_all: Vec<(usize, &str)> = Vec::new();
    let mut joint_names_all: Vec<(usize, &str)> = Vec::new();
    let mut site_names_all: Vec<(usize, &str)> = Vec::new();
    let mut cam_names_all: Vec<(usize, &str)> = Vec::new();
    let mut light_names_all: Vec<(usize, &str)> = Vec::new();
    for b in &flat_bodies {
        for j in &b.joints {
            joint_names_all.push((joint_names_all.len(), j.name.as_str()));
        }
        for g in &b.geoms {
            geom_names_all.push((geom_names_all.len(), g.name.as_str()));
        }
        for s in &b.sites {
            site_names_all.push((site_names_all.len(), s.name.as_str()));
        }
        for c in &b.cameras {
            cam_names_all.push((cam_names_all.len(), c.name.as_str()));
        }
        for l in &b.lights {
            light_names_all.push((light_names_all.len(), l.name.as_str()));
        }
    }
    let joint_map = build_unique_name_map("joint", joint_names_all)?;
    let geom_map = build_unique_name_map("geom", geom_names_all)?;
    let site_map = build_unique_name_map("site", site_names_all)?;
    let cam_map = build_unique_name_map("camera", cam_names_all)?;
    let light_map = build_unique_name_map("light", light_names_all)?;

    // Determine effective asset names (fallback to stripped file stem like MuJoCo `CheckEmptyNames`).
    let mut mesh_names: Vec<String> = Vec::with_capacity(spec.meshes.len());
    for m in &spec.meshes {
        let name = if !m.name.is_empty() {
            m.name.clone()
        } else if !m.file.is_empty() {
            FilePath::new(&FilePath::new(&m.file).strip_ext())
                .strip_path()
                .to_owned()
        } else {
            return Err(SpecError::new("mesh must have a name or file"));
        };
        mesh_names.push(name);
    }
    let mesh_map = build_unique_name_map(
        "mesh",
        mesh_names.iter().enumerate().map(|(i, s)| (i, s.as_str())),
    )?;

    let mut hfield_names: Vec<String> = Vec::with_capacity(spec.hfields.len());
    for h in &spec.hfields {
        let name = if !h.name.is_empty() {
            h.name.clone()
        } else if !h.file.is_empty() {
            FilePath::new(&FilePath::new(&h.file).strip_ext())
                .strip_path()
                .to_owned()
        } else {
            return Err(SpecError::new("hfield must have a name or file"));
        };
        hfield_names.push(name);
    }
    let hfield_map = build_unique_name_map(
        "hfield",
        hfield_names
            .iter()
            .enumerate()
            .map(|(i, s)| (i, s.as_str())),
    )?;

    let mut texture_names: Vec<String> = Vec::with_capacity(spec.textures.len());
    for t in &spec.textures {
        let name = if !t.name.is_empty() {
            t.name.clone()
        } else if !t.file.is_empty() {
            FilePath::new(&FilePath::new(&t.file).strip_ext())
                .strip_path()
                .to_owned()
        } else {
            String::new()
        };
        texture_names.push(name);
    }
    let texture_map = build_unique_name_map(
        "texture",
        texture_names
            .iter()
            .enumerate()
            .map(|(i, s)| (i, s.as_str())),
    )?;

    let mut material_map = HashMap::new();
    for (i, m) in spec.materials.iter().enumerate() {
        if m.name.is_empty() {
            return Err(SpecError::new("material must have a name"));
        }
        if material_map.insert(m.name.clone(), i).is_some() {
            return Err(SpecError::new(format!(
                "repeated name '{}' in material",
                m.name
            )));
        }
    }

    let mut skin_names: Vec<String> = Vec::with_capacity(spec.skins.len());
    for s in &spec.skins {
        let name = if !s.name.is_empty() {
            s.name.clone()
        } else if !s.file.is_empty() {
            FilePath::new(&FilePath::new(&s.file).strip_ext())
                .strip_path()
                .to_owned()
        } else {
            String::new()
        };
        skin_names.push(name);
    }
    let skin_map = build_unique_name_map(
        "skin",
        skin_names.iter().enumerate().map(|(i, s)| (i, s.as_str())),
    )?;

    // Determine which meshes need convex hull / SDF octree (matching `CompileTree`).
    let mut pair_geoms: HashSet<&str> = HashSet::new();
    for p in &spec.pairs {
        pair_geoms.insert(&p.geomname1);
        pair_geoms.insert(&p.geomname2);
    }
    let mut mesh_needhull = vec![false; spec.meshes.len()];
    let mut mesh_needsdf = vec![false; spec.meshes.len()];
    for (mi, m) in spec.meshes.iter().enumerate() {
        if m.needhull || m.inertia == MeshInertia::Convex {
            mesh_needhull[mi] = true;
        }
        if m.needsdf {
            mesh_needsdf[mi] = true;
        }
    }
    for b in &flat_bodies {
        for g in &b.geoms {
            if !g.meshname.is_empty() {
                let &mi = mesh_map.get(&g.meshname).ok_or_else(|| {
                    SpecError::new(format!(
                        "unknown mesh '{}' in geom '{}'",
                        g.meshname, g.name
                    ))
                })?;
                if matches!(g.kind, GeomType::Mesh | GeomType::Sdf)
                    && (g.contype != 0
                        || g.conaffinity != 0
                        || (!g.name.is_empty() && pair_geoms.contains(g.name.as_str())))
                {
                    mesh_needhull[mi] = true;
                }
                if g.kind == GeomType::Sdf {
                    mesh_needsdf[mi] = true;
                }
            }
        }
        for s in &b.sites {
            if !s.meshname.is_empty() {
                let &mi = mesh_map.get(&s.meshname).ok_or_else(|| {
                    SpecError::new(format!(
                        "unknown mesh '{}' in site '{}'",
                        s.meshname, s.name
                    ))
                })?;
                if s.kind == GeomType::Mesh {
                    mesh_needhull[mi] = true;
                }
            }
        }
    }

    // Compile meshes.
    let mut assets = CompiledAssets {
        mesh_names,
        mesh_map,
        hfield_names,
        hfield_map,
        texture_names,
        texture_map,
        material_map,
        skin_names,
        skin_map,
        ..CompiledAssets::default()
    };

    for (mi, m) in spec.meshes.iter().enumerate() {
        let (raw, path_str) = if let Some((bkind, ref params)) = m.builtin {
            let raw = make_builtin_mesh(bkind, params)
                .map_err(|e| SpecError::new(format!("mesh '{}': {e}", assets.mesh_names[mi])))?;
            (raw, String::new())
        } else if !m.file.is_empty() {
            let (bytes, rpath) = load_asset_bytes(
                &m.file,
                &spec.modelfiledir,
                &spec.compiler.meshdir,
                spec.strippath,
                vfs,
            )?;
            let ext = FilePath::new(&rpath).ext_lower();
            let raw = if m.content_type == "model/vnd.gmsh"
                || ext == ".gmsh"
                || (ext == ".msh" && crate::flex::is_gmsh_bytes(&bytes))
            {
                let g = crate::flex::decode_gmsh(&bytes)?;
                RawMeshData {
                    vert: g.surface_verts,
                    face: g.surface_faces,
                    ..RawMeshData::default()
                }
            } else {
                match ext.as_str() {
                    ".stl" => decode_stl(&bytes),
                    ".obj" => decode_obj(&bytes),
                    ".msh" => decode_msh(&bytes),
                    #[cfg(feature = "extensions")]
                    ".ply" => crate::mesh::decode_ply(&bytes),
                    _ => {
                        return Err(SpecError::new(format!(
                            "unsupported mesh extension '{ext}' for '{}'",
                            assets.mesh_names[mi]
                        )));
                    }
                }
                .map_err(|e| SpecError::new(format!("mesh '{}': {e}", assets.mesh_names[mi])))?
            };
            (raw, rpath)
        } else {
            (
                RawMeshData {
                    vert: m.uservert.clone(),
                    normal: m.usernormal.clone(),
                    texcoord: m.usertexcoord.clone(),
                    face: m.userface.clone(),
                    facenormal: m.userfacenormal.clone(),
                    facetexcoord: m.userfacetexcoord.clone(),
                    suggested_inertia: None,
                    is_obj: false,
                },
                String::new(),
            )
        };

        let inertia = raw.suggested_inertia.unwrap_or(m.inertia);
        let compiled = compile_mesh(&MeshCompileInput {
            name: assets.mesh_names[mi].clone(),
            raw,
            refpos: m.refpos,
            refquat: m.refquat,
            scale: m.scale,
            inertia,
            smoothnormal: m.smoothnormal,
            needhull: mesh_needhull[mi],
            needsdf: mesh_needsdf[mi],
            maxhullvert: if m.maxhullvert == -1 {
                None
            } else {
                Some(m.maxhullvert)
            },
            needreorient: true,
            octree_max_depth: m.octree_maxdepth,
            octree_smoothing: 0,
        })
        .map_err(|e| SpecError::new(format!("mesh '{}': {e}", assets.mesh_names[mi])))?;

        assets.meshes.push(compiled);
        assets.mesh_paths.push(path_str);
        assets.mesh_materials.push(m.material.clone());
    }

    // Compile hfields.
    for (hi, h) in spec.hfields.iter().enumerate() {
        let (file_bytes, path_str) = if h.file.is_empty() {
            (None, String::new())
        } else {
            let (b, p) = load_asset_bytes(
                &h.file,
                &spec.modelfiledir,
                &spec.compiler.meshdir,
                spec.strippath,
                vfs,
            )?;
            (Some(b), p)
        };
        let compiled = compile_hfield(&HFieldCompileInput {
            nrow: h.nrow,
            ncol: h.ncol,
            size: h.size,
            userdata: h.userdata.clone(),
            file_bytes,
            file_ext_lower: FilePath::new(&path_str).ext_lower(),
        })
        .map_err(|e| SpecError::new(format!("hfield '{}': {e}", assets.hfield_names[hi])))?;
        assets.hfields.push(compiled);
        assets.hfield_paths.push(path_str);
        assets.hfield_size.push(h.size);
    }

    // Compile textures.
    for (ti, t) in spec.textures.iter().enumerate() {
        let embed = match t.embed {
            Embed::True => true,
            Embed::False => false,
            Embed::Auto => (spec.compiler.passthrough & passthrough::TEXTURES) == 0,
        };
        let mut path_str = String::new();
        let mut file_bytes_buf: Option<Vec<u8>> = None;
        if !t.file.is_empty() && (compile_textures || !embed) {
            if compile_textures && embed {
                let (b, p) = load_asset_bytes(
                    &t.file,
                    &spec.modelfiledir,
                    &spec.compiler.texturedir,
                    spec.strippath,
                    vfs,
                )?;
                file_bytes_buf = Some(b);
                path_str = p;
            } else {
                path_str.clone_from(&t.file);
            }
        }
        let compiled = if compile_textures && (embed || t.file.is_empty()) {
            compile_texture(&TextureCompileInput {
                tex_type: t.kind,
                builtin: t.builtin,
                mark: t.mark,
                rgb1: t.rgb1,
                rgb2: t.rgb2,
                markrgb: t.markrgb,
                random: t.random,
                width: t.width,
                height: t.height,
                nchannel: t.nchannel,
                hflip: t.hflip,
                vflip: t.vflip,
                data: t.data.clone(),
                file_bytes: file_bytes_buf,
                file_ext_lower: FilePath::new(&path_str).ext_lower(),
            })
            .map_err(|e| SpecError::new(format!("texture '{}': {e}", assets.texture_names[ti])))?
        } else {
            CompiledTexture {
                width: t.width,
                height: t.height,
                nchannel: t.nchannel,
                data: Vec::new(),
            }
        };
        assets.textures.push(compiled);
        assets.texture_paths.push(path_str);
        assets.texture_types.push(t.kind);
        assets.texture_colorspaces.push(t.colorspace);
        assets
            .texture_embedded
            .push(embed || t.file.is_empty() || !t.data.is_empty());
    }

    // Compile materials.
    for m in &spec.materials {
        let mut texid = [-1_i32; MJ_NTEXROLE];
        for role in 0..MJ_NTEXROLE {
            let tname = &m.textures[role];
            if !tname.is_empty() {
                let &tid = assets.texture_map.get(tname).ok_or_else(|| {
                    SpecError::new(format!(
                        "unknown texture '{tname}' in material '{}'",
                        m.name
                    ))
                })?;
                texid[role] = tid as i32;
            }
        }
        assets.materials.push(CompiledMaterial {
            name: m.name.clone(),
            texid,
            texuniform: m.texuniform,
            texrepeat: m.texrepeat,
            emission: m.emission,
            specular: m.specular,
            shininess: m.shininess,
            reflectance: m.reflectance,
            metallic: m.metallic,
            roughness: m.roughness,
            rgba: m.rgba,
        });
    }

    // Compile skins.
    for (si, s) in spec.skins.iter().enumerate() {
        let (compiled_skin, path_str) = if s.file.is_empty() {
            let sk = normalize_skin(CompiledSkin {
                vert: s.vert.clone(),
                texcoord: s.texcoord.clone(),
                face: s.face.clone(),
                bodyname: s.bodyname.clone(),
                bindpos: s.bindpos.clone(),
                bindquat: s.bindquat.clone(),
                vertid: s.vertid.clone(),
                vertweight: s.vertweight.clone(),
            })
            .map_err(|e| SpecError::new(format!("skin '{}': {e}", assets.skin_names[si])))?;
            (sk, String::new())
        } else {
            let (bytes, rpath) = load_asset_bytes(
                &s.file,
                &spec.modelfiledir,
                &spec.compiler.meshdir,
                spec.strippath,
                vfs,
            )?;
            let sk = decode_and_normalize_skn(&bytes)
                .map_err(|e| SpecError::new(format!("skin '{}': {e}", assets.skin_names[si])))?;
            (sk, rpath)
        };
        let matid = if s.material.is_empty() {
            -1
        } else {
            *assets.material_map.get(&s.material).ok_or_else(|| {
                SpecError::new(format!(
                    "unknown material '{}' in skin '{}'",
                    s.material, assets.skin_names[si]
                ))
            })? as i32
        };
        let mut bone_bodyids = Vec::with_capacity(compiled_skin.bodyname.len());
        for bn in &compiled_skin.bodyname {
            let &bid = body_map.get(bn).ok_or_else(|| {
                SpecError::new(format!(
                    "unknown body '{bn}' in skin '{}'",
                    assets.skin_names[si]
                ))
            })?;
            bone_bodyids.push(bid as i32);
        }
        assets.skins.push(compiled_skin);
        assets.skin_paths.push(path_str);
        assets.skin_matids.push(matid);
        assets.skin_rgba.push(s.rgba);
        assets.skin_inflate.push(s.inflate);
        assets.skin_group.push(s.group);
        assets.skin_bodyids.push(bone_bodyids);
    }

    // Compile bodies in exact pre-order (world at index 0).
    let nbody = flat_bodies.len();
    let mut compiled_bodies: Vec<CompiledBody> = Vec::with_capacity(nbody);
    let mut compiled_joints: Vec<CompiledJoint> = Vec::new();
    let mut compiled_geoms: Vec<CompiledGeom> = Vec::new();
    let mut compiled_sites: Vec<CompiledSite> = Vec::new();
    let mut compiled_cameras: Vec<CompiledCamera> = Vec::new();
    let mut compiled_lights: Vec<CompiledLight> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    // Precompute compiled frames per body so child bodies can read their parent body's frames.
    let mut body_compiled_frames: Vec<Vec<([f64; 3], [f64; 4])>> = Vec::with_capacity(nbody);
    for b in &flat_bodies {
        body_compiled_frames.push(compile_frames(
            &b.frames,
            spec.compiler.degree,
            spec.compiler.eulerseq,
        )?);
    }

    // Precompute child body id lists for each body.
    let mut children_per_body: Vec<Vec<usize>> = vec![Vec::new(); nbody];
    for (id, &(_, par)) in flat_pairs.iter().enumerate().skip(1) {
        children_per_body[par].push(id);
    }

    for (id, &(bspec, parentid)) in flat_pairs.iter().enumerate() {
        let par_frames = &body_compiled_frames[parentid];
        let my_frames = &body_compiled_frames[id];

        // Determine weldid.
        let weldid = if id == 0 {
            0
        } else if !bspec.joints.is_empty() || bspec.mocap {
            id
        } else {
            compiled_bodies[parentid].weldid
        };

        if bspec.plugin.active
            && bspec.plugin.plugin_name.is_empty()
            && bspec.plugin.name.is_empty()
        {
            return Err(SpecError::new(format!(
                "blank plugin instance on body '{}'",
                bspec.name
            )));
        }

        // Resize userdata.
        if bspec.userdata.len() > nuser.body {
            return Err(SpecError::new(format!(
                "user has more values than nuser_body in body '{}'",
                bspec.name
            )));
        }
        let mut b_userdata = bspec.userdata.clone();
        b_userdata.resize(nuser.body, 0.0);

        let mut pos = bspec.pos;
        let mut quat = bspec.quat;
        let mut ipos = bspec.ipos;
        let mut iquat = bspec.iquat;
        let mut mass = bspec.mass;
        let mut inertia = bspec.inertia;
        norm_vec(&mut quat);
        norm_vec(&mut iquat);

        if bspec.alt.kind != OrientationType::Quat {
            resolve_orientation(
                &mut quat,
                spec.compiler.degree,
                spec.compiler.eulerseq,
                &bspec.alt,
            )
            .map_err(|e| SpecError::new(format!("error '{e}' in body '{}' frame", bspec.name)))?;
        }

        if is_defined(bspec.fullinertia[0]) && bspec.ialt.kind != OrientationType::Quat {
            return Err(SpecError::new(
                "fullinertia and inertial orientation cannot both be specified",
            ));
        }
        if is_defined(bspec.fullinertia[0])
            && (inertia[0] != 0.0 || inertia[1] != 0.0 || inertia[2] != 0.0)
        {
            return Err(SpecError::new(
                "fullinertia and diagonal inertia cannot both be specified",
            ));
        }
        if is_defined(bspec.fullinertia[0]) {
            let rotated = rotate_inertia(bspec.fullinertia, iquat);
            let err = full_inertia(&mut iquat, &mut inertia, rotated);
            if let Some(msg) = err
                && (id == 0
                    || spec.compiler.boundinertia <= 0.0
                    || inertia[2] < -USER_EPS * inertia[0].max(1.0))
            {
                return Err(SpecError::new(format!(
                    "error '{msg}' in fullinertia of body '{}'",
                    bspec.name
                )));
            }
        }
        if bspec.ialt.kind != OrientationType::Quat {
            resolve_orientation(
                &mut iquat,
                spec.compiler.degree,
                spec.compiler.eulerseq,
                &bspec.ialt,
            )
            .map_err(|e| {
                SpecError::new(format!("error '{e}' in body '{}' inertia alt", bspec.name))
            })?;
        }
        if let Some(fidx) = bspec.iframe
            && is_defined(ipos[0])
            && let Some(&(fpos, fquat)) = my_frames.get(fidx)
        {
            let mut p = fpos;
            let mut q = fquat;
            frame_accum(&mut p, &mut q, ipos, iquat);
            ipos = p;
            iquat = q;
        }

        // Compile all geoms belonging to this body.
        let mut geom_ids = Vec::with_capacity(bspec.geoms.len());
        let weld_is_mocap = if weldid == id {
            bspec.mocap
        } else {
            compiled_bodies[weldid].mocap
        };

        for gspec in &bspec.geoms {
            let gid = compiled_geoms.len();
            let inferinertia = id > 0
                && (!bspec.explicitinertial
                    || spec.compiler.inertiafromgeom == InertiaFromGeom::True)
                && gspec.group >= spec.compiler.inertiagrouprange[0]
                && gspec.group <= spec.compiler.inertiagrouprange[1];
            let cg = compile_geom(
                gid,
                id,
                weldid,
                weld_is_mocap,
                gspec,
                my_frames,
                inferinertia,
                spec,
                &assets,
                nuser.geom,
            )?;
            compiled_geoms.push(cg);
            geom_ids.push(gid);
        }

        // Infer inertia from geoms if requested.
        let infer_body = id > 0
            && (spec.compiler.inertiafromgeom == InertiaFromGeom::True
                || (!is_defined(ipos[0])
                    && spec.compiler.inertiafromgeom == InertiaFromGeom::Auto));
        if infer_body {
            infer_body_inertia_from_geoms(
                &geom_ids,
                &compiled_geoms,
                spec.compiler.inertiagrouprange,
                spec.compiler.boundinertia,
                &mut mass,
                &mut ipos,
                &mut iquat,
                &mut inertia,
            )?;
        }

        if !is_defined(ipos[0]) {
            ipos = pos;
            iquat = quat;
        }

        let unadjusted = [mass, inertia[0], inertia[1], inertia[2]];
        if id > 0 {
            mass = mass.max(spec.compiler.boundmass);
            inertia[0] = inertia[0].max(spec.compiler.boundinertia);
            inertia[1] = inertia[1].max(spec.compiler.boundinertia);
            inertia[2] = inertia[2].max(spec.compiler.boundinertia);
            if mass < 0.0 || inertia[0] < 0.0 || inertia[1] < 0.0 || inertia[2] < 0.0 {
                return Err(SpecError::new(format!(
                    "mass and inertia cannot be negative in body '{}'",
                    bspec.name
                )));
            }
            if inertia[0] + inertia[1] < inertia[2]
                || inertia[0] + inertia[2] < inertia[1]
                || inertia[1] + inertia[2] < inertia[0]
            {
                if spec.compiler.balanceinertia {
                    let avg = (inertia[0] + inertia[1] + inertia[2]) / 3.0;
                    inertia = [avg, avg, avg];
                } else {
                    return Err(SpecError::new(format!(
                        "inertia must satisfy A + B >= C in body '{}'; use 'balanceinertia' to fix",
                        bspec.name
                    )));
                }
            }
        }
        let inertia_adjusted = mass.to_bits() != unadjusted[0].to_bits()
            || inertia[0].to_bits() != unadjusted[1].to_bits()
            || inertia[1].to_bits() != unadjusted[2].to_bits()
            || inertia[2].to_bits() != unadjusted[3].to_bits();

        // Apply enclosing parent frame to body pose.
        if let Some(fidx) = bspec.frame {
            let &(fpos, fquat) = par_frames.get(fidx).ok_or_else(|| {
                SpecError::new(format!(
                    "invalid frame index {fidx} on body '{}'",
                    bspec.name
                ))
            })?;
            let mut p = fpos;
            let mut q = fquat;
            frame_accum(&mut p, &mut q, pos, quat);
            pos = p;
            quat = q;
        }

        // Free-joint inertial-frame alignment (phase 1: body + geoms).
        // Skip during `resolve_tree_inertials` (`validate_topology == false`) so `discardvisual`
        // and `fusestatic` preserve the un-aligned body inertial offset before final compilation.
        let align_free = validate_topology
            && bspec.joints.len() == 1
            && bspec.joints[0].kind == JointType::Free
            && bspec.bodies.is_empty()
            && (bspec.joints[0].align == AlignFree::True
                || (bspec.joints[0].align == AlignFree::Auto && spec.compiler.alignfree));
        let mut ipos_inv = [0.0; 3];
        let mut iquat_inv = [1.0, 0.0, 0.0, 0.0];
        if align_free {
            frame_accum(&mut pos, &mut quat, ipos, iquat);
            let (pi, qi) = frame_invert(ipos, iquat);
            ipos_inv = pi;
            iquat_inv = qi;
            ipos = [0.0; 3];
            iquat = [1.0, 0.0, 0.0, 0.0];
            for &gid in &geom_ids {
                let mut p = ipos_inv;
                let mut q = iquat_inv;
                frame_accum(
                    &mut p,
                    &mut q,
                    compiled_geoms[gid].pos,
                    compiled_geoms[gid].quat,
                );
                compiled_geoms[gid].pos = p;
                compiled_geoms[gid].quat = q;
            }
        }

        // Build body BVH in inertial frame.
        let bvh = build_body_bvh(ipos, iquat, &geom_ids, &compiled_geoms, &mut warnings);

        // Compile joints.
        let mut joint_ids = Vec::with_capacity(bspec.joints.len());
        let mut dofnum = 0_usize;
        for jspec in &bspec.joints {
            let jid = compiled_joints.len();
            let cj = compile_joint(jid, id, jspec, my_frames, spec, nuser.jnt, &mut warnings)?;
            dofnum += cj.kind.nv();
            compiled_joints.push(cj);
            joint_ids.push(jid);
        }
        if dofnum > 6 {
            return Err(SpecError::new(format!(
                "more than 6 dofs in body '{}'",
                bspec.name
            )));
        }
        let mut has_ball = false;
        for &jid in &joint_ids {
            let jt = compiled_joints[jid].kind;
            if has_ball && matches!(jt, JointType::Ball | JointType::Hinge) {
                return Err(SpecError::new(format!(
                    "ball followed by rotation in body '{}'",
                    bspec.name
                )));
            }
            if jt == JointType::Ball {
                has_ball = true;
            }
        }
        let cnt_free = joint_ids
            .iter()
            .filter(|&&jid| compiled_joints[jid].kind == JointType::Free)
            .count();
        if cnt_free > 1 || (cnt_free == 1 && joint_ids.len() > 1) {
            return Err(SpecError::new(format!(
                "free joint can only appear by itself in body '{}'",
                bspec.name
            )));
        }
        if validate_topology && cnt_free > 0 && parentid != 0 {
            return Err(SpecError::new(format!(
                "free joint can only be used on top level in body '{}'",
                bspec.name
            )));
        }
        if validate_topology && bspec.mocap && (dofnum > 0 || parentid != 0) {
            return Err(SpecError::new(format!(
                "mocap body '{}' is not a fixed child of world",
                bspec.name
            )));
        }

        // Global body pose in qpos0.
        let (xpos0, xquat0) = if id == 0 {
            ([0.0; 3], [1.0, 0.0, 0.0, 0.0])
        } else {
            let par = &compiled_bodies[parentid];
            let rpos = rot_vec_quat(pos, par.xquat0);
            (
                [
                    par.xpos0[0] + rpos[0],
                    par.xpos0[1] + rpos[1],
                    par.xpos0[2] + rpos[2],
                ],
                mul_quat(par.xquat0, quat),
            )
        };

        // Compile sites, cameras, lights.
        let mut site_ids = Vec::with_capacity(bspec.sites.len());
        for sspec in &bspec.sites {
            let sid = compiled_sites.len();
            let mut cs = compile_site(sid, id, sspec, my_frames, spec, &assets, nuser.site)?;
            if align_free {
                let mut p = ipos_inv;
                let mut q = iquat_inv;
                frame_accum(&mut p, &mut q, cs.pos, cs.quat);
                cs.pos = p;
                cs.quat = q;
            }
            compiled_sites.push(cs);
            site_ids.push(sid);
        }

        let mut cam_ids = Vec::with_capacity(bspec.cameras.len());
        for cspec in &bspec.cameras {
            let cid = compiled_cameras.len();
            let mut cc = compile_camera(cid, id, cspec, my_frames, spec, &body_map, nuser.cam)?;
            if align_free {
                let mut p = ipos_inv;
                let mut q = iquat_inv;
                frame_accum(&mut p, &mut q, cc.pos, cc.quat);
                cc.pos = p;
                cc.quat = q;
            }
            compiled_cameras.push(cc);
            cam_ids.push(cid);
        }

        let mut light_ids = Vec::with_capacity(bspec.lights.len());
        for lspec in &bspec.lights {
            let lid = compiled_lights.len();
            let mut cl = compile_light(lid, id, lspec, my_frames, &body_map, &assets.texture_map)?;
            if align_free {
                let mut p = ipos_inv;
                let mut q = iquat_inv;
                frame_accum(&mut p, &mut q, cl.pos, [1.0, 0.0, 0.0, 0.0]);
                cl.pos = p;
                cl.dir = rot_vec_quat(cl.dir, iquat_inv);
            }
            compiled_lights.push(cl);
            light_ids.push(lid);
        }

        compiled_bodies.push(CompiledBody {
            id,
            name: bspec.name.clone(),
            parentid,
            weldid,
            mocap: bspec.mocap,
            mocapid: -1,
            pos,
            quat,
            ipos,
            iquat,
            mass,
            inertia,
            gravcomp: bspec.gravcomp,
            sleep: bspec.sleep,
            simple: bspec.simple,
            userdata: b_userdata,
            xpos0,
            xquat0,
            joint_ids,
            geom_ids,
            site_ids,
            cam_ids,
            light_ids,
            child_body_ids: children_per_body[id].clone(),
            dofnum,
            subtreedofs: 0,
            bvh,
            inertia_adjusted,
            pending_mpos: bspec.pending_mpos.clone(),
            pending_mquat: bspec.pending_mquat.clone(),
        });
    }

    // Assign qposadr / dofadr on joints in pre-order body traversal.
    let mut qpos_cur = 0_usize;
    let mut dof_cur = 0_usize;
    for b in &compiled_bodies {
        for &jid in &b.joint_ids {
            compiled_joints[jid].qposadr = qpos_cur;
            compiled_joints[jid].dofadr = dof_cur;
            qpos_cur += compiled_joints[jid].kind.nq();
            dof_cur += compiled_joints[jid].kind.nv();
        }
    }

    // Assign mocapid.
    let mut nmocap = 0_i32;
    for b in &mut compiled_bodies {
        if b.mocap {
            b.mocapid = nmocap;
            nmocap += 1;
        }
    }

    Ok(CompiledTree {
        assets,
        nuser,
        bodies: compiled_bodies,
        joints: compiled_joints,
        geoms: compiled_geoms,
        sites: compiled_sites,
        cameras: compiled_cameras,
        lights: compiled_lights,
        body_map,
        joint_map,
        geom_map,
        site_map,
        cam_map,
        light_map,
        warnings,
    })
}

/// Resolve tree inertials without textures (`DiscardVisual` / `FuseStatic` helper).
///
/// # Errors
/// Returns [`SpecError`] if tree or asset resolution fails.
pub fn resolve_tree_inertials(
    spec: &MjSpec,
    vfs: Option<&MjVfs>,
) -> Result<ResolvedTreeInertials, SpecError> {
    let tree = compile_tree_inner(spec, vfs, false, false)?;
    let bodies = tree
        .bodies
        .iter()
        .map(|b| ResolvedBodyInertial {
            pos: b.pos,
            quat: b.quat,
            mass: b.mass,
            ipos: b.ipos,
            iquat: b.iquat,
            inertia: b.inertia,
            inertia_adjusted: b.inertia_adjusted,
        })
        .collect();
    let body_geom_masses = tree
        .bodies
        .iter()
        .map(|b| b.geom_ids.iter().map(|&gid| tree.geoms[gid].mass).collect())
        .collect();
    Ok(ResolvedTreeInertials {
        bodies,
        body_geom_masses,
    })
}

// ------------------------------------ Helper Functions -------------------------------------------

type FramePose = ([f64; 3], [f64; 4]);

fn compile_frames(
    frames: &[FrameSpec],
    degree: bool,
    eulerseq: [u8; 3],
) -> Result<Vec<FramePose>, SpecError> {
    let mut resolved: Vec<Option<FramePose>> = vec![None; frames.len()];
    for i in 0..frames.len() {
        // Resolve chain iteratively with cycle detection.
        let mut chain = Vec::new();
        let mut cur = i;
        let mut seen = HashSet::new();
        while resolved[cur].is_none() {
            if !seen.insert(cur) {
                return Err(SpecError::new("cyclic frame hierarchy"));
            }
            chain.push(cur);
            if let Some(p) = frames[cur].parent_frame {
                if p >= frames.len() {
                    return Err(SpecError::new("frame parent index out of bounds"));
                }
                cur = p;
            } else {
                break;
            }
        }
        for &idx in chain.iter().rev() {
            let f = &frames[idx];
            for s in f.scale {
                if !s.is_finite() || s <= 0.0 {
                    return Err(SpecError::new("frame scale must be finite and positive"));
                }
            }
            if !f.massscale.is_finite() || f.massscale < 0.0 {
                return Err(SpecError::new(
                    "frame massscale must be finite and non-negative",
                ));
            }
            let mut pos = f.pos;
            let mut quat = f.quat;
            resolve_orientation(&mut quat, degree, eulerseq, &f.alt)
                .map_err(|e| SpecError::new(format!("orientation error '{e}' in frame")))?;
            if let Some(pidx) = f.parent_frame {
                let (ppos, pquat) = resolved[pidx].expect("parent resolved");
                let mut acc_pos = ppos;
                let mut acc_quat = pquat;
                frame_accum(&mut acc_pos, &mut acc_quat, pos, quat);
                pos = acc_pos;
                quat = acc_quat;
            }
            norm_vec(&mut quat);
            resolved[idx] = Some((pos, quat));
        }
    }
    Ok(resolved.into_iter().map(|r| r.expect("resolved")).collect())
}

fn rotate_inertia(inert: [f64; 6], quat: [f64; 4]) -> [f64; 6] {
    let m = quat2mat(quat);
    let full = [
        inert[0], inert[3], inert[4], inert[3], inert[1], inert[5], inert[4], inert[5], inert[2],
    ];
    // tmp = R * full
    let mut tmp = [0.0_f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            tmp[3 * r + c] =
                m[3 * r] * full[c] + m[3 * r + 1] * full[3 + c] + m[3 * r + 2] * full[6 + c];
        }
    }
    // rot = tmp * R^T
    let mut rot = [0.0_f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            rot[3 * r + c] = tmp[3 * r] * m[3 * c]
                + tmp[3 * r + 1] * m[3 * c + 1]
                + tmp[3 * r + 2] * m[3 * c + 2];
        }
    }
    [rot[0], rot[4], rot[8], rot[1], rot[2], rot[5]]
}

fn full_inertia(
    quat: &mut [f64; 4],
    inertia: &mut [f64; 3],
    fullinertia: [f64; 6],
) -> Option<&'static str> {
    let full = [
        fullinertia[0],
        fullinertia[3],
        fullinertia[4],
        fullinertia[3],
        fullinertia[1],
        fullinertia[5],
        fullinertia[4],
        fullinertia[5],
        fullinertia[2],
    ];
    let (eigval, _eigvec, q) = eig3(full, 0.0);
    *quat = q;
    *inertia = eigval;
    if eigval[2] < USER_EPS {
        Some("inertia must have positive eigenvalues")
    } else {
        None
    }
}

fn resolve_fromto(
    entity: &str,
    kind: GeomType,
    fromto: [f64; 6],
    pos: &mut [f64; 3],
    quat: &mut [f64; 4],
    size: &mut [f64; 3],
) -> Result<(), SpecError> {
    if !matches!(
        kind,
        GeomType::Capsule | GeomType::Cylinder | GeomType::Ellipsoid | GeomType::Box
    ) {
        return Err(SpecError::new(format!(
            "fromto requires capsule, cylinder, box or ellipsoid in {entity}"
        )));
    }
    if pos[0] != 0.0 || pos[1] != 0.0 || pos[2] != 0.0 {
        return Err(SpecError::new(format!(
            "both pos and fromto defined in {entity}"
        )));
    }
    let mut vec = [
        fromto[0] - fromto[3],
        fromto[1] - fromto[4],
        fromto[2] - fromto[5],
    ];
    size[1] = norm_vec(&mut vec) * 0.5;
    if size[1] < USER_EPS {
        return Err(SpecError::new(format!(
            "fromto points too close in {entity}"
        )));
    }
    if matches!(kind, GeomType::Ellipsoid | GeomType::Box) {
        size[2] = size[1];
        size[1] = size[0];
    }
    pos[0] = f64::midpoint(fromto[0], fromto[3]);
    pos[1] = f64::midpoint(fromto[1], fromto[4]);
    pos[2] = f64::midpoint(fromto[2], fromto[5]);
    *quat = z2quat(vec);
    Ok(())
}

fn check_size(size: [f64; 3], kind: GeomType, label: &str) -> Result<(), SpecError> {
    if kind == GeomType::Plane {
        if size[2] <= 0.0 {
            return Err(SpecError::new(format!(
                "plane size(3) must be positive in {label}"
            )));
        }
        return Ok(());
    }
    let code = (kind as i32) as usize;
    if code < MJ_NGEOMTYPES {
        for i in 0..GEOM_INFO_SIZE_COUNT[code] {
            if size[i] <= 0.0 {
                return Err(SpecError::new(format!(
                    "size {i} must be positive in {label}"
                )));
            }
        }
    }
    Ok(())
}

fn mesh_half_extents(mesh: &CompiledMesh) -> [f64; 3] {
    [
        mesh.aamm[0].abs().max(mesh.aamm[3].abs()),
        mesh.aamm[1].abs().max(mesh.aamm[4].abs()),
        mesh.aamm[2].abs().max(mesh.aamm[5].abs()),
    ]
}

fn fit_geom_to_mesh(
    mesh: &CompiledMesh,
    kind: GeomType,
    fitaabb: bool,
    fitscale: f64,
    size: &mut [f64; 3],
    center: &mut [f64; 3],
) -> Result<(), SpecError> {
    if fitaabb {
        center[0] = f64::midpoint(mesh.aamm[0], mesh.aamm[3]);
        center[1] = f64::midpoint(mesh.aamm[1], mesh.aamm[4]);
        center[2] = f64::midpoint(mesh.aamm[2], mesh.aamm[5]);
        let hs = [
            mesh.aamm[3] - center[0],
            mesh.aamm[4] - center[1],
            mesh.aamm[5] - center[2],
        ];
        match kind {
            GeomType::Sphere => size[0] = hs[0].max(hs[1]).max(hs[2]),
            GeomType::Capsule => {
                size[0] = hs[0].max(hs[1]);
                size[1] = hs[2] - size[0];
            }
            GeomType::Cylinder => {
                size[0] = hs[0].max(hs[1]);
                size[1] = hs[2];
            }
            GeomType::Ellipsoid | GeomType::Box => {
                *size = hs;
            }
            _ => return Err(SpecError::new("invalid geom type in fitting mesh aabb")),
        }
    } else {
        let boxsz = mesh.boxsz;
        match kind {
            GeomType::Sphere => size[0] = (boxsz[0] + boxsz[1] + boxsz[2]) / 3.0,
            GeomType::Capsule => {
                size[0] = f64::midpoint(boxsz[0], boxsz[1]);
                size[1] = (boxsz[2] - 0.5 * size[0]).max(0.0);
            }
            GeomType::Cylinder => {
                size[0] = f64::midpoint(boxsz[0], boxsz[1]);
                size[1] = boxsz[2];
            }
            GeomType::Ellipsoid | GeomType::Box => {
                *size = boxsz;
            }
            _ => return Err(SpecError::new("invalid geom type in fitting mesh")),
        }
    }
    size[0] *= fitscale;
    size[1] *= fitscale;
    size[2] *= fitscale;
    Ok(())
}

fn geom_volume(
    kind: GeomType,
    size: [f64; 3],
    typeinertia: GeomInertia,
    mesh: Option<&CompiledMesh>,
) -> f64 {
    let pi = core::f64::consts::PI;
    if matches!(kind, GeomType::Mesh | GeomType::Sdf) {
        return mesh.map_or(0.0, |m| m.volume);
    }
    match kind {
        GeomType::Sphere => {
            let r = size[0];
            match typeinertia {
                GeomInertia::Volume => 4.0 * pi * r * r * r / 3.0,
                GeomInertia::Shell => 4.0 * pi * r * r,
            }
        }
        GeomType::Capsule => {
            let h = 2.0 * size[1];
            let r = size[0];
            match typeinertia {
                GeomInertia::Volume => pi * (r * r * h + 4.0 * r * r * r / 3.0),
                GeomInertia::Shell => 4.0 * pi * r * r + 2.0 * pi * r * h,
            }
        }
        GeomType::Cylinder => {
            let h = 2.0 * size[1];
            let r = size[0];
            match typeinertia {
                GeomInertia::Volume => pi * r * r * h,
                GeomInertia::Shell => 2.0 * pi * r * r + 2.0 * pi * r * h,
            }
        }
        GeomType::Ellipsoid => match typeinertia {
            GeomInertia::Volume => 4.0 * pi * size[0] * size[1] * size[2] / 3.0,
            GeomInertia::Shell => {
                let p = 1.6075_f64;
                let tmp = (size[0] * size[1]).powf(p)
                    + (size[1] * size[2]).powf(p)
                    + (size[2] * size[0]).powf(p);
                4.0 * pi * (tmp / 3.0).powf(1.0 / p)
            }
        },
        GeomType::Hfield | GeomType::Box => match typeinertia {
            GeomInertia::Volume => size[0] * size[1] * size[2] * 8.0,
            GeomInertia::Shell => 8.0 * (size[0] * size[1] + size[1] * size[2] + size[2] * size[0]),
        },
        _ => 0.0,
    }
}

fn geom_inertia(
    kind: GeomType,
    size: [f64; 3],
    mass: f64,
    typeinertia: GeomInertia,
    mesh: Option<&CompiledMesh>,
) -> [f64; 3] {
    let pi = core::f64::consts::PI;
    if matches!(kind, GeomType::Mesh | GeomType::Sdf) {
        if let Some(m) = mesh {
            let b = m.boxsz;
            return [
                mass * (b[1] * b[1] + b[2] * b[2]) / 3.0,
                mass * (b[0] * b[0] + b[2] * b[2]) / 3.0,
                mass * (b[0] * b[0] + b[1] * b[1]) / 3.0,
            ];
        }
        return [0.0; 3];
    }
    match kind {
        GeomType::Sphere => {
            let v = match typeinertia {
                GeomInertia::Volume => 2.0 * mass * size[0] * size[0] / 5.0,
                GeomInertia::Shell => 2.0 * mass * size[0] * size[0] / 3.0,
            };
            [v, v, v]
        }
        GeomType::Capsule => {
            let hh = size[1];
            let h = 2.0 * hh;
            let r = size[0];
            match typeinertia {
                GeomInertia::Volume => {
                    let sm = mass * 4.0 * r / (4.0 * r + 3.0 * h);
                    let cm = mass - sm;
                    let mut ix = cm * (3.0 * r * r + h * h) / 12.0;
                    let mut iz = cm * r * r * 0.5;
                    let si = 2.0 * sm * r * r / 5.0;
                    ix += si + sm * h * (3.0 * r + 2.0 * h) / 8.0;
                    iz += si;
                    [ix, ix, iz]
                }
                GeomInertia::Shell => {
                    let a_s = 4.0 * pi * r * r;
                    let a_c = 2.0 * pi * r * h;
                    let sm = mass * a_s / (a_s + a_c);
                    let cm = mass - sm;
                    let mut ix = cm * (6.0 * r * r + h * h) / 12.0;
                    let mut iz = cm * r * r;
                    let si = 2.0 * sm * r * r / 3.0;
                    let hs_com = 0.5 * r;
                    let hs_pos = hh + hs_com;
                    ix += si + sm * (hs_pos * hs_pos - hs_com * hs_com);
                    iz += si;
                    [ix, ix, iz]
                }
            }
        }
        GeomType::Cylinder => {
            let hh = size[1];
            let h = 2.0 * hh;
            let r = size[0];
            match typeinertia {
                GeomInertia::Volume => [
                    mass * (3.0 * r * r + h * h) / 12.0,
                    mass * (3.0 * r * r + h * h) / 12.0,
                    mass * r * r * 0.5,
                ],
                GeomInertia::Shell => {
                    let a_d = pi * r * r;
                    let a_c = 2.0 * pi * r * h;
                    let md = mass * a_d / (2.0 * a_d + a_c);
                    let mc = mass - 2.0 * md;
                    let ix = mc * (6.0 * r * r + h * h) / 12.0
                        + 2.0 * (md * r * r * 0.25 + md * hh * hh);
                    let iz = mc * r * r + 2.0 * (md * r * r * 0.5);
                    [ix, ix, iz]
                }
            }
        }
        GeomType::Ellipsoid => {
            let s00 = size[0] * size[0];
            let s11 = size[1] * size[1];
            let s22 = size[2] * size[2];
            match typeinertia {
                GeomInertia::Volume => [
                    mass * (s11 + s22) / 5.0,
                    mass * (s00 + s22) / 5.0,
                    mass * (s00 + s11) / 5.0,
                ],
                GeomInertia::Shell => {
                    let eps = 1e-6;
                    let va = 4.0 * pi * size[0] * size[1] * size[2] / 3.0;
                    let ae = size[0] + eps;
                    let be = size[1] + eps;
                    let ce = size[2] + eps;
                    let vb = 4.0 * pi * ae * be * ce / 3.0;
                    let dens = mass / (vb - va);
                    let ma = va * dens;
                    let mb = vb * dens;
                    [
                        mb * (be * be + ce * ce) / 5.0 - ma * (s11 + s22) / 5.0,
                        mb * (ae * ae + ce * ce) / 5.0 - ma * (s00 + s22) / 5.0,
                        mb * (ae * ae + be * be) / 5.0 - ma * (s00 + s11) / 5.0,
                    ]
                }
            }
        }
        GeomType::Hfield | GeomType::Box => {
            let s00 = size[0] * size[0];
            let s11 = size[1] * size[1];
            let s22 = size[2] * size[2];
            match typeinertia {
                GeomInertia::Volume => [
                    mass * (s11 + s22) / 3.0,
                    mass * (s00 + s22) / 3.0,
                    mass * (s00 + s11) / 3.0,
                ],
                GeomInertia::Shell => {
                    let lx = 2.0 * size[0];
                    let ly = 2.0 * size[1];
                    let lz = 2.0 * size[2];
                    let a0 = lx * ly;
                    let a1 = ly * lz;
                    let a2 = lz * lx;
                    let atot = 2.0 * (a0 + a1 + a2);
                    let m0 = mass * a0 / atot;
                    let m1 = mass * a1 / atot;
                    let m2 = mass * a2 / atot;
                    let ix0 = m0 * ly * ly / 12.0;
                    let iy0 = m0 * lx * lx / 12.0;
                    let iz0 = m0 * (lx * lx + ly * ly) / 12.0;
                    let ix1 = m1 * (ly * ly + lz * lz) / 12.0;
                    let iy1 = m1 * lz * lz / 12.0;
                    let iz1 = m1 * ly * ly / 12.0;
                    let ix2 = m2 * lz * lz / 12.0;
                    let iy2 = m2 * (lx * lx + lz * lz) / 12.0;
                    let iz2 = m2 * lx * lx / 12.0;
                    [
                        2.0 * (m0 * s22 + m2 * s11 + ix0 + ix1 + ix2),
                        2.0 * (m0 * s22 + m1 * s00 + iy0 + iy1 + iy2),
                        2.0 * (m1 * s00 + m2 * s11 + iz0 + iz1 + iz2),
                    ]
                }
            }
        }
        _ => [0.0; 3],
    }
}

fn compute_geom_aabb(
    kind: GeomType,
    size: [f64; 3],
    mesh: Option<&CompiledMesh>,
    hfield_size: Option<[f64; 4]>,
) -> [f64; 6] {
    let maxval = real_to_f64(MJ_MAXVAL);
    let aamm = match kind {
        GeomType::Hfield => {
            let hs = hfield_size.unwrap_or([0.0; 4]);
            [-hs[0], -hs[1], -hs[3], hs[0], hs[1], hs[2]]
        }
        GeomType::Sphere => [-size[0], -size[0], -size[0], size[0], size[0], size[0]],
        GeomType::Capsule => {
            let hz = size[0] + size[1];
            [-size[0], -size[0], -hz, size[0], size[0], hz]
        }
        GeomType::Cylinder => [-size[0], -size[0], -size[1], size[0], size[0], size[1]],
        GeomType::Mesh | GeomType::Sdf => mesh.map_or([0.0; 6], |m| m.aamm),
        GeomType::Plane => [-maxval, -maxval, -maxval, maxval, maxval, 0.0],
        _ => [-size[0], -size[1], -size[2], size[0], size[1], size[2]],
    };
    [
        f64::midpoint(aamm[0], aamm[3]),
        f64::midpoint(aamm[1], aamm[4]),
        f64::midpoint(aamm[2], aamm[5]),
        0.5 * (aamm[3] - aamm[0]),
        0.5 * (aamm[4] - aamm[1]),
        0.5 * (aamm[5] - aamm[2]),
    ]
}

fn compile_geom(
    _gid: usize,
    bodyid: usize,
    weldid: usize,
    weld_is_mocap: bool,
    gspec: &GeomSpec,
    body_frames: &[([f64; 3], [f64; 4])],
    inferinertia: bool,
    spec: &MjSpec,
    assets: &CompiledAssets,
    nuser_geom: usize,
) -> Result<CompiledGeom, SpecError> {
    if gspec.plugin.active && gspec.plugin.plugin_name.is_empty() && gspec.plugin.name.is_empty() {
        return Err(SpecError::new(format!(
            "blank plugin instance on geom '{}'",
            gspec.name
        )));
    }
    if gspec.userdata.len() > nuser_geom {
        return Err(SpecError::new(format!(
            "user has more values than nuser_geom in geom '{}'",
            gspec.name
        )));
    }
    let mut userdata = gspec.userdata.clone();
    userdata.resize(nuser_geom, 0.0);

    let type_code = gspec.kind as i32;
    if type_code < 0 || type_code >= MJ_NGEOMTYPES as i32 {
        return Err(SpecError::new(format!(
            "invalid type in geom '{}'",
            gspec.name
        )));
    }
    if !matches!(gspec.condim, 1 | 3 | 4 | 6) {
        return Err(SpecError::new(format!(
            "invalid condim {} in geom '{}'",
            gspec.condim, gspec.name
        )));
    }

    let mut mesh_id: Option<usize> = if gspec.meshname.is_empty() {
        None
    } else {
        Some(*assets.mesh_map.get(&gspec.meshname).ok_or_else(|| {
            SpecError::new(format!(
                "unknown mesh '{}' in geom '{}'",
                gspec.meshname, gspec.name
            ))
        })?)
    };
    let hfield_id: Option<usize> = if gspec.hfieldname.is_empty() {
        None
    } else {
        Some(*assets.hfield_map.get(&gspec.hfieldname).ok_or_else(|| {
            SpecError::new(format!(
                "unknown hfield '{}' in geom '{}'",
                gspec.hfieldname, gspec.name
            ))
        })?)
    };

    if (gspec.kind == GeomType::Mesh || (gspec.kind == GeomType::Sdf && !gspec.plugin.active))
        && mesh_id.is_none()
    {
        return Err(SpecError::new(format!(
            "mesh geom '{}' must have valid meshid",
            gspec.name
        )));
    }
    if (gspec.kind == GeomType::Hfield && hfield_id.is_none())
        || (gspec.kind != GeomType::Hfield && hfield_id.is_some())
    {
        return Err(SpecError::new(format!(
            "hfield geom '{}' must have valid hfieldid",
            gspec.name
        )));
    }
    if gspec.kind == GeomType::Plane && weldid != 0 && !weld_is_mocap {
        return Err(SpecError::new("plane only allowed in static bodies"));
    }

    let mut pos = gspec.pos;
    let mut quat = gspec.quat;
    let mut size = gspec.size;
    let mut surfacevel = gspec.surfacevel;
    norm_vec(&mut quat);

    if is_defined(gspec.fromto[0]) {
        resolve_fromto(
            "geom",
            gspec.kind,
            gspec.fromto,
            &mut pos,
            &mut quat,
            &mut size,
        )?;
    } else {
        resolve_orientation(
            &mut quat,
            spec.compiler.degree,
            spec.compiler.eulerseq,
            &gspec.alt,
        )
        .map_err(|e| SpecError::new(format!("orientation error '{e}' in geom '{}'", gspec.name)))?;
    }

    // Effective material (fallback to mesh's material if geom material empty).
    let eff_mat_name = if gspec.material.is_empty() {
        mesh_id.map_or("", |mi| assets.mesh_materials[mi].as_str())
    } else {
        gspec.material.as_str()
    };
    let matid = if eff_mat_name.is_empty() {
        -1
    } else {
        *assets.material_map.get(eff_mat_name).ok_or_else(|| {
            SpecError::new(format!(
                "unknown material '{eff_mat_name}' in geom '{}'",
                gspec.name
            ))
        })? as i32
    };

    // Mesh fitting and mesh frame accumulation.
    if let Some(mi) = mesh_id {
        if is_defined(gspec.fromto[0]) {
            return Err(SpecError::new("fromto cannot be used with mesh geom"));
        }
        let mesh = &assets.meshes[mi];
        let mut center = [0.0; 3];
        if !matches!(gspec.kind, GeomType::Mesh | GeomType::Sdf) {
            fit_geom_to_mesh(
                mesh,
                gspec.kind,
                spec.compiler.fitaabb,
                gspec.fitscale,
                &mut size,
                &mut center,
            )?;
            mesh_id = None;
        } else if gspec.typeinertia == GeomInertia::Shell {
            return Err(SpecError::new(
                "for mesh geoms, inertia should be specified in the mesh asset",
            ));
        }
        let mpos = [
            real_to_f64(mesh.pos[0]),
            real_to_f64(mesh.pos[1]),
            real_to_f64(mesh.pos[2]),
        ];
        let mquat = [
            real_to_f64(mesh.quat[0]),
            real_to_f64(mesh.quat[1]),
            real_to_f64(mesh.quat[2]),
            real_to_f64(mesh.quat[3]),
        ];
        let rot_c = rot_vec_quat(center, mquat);
        let meshpos = [mpos[0] + rot_c[0], mpos[1] + rot_c[1], mpos[2] + rot_c[2]];
        frame_accum(&mut pos, &mut quat, meshpos, mquat);

        if surfacevel.iter().any(|&v| v != 0.0) {
            let wxp = cross3([surfacevel[3], surfacevel[4], surfacevel[5]], meshpos);
            surfacevel[0] += wxp[0];
            surfacevel[1] += wxp[1];
            surfacevel[2] += wxp[2];
            let invq = [mquat[0], -mquat[1], -mquat[2], -mquat[3]];
            let lin = rot_vec_quat([surfacevel[0], surfacevel[1], surfacevel[2]], invq);
            let ang = rot_vec_quat([surfacevel[3], surfacevel[4], surfacevel[5]], invq);
            surfacevel[0..3].copy_from_slice(&lin);
            surfacevel[3..6].copy_from_slice(&ang);
        }
    }

    check_size(size, gspec.kind, "geom")?;

    if let Some(hi) = hfield_id {
        let hs = assets.hfield_size[hi];
        size[0] = hs[0];
        size[1] = hs[1];
        size[2] = 0.25 * hs[2] + 0.5 * hs[3];
    } else if matches!(gspec.kind, GeomType::Mesh | GeomType::Sdf)
        && let Some(mi) = mesh_id
    {
        size = mesh_half_extents(&assets.meshes[mi]);
    }

    if size.iter().any(|s| s.is_nan()) {
        return Err(SpecError::new("nan size in geom"));
    }

    let mesh_ref = mesh_id.map(|mi| &assets.meshes[mi]);
    let hf_size = hfield_id.map(|hi| assets.hfield_size[hi]);
    let aabb = compute_geom_aabb(gspec.kind, size, mesh_ref, hf_size);
    let rbound = if matches!(gspec.kind, GeomType::Mesh | GeomType::Sdf)
        && let Some(m) = mesh_ref
    {
        let h = mesh_half_extents(m);
        (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt()
    } else {
        0.0
    };

    let mut mass = 0.0_f64;
    let mut inertia = [0.0_f64; 3];
    if inferinertia {
        let vol = geom_volume(gspec.kind, size, gspec.typeinertia, mesh_ref);
        let mut dens = gspec.density;
        if is_defined(gspec.mass) {
            if gspec.mass == 0.0 {
                mass = 0.0;
                dens = 0.0;
            } else if vol > USER_EPS {
                mass = gspec.mass;
                dens = gspec.mass / vol;
                inertia = geom_inertia(gspec.kind, size, mass, gspec.typeinertia, mesh_ref);
            }
        } else if dens != 0.0 {
            mass = dens * vol;
            inertia = geom_inertia(gspec.kind, size, mass, gspec.typeinertia, mesh_ref);
        }
        if mass < 0.0 || inertia[0] < 0.0 || inertia[1] < 0.0 || inertia[2] < 0.0 || dens < 0.0 {
            return Err(SpecError::new(
                "mass, inertia or density are negative in geom",
            ));
        }
    }

    let mut fluid = [0.0 as Real; MJ_NFLUID];
    if gspec.fluid_ellipsoid > (0.0 as Real) {
        fluid[0] = gspec.fluid_ellipsoid;
        fluid[1..6].copy_from_slice(&gspec.fluid_coefs);
    }

    if let Some(fidx) = gspec.frame {
        let &(fpos, fquat) = body_frames
            .get(fidx)
            .ok_or_else(|| SpecError::new("invalid frame index on geom"))?;
        let mut p = fpos;
        let mut q = fquat;
        frame_accum(&mut p, &mut q, pos, quat);
        pos = p;
        quat = q;
    }

    let dataid = if matches!(gspec.kind, GeomType::Mesh | GeomType::Sdf) {
        mesh_id.map_or(-1, |mi| mi as i32)
    } else if let Some(hi) = hfield_id {
        hi as i32
    } else {
        -1
    };

    Ok(CompiledGeom {
        name: gspec.name.clone(),
        bodyid,
        kind: gspec.kind,
        pos,
        quat,
        size,
        aabb,
        rbound,
        contype: gspec.contype,
        conaffinity: gspec.conaffinity,
        condim: gspec.condim,
        priority: gspec.priority,
        friction: gspec.friction,
        solref: gspec.solref,
        solimp: gspec.solimp,
        margin: gspec.margin,
        gap: gspec.gap,
        surfacevel,
        adhesion: gspec.adhesion,
        fluid,
        matid,
        dataid,
        group: gspec.group,
        castshadow: gspec.castshadow,
        rgba: gspec.rgba,
        userdata,
        mass,
        inertia,
    })
}

fn infer_body_inertia_from_geoms(
    geom_ids: &[usize],
    geoms: &[CompiledGeom],
    group_range: [i32; 2],
    boundinertia: f64,
    mass: &mut f64,
    ipos: &mut [f64; 3],
    iquat: &mut [f64; 4],
    inertia: &mut [f64; 3],
) -> Result<(), SpecError> {
    let sel: Vec<&CompiledGeom> = geom_ids
        .iter()
        .map(|&gid| &geoms[gid])
        .filter(|g| g.group >= group_range[0] && g.group <= group_range[1] && g.mass > USER_EPS)
        .collect();
    if sel.len() == 1 {
        *ipos = sel[0].pos;
        *iquat = sel[0].quat;
        *mass = sel[0].mass;
        *inertia = sel[0].inertia;
    } else if sel.len() > 1 {
        let mut m = 0.0_f64;
        let mut com = [0.0_f64; 3];
        for g in &sel {
            m += g.mass;
            com[0] += g.mass * g.pos[0];
            com[1] += g.mass * g.pos[1];
            com[2] += g.mass * g.pos[2];
        }
        if m < USER_EPS {
            return Err(SpecError::new(
                "body mass is too small, cannot compute center of mass",
            ));
        }
        *mass = m;
        *ipos = [com[0] / m, com[1] / m, com[2] / m];
        let mut toti = [0.0_f64; 6];
        for g in &sel {
            let dpos = [g.pos[0] - ipos[0], g.pos[1] - ipos[1], g.pos[2] - ipos[2]];
            let i0 = global_inertia(g.inertia, g.quat);
            let i1 = offcenter_inertia(g.mass, dpos);
            for k in 0..6 {
                toti[k] += i0[k] + i1[k];
            }
        }
        if let Some(err) = full_inertia(iquat, inertia, toti)
            && (boundinertia <= 0.0 || inertia[2] < -USER_EPS * inertia[0].max(1.0))
        {
            return Err(SpecError::new(format!(
                "error '{err}' in principal axes of inferred inertia"
            )));
        }
    }
    Ok(())
}

fn compile_joint(
    jid: usize,
    bodyid: usize,
    jspec: &crate::spec::JointSpec,
    body_frames: &[([f64; 3], [f64; 4])],
    spec: &MjSpec,
    nuser_jnt: usize,
    warnings: &mut Vec<String>,
) -> Result<CompiledJoint, SpecError> {
    if jspec.userdata.len() > nuser_jnt {
        return Err(SpecError::new(
            "user has more values than nuser_jnt in joint",
        ));
    }
    let mut userdata = jspec.userdata.clone();
    userdata.resize(nuser_jnt, 0.0);

    if (jspec.springdamper[0] != 0.0 || jspec.springdamper[1] != 0.0)
        && (jspec.springdamper[0] <= 0.0 || jspec.springdamper[1] <= 0.0)
    {
        return Err(SpecError::new(
            "when defined, springdamper values must be positive in joint",
        ));
    }
    if jspec.springyield < 0.0 {
        return Err(SpecError::new("springyield cannot be negative in joint"));
    }

    let mut range = jspec.range;
    let limited_flag = if jspec.kind == JointType::Free {
        if jspec.limited == Limited::True {
            warnings.push("free joint cannot be limited, ignoring limited=\"true\"".to_owned());
        }
        Limited::False
    } else {
        if jspec.limited == Limited::Auto
            && !spec.compiler.autolimits
            && (range[0] != 0.0 || range[1] != 0.0)
        {
            return Err(SpecError::new(
                "joint has range but autolimits is false and limited is auto",
            ));
        }
        jspec.limited
    };
    let is_limited =
        limited_flag == Limited::True || (limited_flag == Limited::Auto && range[0] < range[1]);
    if is_limited {
        if range[0] >= range[1] && jspec.kind != JointType::Ball {
            return Err(SpecError::new(
                "range[0] should be smaller than range[1] in joint",
            ));
        }
        if range[0] != 0.0 && jspec.kind == JointType::Ball {
            return Err(SpecError::new("range[0] should be 0 in ball joint"));
        }
        if spec.compiler.degree && matches!(jspec.kind, JointType::Hinge | JointType::Ball) {
            let deg2rad = core::f64::consts::PI / 180.0;
            if range[0] != 0.0 {
                range[0] *= deg2rad;
            }
            if range[1] != 0.0 {
                range[1] *= deg2rad;
            }
        }
    }

    let actfrc_flag = if matches!(jspec.kind, JointType::Free | JointType::Ball) {
        Limited::False
    } else {
        if jspec.actfrclimited == Limited::Auto
            && !spec.compiler.autolimits
            && (jspec.actfrcrange[0] != 0.0 || jspec.actfrcrange[1] != 0.0)
        {
            return Err(SpecError::new(
                "joint has actfrcrange but autolimits is false and actfrclimited is auto",
            ));
        }
        jspec.actfrclimited
    };
    let is_actfrclimited = actfrc_flag == Limited::True
        || (actfrc_flag == Limited::Auto && jspec.actfrcrange[0] < jspec.actfrcrange[1]);
    if is_actfrclimited && jspec.actfrcrange[0] >= jspec.actfrcrange[1] {
        return Err(SpecError::new(
            "actfrcrange[0] should be smaller than actfrcrange[1] in joint",
        ));
    }

    let mut axis = if matches!(jspec.kind, JointType::Free | JointType::Ball) {
        [0.0, 0.0, 1.0]
    } else if let Some(fidx) = jspec.frame {
        let &(_, fquat) = body_frames
            .get(fidx)
            .ok_or_else(|| SpecError::new("invalid frame index on joint"))?;
        rot_vec_quat(jspec.axis, fquat)
    } else {
        jspec.axis
    };
    if norm_vec(&mut axis) < USER_EPS {
        return Err(SpecError::new("axis too small in joint"));
    }
    if jspec.kind == JointType::Free && jspec.springyield > 0.0 {
        return Err(SpecError::new(
            "springyield should not be defined in free joint",
        ));
    }

    let pos = if jspec.kind == JointType::Free {
        [0.0; 3]
    } else if let Some(fidx) = jspec.frame {
        let &(fpos, fquat) = body_frames
            .get(fidx)
            .ok_or_else(|| SpecError::new("invalid frame index on joint"))?;
        let mut p = fpos;
        let mut q = fquat;
        frame_accum(&mut p, &mut q, jspec.pos, [1.0, 0.0, 0.0, 0.0]);
        p
    } else {
        jspec.pos
    };

    let mut ref_val = jspec.ref_val;
    let mut springref = jspec.springref;
    let mut springyield = jspec.springyield;
    if spec.compiler.degree {
        let deg2rad = core::f64::consts::PI / 180.0;
        if jspec.kind == JointType::Hinge {
            ref_val *= deg2rad;
            springref *= deg2rad;
        }
        if matches!(jspec.kind, JointType::Hinge | JointType::Ball) {
            springyield *= deg2rad;
        }
    }

    Ok(CompiledJoint {
        id: jid,
        name: jspec.name.clone(),
        bodyid,
        kind: jspec.kind,
        pos,
        axis,
        ref_val,
        springref,
        stiffness: jspec.stiffness,
        springyield,
        springdamper: jspec.springdamper,
        limited: is_limited,
        range,
        margin: jspec.margin,
        solref_limit: jspec.solref_limit,
        solimp_limit: jspec.solimp_limit,
        actfrclimited: is_actfrclimited,
        actfrcrange: jspec.actfrcrange,
        armature: jspec.armature,
        damping: jspec.damping,
        frictionloss: jspec.frictionloss,
        solref_friction: jspec.solref_friction,
        solimp_friction: jspec.solimp_friction,
        group: jspec.group,
        actgravcomp: jspec.actgravcomp,
        userdata,
        qposadr: 0,
        dofadr: 0,
        pending_qpos: jspec.pending_qpos.clone(),
        pending_qvel: jspec.pending_qvel.clone(),
    })
}

fn compile_site(
    _sid: usize,
    bodyid: usize,
    sspec: &crate::spec::SiteSpec,
    body_frames: &[([f64; 3], [f64; 4])],
    spec: &MjSpec,
    assets: &CompiledAssets,
    nuser_site: usize,
) -> Result<CompiledSite, SpecError> {
    if sspec.userdata.len() > nuser_site {
        return Err(SpecError::new(
            "user has more values than nuser_site in site",
        ));
    }
    let mut userdata = sspec.userdata.clone();
    userdata.resize(nuser_site, 0.0);

    if !sspec.kind.is_compact_convex() {
        return Err(SpecError::new(
            "hfields, planes, and SDFs not allowed in site",
        ));
    }
    let mesh_id =
        if sspec.meshname.is_empty() {
            None
        } else {
            Some(*assets.mesh_map.get(&sspec.meshname).ok_or_else(|| {
                SpecError::new(format!("unknown mesh '{}' in site", sspec.meshname))
            })?)
        };
    if sspec.kind == GeomType::Mesh && mesh_id.is_none() {
        return Err(SpecError::new("mesh site must have valid meshid"));
    }
    if sspec.kind != GeomType::Mesh && mesh_id.is_some() {
        return Err(SpecError::new("mesh can only be specified for mesh sites"));
    }

    let mut pos = sspec.pos;
    let mut quat = sspec.quat;
    let mut size = sspec.size;
    if is_defined(sspec.fromto[0]) {
        if mesh_id.is_some() {
            return Err(SpecError::new("fromto cannot be used with mesh site"));
        }
        resolve_fromto(
            "site",
            sspec.kind,
            sspec.fromto,
            &mut pos,
            &mut quat,
            &mut size,
        )?;
    } else {
        resolve_orientation(
            &mut quat,
            spec.compiler.degree,
            spec.compiler.eulerseq,
            &sspec.alt,
        )
        .map_err(|e| SpecError::new(format!("orientation error '{e}' in site")))?;
    }
    if let Some(mi) = mesh_id {
        size = mesh_half_extents(&assets.meshes[mi]);
    }
    if let Some(fidx) = sspec.frame {
        let &(fpos, fquat) = body_frames
            .get(fidx)
            .ok_or_else(|| SpecError::new("invalid frame index on site"))?;
        let mut p = fpos;
        let mut q = fquat;
        frame_accum(&mut p, &mut q, pos, quat);
        pos = p;
        quat = q;
    }
    norm_vec(&mut quat);
    check_size(size, sspec.kind, "site")?;

    let eff_mat = if sspec.material.is_empty() {
        mesh_id.map_or("", |mi| assets.mesh_materials[mi].as_str())
    } else {
        sspec.material.as_str()
    };
    let matid = if eff_mat.is_empty() {
        -1
    } else {
        *assets
            .material_map
            .get(eff_mat)
            .ok_or_else(|| SpecError::new(format!("unknown material '{eff_mat}' in site")))?
            as i32
    };

    Ok(CompiledSite {
        name: sspec.name.clone(),
        bodyid,
        kind: sspec.kind,
        pos,
        quat,
        size,
        matid,
        dataid: mesh_id.map_or(-1, |mi| mi as i32),
        group: sspec.group,
        rgba: sspec.rgba,
        userdata,
    })
}

fn compile_camera(
    _cid: usize,
    bodyid: usize,
    cspec: &crate::spec::CameraSpec,
    body_frames: &[([f64; 3], [f64; 4])],
    spec: &MjSpec,
    body_map: &HashMap<String, usize>,
    nuser_cam: usize,
) -> Result<CompiledCamera, SpecError> {
    if cspec.userdata.len() > nuser_cam {
        return Err(SpecError::new(
            "user has more values than nuser_cam in camera",
        ));
    }
    let mut userdata = cspec.userdata.clone();
    userdata.resize(nuser_cam, 0.0);

    let mut pos = cspec.pos;
    let mut quat = cspec.quat;
    resolve_orientation(
        &mut quat,
        spec.compiler.degree,
        spec.compiler.eulerseq,
        &cspec.alt,
    )
    .map_err(|e| SpecError::new(format!("orientation error '{e}' in camera")))?;
    if let Some(fidx) = cspec.frame {
        let &(fpos, fquat) = body_frames
            .get(fidx)
            .ok_or_else(|| SpecError::new("invalid frame index on camera"))?;
        let mut p = fpos;
        let mut q = fquat;
        frame_accum(&mut p, &mut q, pos, quat);
        pos = p;
        quat = q;
    }
    norm_vec(&mut quat);

    let targetbodyid = if cspec.targetbody.is_empty() {
        -1
    } else {
        *body_map.get(&cspec.targetbody).ok_or_else(|| {
            SpecError::new(format!(
                "unknown target body '{}' in camera",
                cspec.targetbody
            ))
        })? as i32
    };

    if cspec.fovy >= 180.0 {
        return Err(SpecError::new(format!(
            "fovy too large in camera '{}'",
            cspec.name
        )));
    }
    let mut has_dist = false;
    for d in cspec.distortion {
        if !d.is_finite() {
            return Err(SpecError::new(
                "distortion coefficients must be finite in camera",
            ));
        }
        if d != 0.0 {
            has_dist = true;
        }
    }
    if has_dist && cspec.proj == ProjectionType::Orthographic {
        return Err(SpecError::new(
            "lens distortion is not supported for orthographic projection",
        ));
    }

    let has_intrinsic = cspec.focal_length != [0.0, 0.0]
        || cspec.focal_pixel != [0.0, 0.0]
        || cspec.principal_length != [0.0, 0.0]
        || cspec.principal_pixel != [0.0, 0.0];
    let has_sensorsize = cspec.sensor_size[0] > 0.0 && cspec.sensor_size[1] > 0.0;
    if has_intrinsic && !has_sensorsize {
        return Err(SpecError::new(
            "focal/principal require sensorsize in camera",
        ));
    }
    if has_sensorsize && (cspec.resolution[0] <= 0 || cspec.resolution[1] <= 0) {
        return Err(SpecError::new(
            "sensorsize requires positive resolution in camera",
        ));
    }

    let mut intrinsic = cspec.intrinsic;
    let mut fovy = cspec.fovy;
    if has_sensorsize {
        let pd = [
            cspec.resolution[0] as f32 / cspec.sensor_size[0],
            cspec.resolution[1] as f32 / cspec.sensor_size[1],
        ];
        intrinsic[0] = if cspec.focal_pixel[0] == 0.0 {
            cspec.focal_length[0]
        } else {
            cspec.focal_pixel[0] / pd[0]
        };
        intrinsic[1] = if cspec.focal_pixel[1] == 0.0 {
            cspec.focal_length[1]
        } else {
            cspec.focal_pixel[1] / pd[1]
        };
        intrinsic[2] = if cspec.principal_pixel[0] == 0.0 {
            cspec.principal_length[0]
        } else {
            cspec.principal_pixel[0] / pd[0]
        };
        intrinsic[3] = if cspec.principal_pixel[1] == 0.0 {
            cspec.principal_length[1]
        } else {
            cspec.principal_pixel[1] / pd[1]
        };
        fovy = f64::from(cspec.sensor_size[1] * 0.5).atan2(f64::from(intrinsic[1])) * 360.0
            / core::f64::consts::PI;
    } else {
        intrinsic[0] = spec.visual.map.znear;
        intrinsic[1] = spec.visual.map.znear;
    }

    Ok(CompiledCamera {
        name: cspec.name.clone(),
        bodyid,
        pos,
        quat,
        mode: cspec.mode,
        targetbodyid,
        proj: cspec.proj,
        resolution: cspec.resolution,
        output: cspec.output,
        fovy,
        ipd: cspec.ipd,
        sensor_size: cspec.sensor_size,
        intrinsic,
        distortion: cspec.distortion,
        userdata,
    })
}

fn compile_light(
    _lid: usize,
    bodyid: usize,
    lspec: &crate::spec::LightSpec,
    body_frames: &[([f64; 3], [f64; 4])],
    body_map: &HashMap<String, usize>,
    tex_map: &HashMap<String, usize>,
) -> Result<CompiledLight, SpecError> {
    let mut pos = lspec.pos;
    let mut dir = lspec.dir;
    if let Some(fidx) = lspec.frame {
        let &(fpos, fquat) = body_frames
            .get(fidx)
            .ok_or_else(|| SpecError::new("invalid frame index on light"))?;
        let mut p = fpos;
        let mut q = fquat;
        frame_accum(&mut p, &mut q, pos, [1.0, 0.0, 0.0, 0.0]);
        pos = p;
        dir = rot_vec_quat(dir, fquat);
    }
    if norm_vec(&mut dir) < USER_EPS {
        return Err(SpecError::new("zero direction in light"));
    }
    if !(0.0..=1.0).contains(&lspec.softness) {
        return Err(SpecError::new("light softness must be in [0, 1]"));
    }
    let targetbodyid = if lspec.targetbody.is_empty() {
        -1
    } else {
        *body_map.get(&lspec.targetbody).ok_or_else(|| {
            SpecError::new(format!(
                "unknown target body '{}' in light",
                lspec.targetbody
            ))
        })? as i32
    };
    let texid = if lspec.texture.is_empty() {
        -1
    } else {
        *tex_map.get(&lspec.texture).ok_or_else(|| {
            SpecError::new(format!("unknown texture '{}' in light", lspec.texture))
        })? as i32
    };
    Ok(CompiledLight {
        name: lspec.name.clone(),
        bodyid,
        pos,
        dir,
        mode: lspec.mode,
        targetbodyid,
        active: lspec.active,
        kind: lspec.kind,
        texid,
        castshadow: lspec.castshadow,
        bulbradius: lspec.bulbradius,
        intensity: lspec.intensity,
        range: lspec.range,
        attenuation: lspec.attenuation,
        cutoff: lspec.cutoff,
        softness: lspec.softness,
        exponent: lspec.exponent,
        ambient: lspec.ambient,
        diffuse: lspec.diffuse,
        specular: lspec.specular,
    })
}

/// Build body-level colliding-geom BVH in body inertial frame (`mjCBoundingVolumeHierarchy`).
fn build_body_bvh(
    ipos: [f64; 3],
    iquat: [f64; 4],
    geom_ids: &[usize],
    geoms: &[CompiledGeom],
    warnings: &mut Vec<String>,
) -> BodyBvh {
    #[derive(Clone, Copy)]
    struct Elem {
        gid: usize,
        lpos: [f64; 3],
        orig: usize,
    }
    let qinv = [iquat[0], -iquat[1], -iquat[2], -iquat[3]];
    let mut elems: Vec<Elem> = Vec::new();
    for (orig, &gid) in geom_ids.iter().enumerate() {
        let g = &geoms[gid];
        if g.contype != 0 || g.conaffinity != 0 {
            let rel = [g.pos[0] - ipos[0], g.pos[1] - ipos[1], g.pos[2] - ipos[2]];
            let lpos = rot_vec_quat(rel, qinv);
            elems.push(Elem { gid, lpos, orig });
        }
    }
    if elems.is_empty() {
        return BodyBvh::default();
    }

    let mut bvh = BodyBvh::default();
    let mut warn_depth = false;

    #[allow(clippy::items_after_statements)]
    fn make_node(
        elems: &mut [Elem],
        lev: i32,
        ipos: [f64; 3],
        qinv: [f64; 4],
        geoms: &[CompiledGeom],
        bvh: &mut BodyBvh,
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
            let g = &geoms[e.gid];
            let ga = [
                g.aabb[0] - g.aabb[3],
                g.aabb[1] - g.aabb[4],
                g.aabb[2] - g.aabb[5],
                g.aabb[0] + g.aabb[3],
                g.aabb[1] + g.aabb[4],
                g.aabb[2] + g.aabb[5],
            ];
            for v in 0..8 {
                let corner = [
                    if (v & 1) != 0 { ga[3] } else { ga[0] },
                    if (v & 2) != 0 { ga[4] } else { ga[1] },
                    if (v & 4) != 0 { ga[5] } else { ga[2] },
                ];
                let mut bx = rot_vec_quat(corner, g.quat);
                bx[0] += g.pos[0] - ipos[0];
                bx[1] += g.pos[1] - ipos[1];
                bx[2] += g.pos[2] - ipos[2];
                let pt = rot_vec_quat(bx, qinv);
                for k in 0..3 {
                    aamm[k] = aamm[k].min(pt[k]);
                    aamm[k + 3] = aamm[k + 3].max(pt[k]);
                }
            }
        }
        for k in 0..3 {
            if (aamm[k] - aamm[k + 3]).abs() < USER_EPS {
                aamm[k] -= USER_EPS;
                aamm[k + 3] += USER_EPS;
            }
        }
        let idx = bvh.nbvh;
        bvh.nbvh += 1;
        bvh.child.push(-1);
        bvh.child.push(-1);
        bvh.nodeid.push(-1);
        bvh.depth.push(lev);
        bvh.aabb.extend_from_slice(&[
            f64_to_real(f64::midpoint(aamm[0], aamm[3])),
            f64_to_real(f64::midpoint(aamm[1], aamm[4])),
            f64_to_real(f64::midpoint(aamm[2], aamm[5])),
            f64_to_real(0.5 * (aamm[3] - aamm[0])),
            f64_to_real(0.5 * (aamm[4] - aamm[1])),
            f64_to_real(0.5 * (aamm[5] - aamm[2])),
        ]);

        if elems.len() == 1 {
            bvh.nodeid[idx] = elems[0].gid as i32;
            return idx as i32;
        }
        let edges = [aamm[3] - aamm[0], aamm[4] - aamm[1], aamm[5] - aamm[2]];
        let mut axis = 0_usize;
        if edges[1] >= edges[0] + USER_EPS {
            axis = 1;
        }
        if edges[2] >= edges[axis] + USER_EPS {
            axis = 2;
        }
        let mid = elems.len() / 2;
        elems.select_nth_unstable_by(mid, |a, b| {
            if (a.lpos[axis] - b.lpos[axis]).abs() > USER_EPS {
                a.lpos[axis].total_cmp(&b.lpos[axis])
            } else {
                a.orig.cmp(&b.orig)
            }
        });
        let (left_slice, right_slice) = elems.split_at_mut(mid);
        let lchild = make_node(left_slice, lev + 1, ipos, qinv, geoms, bvh, warn_depth);
        let rchild = make_node(right_slice, lev + 1, ipos, qinv, geoms, bvh, warn_depth);
        bvh.child[2 * idx] = lchild;
        bvh.child[2 * idx + 1] = rchild;
        if lev as usize > MJ_MAXTREEDEPTH {
            *warn_depth = true;
        }
        idx as i32
    }

    make_node(&mut elems, 0, ipos, qinv, geoms, &mut bvh, &mut warn_depth);
    if warn_depth {
        warnings.push("max tree depth exceeded in body BVH".to_owned());
    }
    bvh
}
