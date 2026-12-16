// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Canonical MuJoCo 4.1.1 X-macro tables (`MJMODEL_*` and `MJDATA_*` from `mjxmacro.h`).

/// Number of `MjSize` fields in `MjModel` (`MJMODEL_SIZES`, 100 in MuJoCo 4.1.1).
pub const MJMODEL_NSIZE: usize = 100;

/// Number of pointer/SoA array fields in `MjModel` (`MJMODEL_POINTERS`, 497 in MuJoCo 4.1.1).
pub const MJMODEL_NPTR: usize = 497;

/// Number of persistent SoA array fields in `MjData` (`MJDATA_POINTERS`, 100 in MuJoCo 4.1.1).
pub const MJDATA_NPTR: usize = 100;

/// Number of arena-allocated array fields in `MjData` (`MJDATA_ARENA_POINTERS`, 79 in MuJoCo 4.1.1).
pub const MJDATA_NARENA_PTR: usize = 79;

/// Invoke `$mac!` with the 86 layout-defining `MJMODEL_SIZES_LAYOUT` fields.
#[macro_export]
macro_rules! mjmodel_sizes_layout {
    ($mac:ident) => {
        $mac! {
            #[doc = "Number of generalized coordinates = dim(qpos)."]
            nq,
            #[doc = "Number of degrees of freedom = dim(qvel)."]
            nv,
            #[doc = "Number of scalar controls = dim(ctrl)."]
            nu,
            #[doc = "Number of actuators."]
            nactuator,
            #[doc = "Number of force outputs, derived from transmission type."]
            nout,
            #[doc = "Number of activation states = dim(act)."]
            na,
            #[doc = "Number of bodies."]
            nbody,
            #[doc = "Number of total bounding volumes in all bodies."]
            nbvh,
            #[doc = "Number of static bounding volumes (aabb stored in `mjModel`)."]
            nbvhstatic,
            #[doc = "Number of dynamic bounding volumes (aabb stored in `mjData`)."]
            nbvhdynamic,
            #[doc = "Number of total octree cells in all meshes."]
            noct,
            #[doc = "Number of joints."]
            njnt,
            #[doc = "Number of kinematic trees under world body."]
            ntree,
            #[doc = "Number of non-zeros in sparse inertia matrix."]
            nM,
            #[doc = "Number of non-zeros in sparse body-dof matrix."]
            nB,
            #[doc = "Number of non-zeros in sparse reduced dof-dof matrix."]
            nC,
            #[doc = "Number of non-zeros in sparse dof-dof matrix."]
            nD,
            #[doc = "Number of geoms."]
            ngeom,
            #[doc = "Number of sites."]
            nsite,
            #[doc = "Number of cameras."]
            ncam,
            #[doc = "Number of lights."]
            nlight,
            #[doc = "Number of flexes."]
            nflex,
            #[doc = "Number of dofs in all flexes."]
            nflexnode,
            #[doc = "Number of vertices in all flexes."]
            nflexvert,
            #[doc = "Number of edges in all flexes."]
            nflexedge,
            #[doc = "Number of elements in all flexes."]
            nflexelem,
            #[doc = "Number of element vertex ids in all flexes."]
            nflexelemdata,
            #[doc = "Number of stiffness parameters in all flexes."]
            nflexstiffness,
            #[doc = "Number of bending parameters in all flexes."]
            nflexbending,
            #[doc = "Number of sparse metric factor ordering slots."]
            nefmCvert,
            #[doc = "Number of element edge ids in all flexes."]
            nflexelemedge,
            #[doc = "Number of shell fragment vertex ids in all flexes."]
            nflexshelldata,
            #[doc = "Number of finite cells/quads in interpolated flexes."]
            nflexcell,
            #[doc = "Number of cage-bound vertices in all shell flexes."]
            nflexcagevert,
            #[doc = "Number of vertices with texture coordinates."]
            nflextexcoord,
            #[doc = "Number of non-zeros in sparse flexedge Jacobian matrix."]
            nJfe,
            #[doc = "Number of meshes."]
            nmesh,
            #[doc = "Number of vertices in all meshes."]
            nmeshvert,
            #[doc = "Number of normals in all meshes."]
            nmeshnormal,
            #[doc = "Number of texcoords in all meshes."]
            nmeshtexcoord,
            #[doc = "Number of triangular faces in all meshes."]
            nmeshface,
            #[doc = "Number of ints in mesh auxiliary data."]
            nmeshgraph,
            #[doc = "Number of hull vertices in all meshes."]
            nmeshhullvert,
            #[doc = "Number of 4-wide hull edge blocks in all meshes."]
            nmeshhullblk,
            #[doc = "Number of polygons in all meshes."]
            nmeshpoly,
            #[doc = "Number of vertices in all polygons."]
            nmeshpolyvert,
            #[doc = "Number of polygons in vertex map."]
            nmeshpolymap,
            #[doc = "Number of skins."]
            nskin,
            #[doc = "Number of vertices in all skins."]
            nskinvert,
            #[doc = "Number of vertices with texcoords in all skins."]
            nskintexvert,
            #[doc = "Number of triangular faces in all skins."]
            nskinface,
            #[doc = "Number of bones in all skins."]
            nskinbone,
            #[doc = "Number of vertices in all skin bones."]
            nskinbonevert,
            #[doc = "Number of heightfields."]
            nhfield,
            #[doc = "Number of data points in all heightfields."]
            nhfielddata,
            #[doc = "Number of textures."]
            ntex,
            #[doc = "Number of bytes in texture pixel data."]
            ntexdata,
            #[doc = "Number of materials."]
            nmat,
            #[doc = "Number of predefined geom pairs."]
            npair,
            #[doc = "Number of excluded body pairs."]
            nexclude,
            #[doc = "Number of equality constraints."]
            neq,
            #[doc = "Number of tendons."]
            ntendon,
            #[doc = "Number of non-zeros in sparse `ten_J` matrix."]
            nJten,
            #[doc = "Number of wrap objects in all tendon paths."]
            nwrap,
            #[doc = "Number of sensors."]
            nsensor,
            #[doc = "Number of numeric custom fields."]
            nnumeric,
            #[doc = "Number of `mjtNums` in all numeric fields."]
            nnumericdata,
            #[doc = "Number of text custom fields."]
            ntext,
            #[doc = "Number of `mjtBytes` in all text fields."]
            ntextdata,
            #[doc = "Number of tuple custom fields."]
            ntuple,
            #[doc = "Number of objects in all tuple fields."]
            ntupledata,
            #[doc = "Number of keyframes."]
            nkey,
            #[doc = "Number of mocap bodies."]
            nmocap,
            #[doc = "Number of plugin instances."]
            nplugin,
            #[doc = "Number of chars in all plugin config attributes."]
            npluginattr,
            #[doc = "Number of `mjtNums` in `body_user`."]
            nuser_body,
            #[doc = "Number of `mjtNums` in `jnt_user`."]
            nuser_jnt,
            #[doc = "Number of `mjtNums` in `geom_user`."]
            nuser_geom,
            #[doc = "Number of `mjtNums` in `site_user`."]
            nuser_site,
            #[doc = "Number of `mjtNums` in `cam_user`."]
            nuser_cam,
            #[doc = "Number of `mjtNums` in `tendon_user`."]
            nuser_tendon,
            #[doc = "Number of `mjtNums` in `actuator_user`."]
            nuser_actuator,
            #[doc = "Number of `mjtNums` in `sensor_user`."]
            nuser_sensor,
            #[doc = "Number of chars in all names."]
            nnames,
            #[doc = "Number of chars in all paths."]
            npaths,
            #[doc = "Number of `mjtNums` in plastic state vector."]
            nplastic,
        }
    };
}

/// Invoke `$mac!` with the 12 post-allocation `MJMODEL_SIZES_RUNTIME` fields.
#[macro_export]
macro_rules! mjmodel_sizes_runtime {
    ($mac:ident) => {
        $mac! {
            #[doc = "Number of non-zeros in sparse `actuator_moment` matrix."]
            nJmom,
            #[doc = "Number of bodies with nonzero gravcomp."]
            ngravcomp,
            #[doc = "Number of potential equality-constraint rows."]
            nemax,
            #[doc = "Number of available rows in constraint Jacobian (legacy)."]
            njmax,
            #[doc = "Number of potential contacts in contact list (legacy)."]
            nconmax,
            #[doc = "Maximum number of vertices in a mesh polygon."]
            npolygonmax,
            #[doc = "Maximum number of edges adjacent to a mesh vertex."]
            nmeshdegmax,
            #[doc = "Number of `mjtNums` reserved for the user."]
            nuserdata,
            #[doc = "Number of `mjtNums` in sensor data vector."]
            nsensordata,
            #[doc = "Number of `mjtNums` in plugin state vector."]
            npluginstate,
            #[doc = "Number of `mjtNums` in history buffer."]
            nhistory,
            #[doc = "Number of bytes in the `mjData` arena (inclusive of stack)."]
            narena,
        }
    };
}

/// Invoke `$mac!` with all 100 `MJMODEL_SIZES` fields in `.mjb` serialization order.
#[macro_export]
macro_rules! mjmodel_sizes {
    ($mac:ident) => {
        $mac! {
            #[doc = "Number of generalized coordinates = dim(qpos)."]
            nq,
            #[doc = "Number of degrees of freedom = dim(qvel)."]
            nv,
            #[doc = "Number of scalar controls = dim(ctrl)."]
            nu,
            #[doc = "Number of actuators."]
            nactuator,
            #[doc = "Number of force outputs, derived from transmission type."]
            nout,
            #[doc = "Number of activation states = dim(act)."]
            na,
            #[doc = "Number of bodies."]
            nbody,
            #[doc = "Number of total bounding volumes in all bodies."]
            nbvh,
            #[doc = "Number of static bounding volumes (aabb stored in `mjModel`)."]
            nbvhstatic,
            #[doc = "Number of dynamic bounding volumes (aabb stored in `mjData`)."]
            nbvhdynamic,
            #[doc = "Number of total octree cells in all meshes."]
            noct,
            #[doc = "Number of joints."]
            njnt,
            #[doc = "Number of kinematic trees under world body."]
            ntree,
            #[doc = "Number of non-zeros in sparse inertia matrix."]
            nM,
            #[doc = "Number of non-zeros in sparse body-dof matrix."]
            nB,
            #[doc = "Number of non-zeros in sparse reduced dof-dof matrix."]
            nC,
            #[doc = "Number of non-zeros in sparse dof-dof matrix."]
            nD,
            #[doc = "Number of geoms."]
            ngeom,
            #[doc = "Number of sites."]
            nsite,
            #[doc = "Number of cameras."]
            ncam,
            #[doc = "Number of lights."]
            nlight,
            #[doc = "Number of flexes."]
            nflex,
            #[doc = "Number of dofs in all flexes."]
            nflexnode,
            #[doc = "Number of vertices in all flexes."]
            nflexvert,
            #[doc = "Number of edges in all flexes."]
            nflexedge,
            #[doc = "Number of elements in all flexes."]
            nflexelem,
            #[doc = "Number of element vertex ids in all flexes."]
            nflexelemdata,
            #[doc = "Number of stiffness parameters in all flexes."]
            nflexstiffness,
            #[doc = "Number of bending parameters in all flexes."]
            nflexbending,
            #[doc = "Number of sparse metric factor ordering slots."]
            nefmCvert,
            #[doc = "Number of element edge ids in all flexes."]
            nflexelemedge,
            #[doc = "Number of shell fragment vertex ids in all flexes."]
            nflexshelldata,
            #[doc = "Number of finite cells/quads in interpolated flexes."]
            nflexcell,
            #[doc = "Number of cage-bound vertices in all shell flexes."]
            nflexcagevert,
            #[doc = "Number of vertices with texture coordinates."]
            nflextexcoord,
            #[doc = "Number of non-zeros in sparse flexedge Jacobian matrix."]
            nJfe,
            #[doc = "Number of meshes."]
            nmesh,
            #[doc = "Number of vertices in all meshes."]
            nmeshvert,
            #[doc = "Number of normals in all meshes."]
            nmeshnormal,
            #[doc = "Number of texcoords in all meshes."]
            nmeshtexcoord,
            #[doc = "Number of triangular faces in all meshes."]
            nmeshface,
            #[doc = "Number of ints in mesh auxiliary data."]
            nmeshgraph,
            #[doc = "Number of hull vertices in all meshes."]
            nmeshhullvert,
            #[doc = "Number of 4-wide hull edge blocks in all meshes."]
            nmeshhullblk,
            #[doc = "Number of polygons in all meshes."]
            nmeshpoly,
            #[doc = "Number of vertices in all polygons."]
            nmeshpolyvert,
            #[doc = "Number of polygons in vertex map."]
            nmeshpolymap,
            #[doc = "Number of skins."]
            nskin,
            #[doc = "Number of vertices in all skins."]
            nskinvert,
            #[doc = "Number of vertices with texcoords in all skins."]
            nskintexvert,
            #[doc = "Number of triangular faces in all skins."]
            nskinface,
            #[doc = "Number of bones in all skins."]
            nskinbone,
            #[doc = "Number of vertices in all skin bones."]
            nskinbonevert,
            #[doc = "Number of heightfields."]
            nhfield,
            #[doc = "Number of data points in all heightfields."]
            nhfielddata,
            #[doc = "Number of textures."]
            ntex,
            #[doc = "Number of bytes in texture pixel data."]
            ntexdata,
            #[doc = "Number of materials."]
            nmat,
            #[doc = "Number of predefined geom pairs."]
            npair,
            #[doc = "Number of excluded body pairs."]
            nexclude,
            #[doc = "Number of equality constraints."]
            neq,
            #[doc = "Number of tendons."]
            ntendon,
            #[doc = "Number of non-zeros in sparse `ten_J` matrix."]
            nJten,
            #[doc = "Number of wrap objects in all tendon paths."]
            nwrap,
            #[doc = "Number of sensors."]
            nsensor,
            #[doc = "Number of numeric custom fields."]
            nnumeric,
            #[doc = "Number of `mjtNums` in all numeric fields."]
            nnumericdata,
            #[doc = "Number of text custom fields."]
            ntext,
            #[doc = "Number of `mjtBytes` in all text fields."]
            ntextdata,
            #[doc = "Number of tuple custom fields."]
            ntuple,
            #[doc = "Number of objects in all tuple fields."]
            ntupledata,
            #[doc = "Number of keyframes."]
            nkey,
            #[doc = "Number of mocap bodies."]
            nmocap,
            #[doc = "Number of plugin instances."]
            nplugin,
            #[doc = "Number of chars in all plugin config attributes."]
            npluginattr,
            #[doc = "Number of `mjtNums` in `body_user`."]
            nuser_body,
            #[doc = "Number of `mjtNums` in `jnt_user`."]
            nuser_jnt,
            #[doc = "Number of `mjtNums` in `geom_user`."]
            nuser_geom,
            #[doc = "Number of `mjtNums` in `site_user`."]
            nuser_site,
            #[doc = "Number of `mjtNums` in `cam_user`."]
            nuser_cam,
            #[doc = "Number of `mjtNums` in `tendon_user`."]
            nuser_tendon,
            #[doc = "Number of `mjtNums` in `actuator_user`."]
            nuser_actuator,
            #[doc = "Number of `mjtNums` in `sensor_user`."]
            nuser_sensor,
            #[doc = "Number of chars in all names."]
            nnames,
            #[doc = "Number of chars in all paths."]
            npaths,
            #[doc = "Number of `mjtNums` in plastic state vector."]
            nplastic,
            #[doc = "Number of slots in the names hash map."]
            nnames_map,
            #[doc = "Number of non-zeros in sparse `actuator_moment` matrix."]
            nJmom,
            #[doc = "Number of bodies with nonzero gravcomp."]
            ngravcomp,
            #[doc = "Number of potential equality-constraint rows."]
            nemax,
            #[doc = "Number of available rows in constraint Jacobian (legacy)."]
            njmax,
            #[doc = "Number of potential contacts in contact list (legacy)."]
            nconmax,
            #[doc = "Maximum number of vertices in a mesh polygon."]
            npolygonmax,
            #[doc = "Maximum number of edges adjacent to a mesh vertex."]
            nmeshdegmax,
            #[doc = "Number of `mjtNums` reserved for the user."]
            nuserdata,
            #[doc = "Number of `mjtNums` in sensor data vector."]
            nsensordata,
            #[doc = "Number of `mjtNums` in plugin state vector."]
            npluginstate,
            #[doc = "Number of `mjtNums` in history buffer."]
            nhistory,
            #[doc = "Number of bytes in the `mjData` arena (inclusive of stack)."]
            narena,
            #[doc = "Number of bytes in buffer."]
            nbuffer,
        }
    };
}

/// Invoke `$mac!` with all 497 `MJMODEL_POINTERS` entries `(rust_ty, tag, field, row_field, col_expr)`.
#[macro_export]
macro_rules! mjmodel_pointers {
    ($mac:ident) => {
        $mac! {
            #[doc = "`qpos` values at default pose (nq x 1)."]
            (Real, real, qpos0, nq, (const 1)),
            #[doc = "Reference pose for springs (nq x 1)."]
            (Real, real, qpos_spring, nq, (const 1)),
            #[doc = "Id of body's parent (nbody x 1)."]
            (i32, i32, body_parentid, nbody, (const 1)),
            #[doc = "Ancestor that is direct child of world (nbody x 1)."]
            (i32, i32, body_rootid, nbody, (const 1)),
            #[doc = "Top dof-less ancestor; mocap: own root (nbody x 1)."]
            (i32, i32, body_weldid, nbody, (const 1)),
            #[doc = "Id of mocap data; -1: none (nbody x 1)."]
            (i32, i32, body_mocapid, nbody, (const 1)),
            #[doc = "Number of joints for this body (nbody x 1)."]
            (i32, i32, body_jntnum, nbody, (const 1)),
            #[doc = "Start addr of joints; -1: no joints (nbody x 1)."]
            (i32, i32, body_jntadr, nbody, (const 1)),
            #[doc = "Number of motion degrees of freedom (nbody x 1)."]
            (i32, i32, body_dofnum, nbody, (const 1)),
            #[doc = "Start addr of dofs; -1: no dofs (nbody x 1)."]
            (i32, i32, body_dofadr, nbody, (const 1)),
            #[doc = "Id of body's kinematic tree; -1: static (nbody x 1)."]
            (i32, i32, body_treeid, nbody, (const 1)),
            #[doc = "Number of geoms (nbody x 1)."]
            (i32, i32, body_geomnum, nbody, (const 1)),
            #[doc = "Start addr of geoms; -1: no geoms (nbody x 1)."]
            (i32, i32, body_geomadr, nbody, (const 1)),
            #[doc = "1: diag M; 2: diag M, sliders only (nbody x 1)."]
            (u8, u8, body_simple, nbody, (const 1)),
            #[doc = "Same frame as inertia (`mjtSameFrame`) (nbody x 1)."]
            (u8, u8, body_sameframe, nbody, (const 1)),
            #[doc = "Position offset rel. to parent body (nbody x 3)."]
            (Real, real, body_pos, nbody, (const 3)),
            #[doc = "Orientation offset rel. to parent body (nbody x 4)."]
            (Real, real, body_quat, nbody, (const 4)),
            #[doc = "Local position of center of mass (nbody x 3)."]
            (Real, real, body_ipos, nbody, (const 3)),
            #[doc = "Local orientation of inertia ellipsoid (nbody x 4)."]
            (Real, real, body_iquat, nbody, (const 4)),
            #[doc = "Mass (nbody x 1)."]
            (Real, real, body_mass, nbody, (const 1)),
            #[doc = "Mass of subtree starting at this body (nbody x 1)."]
            (Real, real, body_subtreemass, nbody, (const 1)),
            #[doc = "Diagonal inertia in ipos/iquat frame (nbody x 3)."]
            (Real, real, body_inertia, nbody, (const 3)),
            #[doc = "Mean inv inert in `qpos0` (trn, rot) (nbody x 2)."]
            (Real, real, body_invweight0, nbody, (const 2)),
            #[doc = "Antigravity force, units of body weight (nbody x 1)."]
            (Real, real, body_gravcomp, nbody, (const 1)),
            #[doc = "`MAX` over all geom margins+gaps (nbody x 1)."]
            (Real, real, body_margin, nbody, (const 1)),
            #[doc = "User data (nbody x `nuser_body`)."]
            (Real, real, body_user, nbody, (dyn nuser_body, 1)),
            #[doc = "Plugin instance id; -1: not in use (nbody x 1)."]
            (i32, i32, body_plugin, nbody, (const 1)),
            #[doc = "`OR` over all geom contypes (nbody x 1)."]
            (i32, i32, body_contype, nbody, (const 1)),
            #[doc = "`OR` over all geom conaffinities (nbody x 1)."]
            (i32, i32, body_conaffinity, nbody, (const 1)),
            #[doc = "Address of bvh root (nbody x 1)."]
            (i32, i32, body_bvhadr, nbody, (const 1)),
            #[doc = "Number of bounding volumes (nbody x 1)."]
            (i32, i32, body_bvhnum, nbody, (const 1)),
            #[doc = "Depth in the bounding volume hierarchy (nbvh x 1)."]
            (i32, i32, bvh_depth, nbvh, (const 1)),
            #[doc = "Left and right children in tree (nbvh x 2)."]
            (i32, i32, bvh_child, nbvh, (const 2)),
            #[doc = "Geom or elem id of node; -1: non-leaf (nbvh x 1)."]
            (i32, i32, bvh_nodeid, nbvh, (const 1)),
            #[doc = "Local bounding box (center, size) (nbvhstatic x 6)."]
            (Real, real, bvh_aabb, nbvhstatic, (const 6)),
            #[doc = "Depth in the octree (noct x 1)."]
            (i32, i32, oct_depth, noct, (const 1)),
            #[doc = "Children of octree node (noct x 8)."]
            (i32, i32, oct_child, noct, (const 8)),
            #[doc = "Octree node bounding box (center, size) (noct x 6)."]
            (Real, real, oct_aabb, noct, (const 6)),
            #[doc = "Octree interpolation coefficients (noct x 8)."]
            (Real, real, oct_coeff, noct, (const 8)),
            #[doc = "Type of joint (`mjtJoint`) (njnt x 1)."]
            (i32, i32, jnt_type, njnt, (const 1)),
            #[doc = "Start addr in 'qpos' for joint's data (njnt x 1)."]
            (i32, i32, jnt_qposadr, njnt, (const 1)),
            #[doc = "Start addr in 'qvel' for joint's data (njnt x 1)."]
            (i32, i32, jnt_dofadr, njnt, (const 1)),
            #[doc = "Id of joint's body (njnt x 1)."]
            (i32, i32, jnt_bodyid, njnt, (const 1)),
            #[doc = "Actuator contributing damping / armature (njnt x 1)."]
            (i32, i32, jnt_actuatorid, njnt, (const 1)),
            #[doc = "Group for visibility (njnt x 1)."]
            (i32, i32, jnt_group, njnt, (const 1)),
            #[doc = "Start addr in plastic state (-1: none) (njnt x 1)."]
            (i32, i32, jnt_plasticadr, njnt, (const 1)),
            #[doc = "Does joint have limits (njnt x 1)."]
            (bool, bool, jnt_limited, njnt, (const 1)),
            #[doc = "Does joint have actuator force limits (njnt x 1)."]
            (bool, bool, jnt_actfrclimited, njnt, (const 1)),
            #[doc = "Is gravcomp force applied via actuators (njnt x 1)."]
            (bool, bool, jnt_actgravcomp, njnt, (const 1)),
            #[doc = "Constraint solver reference: limit (njnt x `mjNREF`)."]
            (Real, real, jnt_solref, njnt, (const $crate::scalar::MJ_NREF)),
            #[doc = "Constraint solver impedance: limit (njnt x `mjNIMP`)."]
            (Real, real, jnt_solimp, njnt, (const $crate::scalar::MJ_NIMP)),
            #[doc = "Local anchor position (njnt x 3)."]
            (Real, real, jnt_pos, njnt, (const 3)),
            #[doc = "Local joint axis (njnt x 3)."]
            (Real, real, jnt_axis, njnt, (const 3)),
            #[doc = "Linear stiffness coefficient (njnt x 1)."]
            (Real, real, jnt_stiffness, njnt, (const 1)),
            #[doc = "High-order stiffness coefficients (njnt x `mjNPOLY`)."]
            (Real, real, jnt_stiffnesspoly, njnt, (const $crate::scalar::MJ_NPOLY)),
            #[doc = "Plastic yield threshold (njnt x 1)."]
            (Real, real, jnt_springyield, njnt, (const 1)),
            #[doc = "Joint limits (njnt x 2)."]
            (Real, real, jnt_range, njnt, (const 2)),
            #[doc = "Range of total actuator force (njnt x 2)."]
            (Real, real, jnt_actfrcrange, njnt, (const 2)),
            #[doc = "Min distance for limit detection (njnt x 1)."]
            (Real, real, jnt_margin, njnt, (const 1)),
            #[doc = "User data (njnt x `nuser_jnt`)."]
            (Real, real, jnt_user, njnt, (dyn nuser_jnt, 1)),
            #[doc = "Id of dof's body (nv x 1)."]
            (i32, i32, dof_bodyid, nv, (const 1)),
            #[doc = "Id of dof's joint (nv x 1)."]
            (i32, i32, dof_jntid, nv, (const 1)),
            #[doc = "Id of dof's parent; -1: none (nv x 1)."]
            (i32, i32, dof_parentid, nv, (const 1)),
            #[doc = "Id of dof's kinematic tree (nv x 1)."]
            (i32, i32, dof_treeid, nv, (const 1)),
            #[doc = "Dof address in M-diagonal (nv x 1)."]
            (i32, i32, dof_Madr, nv, (const 1)),
            #[doc = "Number of consecutive simple dofs (nv x 1)."]
            (i32, i32, dof_simplenum, nv, (const 1)),
            #[doc = "Constraint solver reference:frictionloss (nv x `mjNREF`)."]
            (Real, real, dof_solref, nv, (const $crate::scalar::MJ_NREF)),
            #[doc = "Constraint solver impedance:frictionloss (nv x `mjNIMP`)."]
            (Real, real, dof_solimp, nv, (const $crate::scalar::MJ_NIMP)),
            #[doc = "Dof friction loss (nv x 1)."]
            (Real, real, dof_frictionloss, nv, (const 1)),
            #[doc = "Dof armature inertia/mass (nv x 1)."]
            (Real, real, dof_armature, nv, (const 1)),
            #[doc = "Linear damping coefficient (nv x 1)."]
            (Real, real, dof_damping, nv, (const 1)),
            #[doc = "High-order damping coefficients (nv x `mjNPOLY`)."]
            (Real, real, dof_dampingpoly, nv, (const $crate::scalar::MJ_NPOLY)),
            #[doc = "Diag. inverse inertia in `qpos0` (nv x 1)."]
            (Real, real, dof_invweight0, nv, (const 1)),
            #[doc = "Diag. inertia in `qpos0` (nv x 1)."]
            (Real, real, dof_M0, nv, (const 1)),
            #[doc = "Linear: 1; angular: approx. length scale (nv x 1)."]
            (Real, real, dof_length, nv, (const 1)),
            #[doc = "Start addr of bodies (ntree x 1)."]
            (i32, i32, tree_bodyadr, ntree, (const 1)),
            #[doc = "Number of bodies in tree (ntree x 1)."]
            (i32, i32, tree_bodynum, ntree, (const 1)),
            #[doc = "Start addr of dofs (ntree x 1)."]
            (i32, i32, tree_dofadr, ntree, (const 1)),
            #[doc = "Number of dofs in tree (ntree x 1)."]
            (i32, i32, tree_dofnum, ntree, (const 1)),
            #[doc = "Sleep policy (`mjtSleepPolicy`) (ntree x 1)."]
            (i32, i32, tree_sleep_policy, ntree, (const 1)),
            #[doc = "Geometric type (`mjtGeom`) (ngeom x 1)."]
            (i32, i32, geom_type, ngeom, (const 1)),
            #[doc = "Geom contact type (ngeom x 1)."]
            (i32, i32, geom_contype, ngeom, (const 1)),
            #[doc = "Geom contact affinity (ngeom x 1)."]
            (i32, i32, geom_conaffinity, ngeom, (const 1)),
            #[doc = "Contact dimensionality (1, 3, 4, 6) (ngeom x 1)."]
            (i32, i32, geom_condim, ngeom, (const 1)),
            #[doc = "Id of geom's body (ngeom x 1)."]
            (i32, i32, geom_bodyid, ngeom, (const 1)),
            #[doc = "Id of geom's mesh/hfield; -1: none (ngeom x 1)."]
            (i32, i32, geom_dataid, ngeom, (const 1)),
            #[doc = "Material id for rendering; -1: none (ngeom x 1)."]
            (i32, i32, geom_matid, ngeom, (const 1)),
            #[doc = "Group for visibility (ngeom x 1)."]
            (i32, i32, geom_group, ngeom, (const 1)),
            #[doc = "Geom contact priority (ngeom x 1)."]
            (i32, i32, geom_priority, ngeom, (const 1)),
            #[doc = "Plugin instance id; -1: not in use (ngeom x 1)."]
            (i32, i32, geom_plugin, ngeom, (const 1)),
            #[doc = "Same frame as body (`mjtSameFrame`) (ngeom x 1)."]
            (u8, u8, geom_sameframe, ngeom, (const 1)),
            #[doc = "Does geom cast shadows (ngeom x 1)."]
            (bool, bool, geom_castshadow, ngeom, (const 1)),
            #[doc = "Constraint solver reference: contact (ngeom x `mjNREF`)."]
            (Real, real, geom_solref, ngeom, (const $crate::scalar::MJ_NREF)),
            #[doc = "Constraint solver impedance: contact (ngeom x `mjNIMP`)."]
            (Real, real, geom_solimp, ngeom, (const $crate::scalar::MJ_NIMP)),
            #[doc = "Geom-specific size parameters (ngeom x 3)."]
            (Real, real, geom_size, ngeom, (const 3)),
            #[doc = "Bounding box, (center, size) (ngeom x 6)."]
            (Real, real, geom_aabb, ngeom, (const 6)),
            #[doc = "Radius of bounding sphere (ngeom x 1)."]
            (Real, real, geom_rbound, ngeom, (const 1)),
            #[doc = "Local position offset rel. to body (ngeom x 3)."]
            (Real, real, geom_pos, ngeom, (const 3)),
            #[doc = "Local orientation offset rel. to body (ngeom x 4)."]
            (Real, real, geom_quat, ngeom, (const 4)),
            #[doc = "Friction for (slide, spin, roll) (ngeom x 3)."]
            (Real, real, geom_friction, ngeom, (const 3)),
            #[doc = "Geometric inflation for contact (ngeom x 1)."]
            (Real, real, geom_margin, ngeom, (const 1)),
            #[doc = "Additional contact detection buffer (ngeom x 1)."]
            (Real, real, geom_gap, ngeom, (const 1)),
            #[doc = "Surface velocity in local frame: lin,ang (ngeom x 6)."]
            (Real, real, geom_surfacevel, ngeom, (const 6)),
            #[doc = "Adhesive force of contacts (ngeom x 1)."]
            (Real, real, geom_adhesion, ngeom, (const 1)),
            #[doc = "Fluid interaction parameters (ngeom x `mjNFLUID`)."]
            (Real, real, geom_fluid, ngeom, (const $crate::scalar::MJ_NFLUID)),
            #[doc = "User data (ngeom x `nuser_geom`)."]
            (Real, real, geom_user, ngeom, (dyn nuser_geom, 1)),
            #[doc = "Rgba when material is omitted (ngeom x 4)."]
            (f32, f32, geom_rgba, ngeom, (const 4)),
            #[doc = "Geom type for rendering (`mjtGeom`) (nsite x 1)."]
            (i32, i32, site_type, nsite, (const 1)),
            #[doc = "Id of site's body (nsite x 1)."]
            (i32, i32, site_bodyid, nsite, (const 1)),
            #[doc = "Id of site's mesh; -1: none (nsite x 1)."]
            (i32, i32, site_dataid, nsite, (const 1)),
            #[doc = "Material id for rendering; -1: none (nsite x 1)."]
            (i32, i32, site_matid, nsite, (const 1)),
            #[doc = "Group for visibility (nsite x 1)."]
            (i32, i32, site_group, nsite, (const 1)),
            #[doc = "Same frame as body (`mjtSameFrame`) (nsite x 1)."]
            (u8, u8, site_sameframe, nsite, (const 1)),
            #[doc = "Geom size for rendering (nsite x 3)."]
            (Real, real, site_size, nsite, (const 3)),
            #[doc = "Local position offset rel. to body (nsite x 3)."]
            (Real, real, site_pos, nsite, (const 3)),
            #[doc = "Local orientation offset rel. to body (nsite x 4)."]
            (Real, real, site_quat, nsite, (const 4)),
            #[doc = "User data (nsite x `nuser_site`)."]
            (Real, real, site_user, nsite, (dyn nuser_site, 1)),
            #[doc = "Rgba when material is omitted (nsite x 4)."]
            (f32, f32, site_rgba, nsite, (const 4)),
            #[doc = "Camera tracking mode (`mjtCamLight`) (ncam x 1)."]
            (i32, i32, cam_mode, ncam, (const 1)),
            #[doc = "Id of camera's body (ncam x 1)."]
            (i32, i32, cam_bodyid, ncam, (const 1)),
            #[doc = "Id of targeted body; -1: none (ncam x 1)."]
            (i32, i32, cam_targetbodyid, ncam, (const 1)),
            #[doc = "Position rel. to body frame (ncam x 3)."]
            (Real, real, cam_pos, ncam, (const 3)),
            #[doc = "Orientation rel. to body frame (ncam x 4)."]
            (Real, real, cam_quat, ncam, (const 4)),
            #[doc = "Global position rel. to sub-com in `qpos0` (ncam x 3)."]
            (Real, real, cam_poscom0, ncam, (const 3)),
            #[doc = "Global position rel. to body in `qpos0` (ncam x 3)."]
            (Real, real, cam_pos0, ncam, (const 3)),
            #[doc = "Global orientation in `qpos0` (ncam x 9)."]
            (Real, real, cam_mat0, ncam, (const 9)),
            #[doc = "Projection type (`mjtProjection`) (ncam x 1)."]
            (i32, i32, cam_projection, ncam, (const 1)),
            #[doc = "Y field-of-view (ortho ? len : deg) (ncam x 1)."]
            (Real, real, cam_fovy, ncam, (const 1)),
            #[doc = "Inter-pupillary distance (ncam x 1)."]
            (Real, real, cam_ipd, ncam, (const 1)),
            #[doc = "Resolution: pixels [width, height] (ncam x 2)."]
            (i32, i32, cam_resolution, ncam, (const 2)),
            #[doc = "Output types (`mjtCamOutBit`) (ncam x 1)."]
            (i32, i32, cam_output, ncam, (const 1)),
            #[doc = "Sensor size: length [width, height] (ncam x 2)."]
            (f32, f32, cam_sensorsize, ncam, (const 2)),
            #[doc = "[focal length; principal point] (ncam x 4)."]
            (f32, f32, cam_intrinsic, ncam, (const 4)),
            #[doc = "Lens distortion coefficients (ncam x `mjNDISTCOEF`)."]
            (f32, f32, cam_distortion, ncam, (const $crate::scalar::MJ_NDISTCOEF)),
            #[doc = "User data (ncam x `nuser_cam`)."]
            (Real, real, cam_user, ncam, (dyn nuser_cam, 1)),
            #[doc = "Light tracking mode (`mjtCamLight`) (nlight x 1)."]
            (i32, i32, light_mode, nlight, (const 1)),
            #[doc = "Id of light's body (nlight x 1)."]
            (i32, i32, light_bodyid, nlight, (const 1)),
            #[doc = "Id of targeted body; -1: none (nlight x 1)."]
            (i32, i32, light_targetbodyid, nlight, (const 1)),
            #[doc = "Spot, directional, etc. (`mjtLightType`) (nlight x 1)."]
            (i32, i32, light_type, nlight, (const 1)),
            #[doc = "Texture id for image lights (nlight x 1)."]
            (i32, i32, light_texid, nlight, (const 1)),
            #[doc = "Does light cast shadows (nlight x 1)."]
            (bool, bool, light_castshadow, nlight, (const 1)),
            #[doc = "Light radius for soft shadows (nlight x 1)."]
            (f32, f32, light_bulbradius, nlight, (const 1)),
            #[doc = "Intensity, in candela (nlight x 1)."]
            (f32, f32, light_intensity, nlight, (const 1)),
            #[doc = "Range of effectiveness (nlight x 1)."]
            (f32, f32, light_range, nlight, (const 1)),
            #[doc = "Is light on (nlight x 1)."]
            (bool, bool, light_active, nlight, (const 1)),
            #[doc = "Position rel. to body frame (nlight x 3)."]
            (Real, real, light_pos, nlight, (const 3)),
            #[doc = "Direction rel. to body frame (nlight x 3)."]
            (Real, real, light_dir, nlight, (const 3)),
            #[doc = "Global position rel. to sub-com in `qpos0` (nlight x 3)."]
            (Real, real, light_poscom0, nlight, (const 3)),
            #[doc = "Global position rel. to body in `qpos0` (nlight x 3)."]
            (Real, real, light_pos0, nlight, (const 3)),
            #[doc = "Global direction in `qpos0` (nlight x 3)."]
            (Real, real, light_dir0, nlight, (const 3)),
            #[doc = "`OpenGL` attenuation (quadratic model) (nlight x 3)."]
            (f32, f32, light_attenuation, nlight, (const 3)),
            #[doc = "`OpenGL` cutoff (nlight x 1)."]
            (f32, f32, light_cutoff, nlight, (const 1)),
            #[doc = "Spotlight edge softness (nlight x 1)."]
            (f32, f32, light_softness, nlight, (const 1)),
            #[doc = "`OpenGL` exponent (nlight x 1)."]
            (f32, f32, light_exponent, nlight, (const 1)),
            #[doc = "Ambient rgb (alpha=1) (nlight x 3)."]
            (f32, f32, light_ambient, nlight, (const 3)),
            #[doc = "Diffuse rgb (alpha=1) (nlight x 3)."]
            (f32, f32, light_diffuse, nlight, (const 3)),
            #[doc = "Specular rgb (alpha=1) (nlight x 3)."]
            (f32, f32, light_specular, nlight, (const 3)),
            #[doc = "Flex contact type (nflex x 1)."]
            (i32, i32, flex_contype, nflex, (const 1)),
            #[doc = "Flex contact affinity (nflex x 1)."]
            (i32, i32, flex_conaffinity, nflex, (const 1)),
            #[doc = "Contact dimensionality (1, 3, 4, 6) (nflex x 1)."]
            (i32, i32, flex_condim, nflex, (const 1)),
            #[doc = "Flex contact priority (nflex x 1)."]
            (i32, i32, flex_priority, nflex, (const 1)),
            #[doc = "Constraint solver reference: contact (nflex x `mjNREF`)."]
            (Real, real, flex_solref, nflex, (const $crate::scalar::MJ_NREF)),
            #[doc = "Constraint solver impedance: contact (nflex x `mjNIMP`)."]
            (Real, real, flex_solimp, nflex, (const $crate::scalar::MJ_NIMP)),
            #[doc = "Friction for (slide, spin, roll) (nflex x 3)."]
            (Real, real, flex_friction, nflex, (const 3)),
            #[doc = "Geometric inflation for contact (nflex x 1)."]
            (Real, real, flex_margin, nflex, (const 1)),
            #[doc = "Additional contact detection buffer (nflex x 1)."]
            (Real, real, flex_gap, nflex, (const 1)),
            #[doc = "Self collision mode (`mjtFlexSelf`) (nflex x 1)."]
            (i32, i32, flex_selfcollide, nflex, (const 1)),
            #[doc = "Number of active element layers, `3D` only (nflex x 1)."]
            (i32, i32, flex_activelayers, nflex, (const 1)),
            #[doc = "Passive collisions enabled (nflex x 1)."]
            (i32, i32, flex_passive, nflex, (const 1)),
            #[doc = "Peak adhesive stress (N/m^2) (nflex x 1)."]
            (Real, real, flex_adhesion, nflex, (const 1)),
            #[doc = "Adhesive side: 0:both, 1:+n, 2:-n (nflex x 1)."]
            (i32, i32, flex_adhesionside, nflex, (const 1)),
            #[doc = "1: lines, 2: triangles, 3: tetrahedra (nflex x 1)."]
            (i32, i32, flex_dim, nflex, (const 1)),
            #[doc = "Material id for rendering (nflexelem x 1)."]
            (i32, i32, flex_matid, nflexelem, (const 1)),
            #[doc = "Group for visibility (nflex x 1)."]
            (i32, i32, flex_group, nflex, (const 1)),
            #[doc = "Interp (0: vertex, >0: vol, <0: shell) (nflex x 1)."]
            (i32, i32, flex_interp, nflex, (const 1)),
            #[doc = "Finite cell num per dimension (nflex x 3)."]
            (i32, i32, flex_cellnum, nflex, (const 3)),
            #[doc = "First cell/quad address; -1: not interp (nflex x 1)."]
            (i32, i32, flex_celladr, nflex, (const 1)),
            #[doc = "First cage-bound vert address; -1: none (nflex x 1)."]
            (i32, i32, flex_cagevertadr, nflex, (const 1)),
            #[doc = "First node address (nflex x 1)."]
            (i32, i32, flex_nodeadr, nflex, (const 1)),
            #[doc = "Number of nodes (nflex x 1)."]
            (i32, i32, flex_nodenum, nflex, (const 1)),
            #[doc = "First vertex address (nflex x 1)."]
            (i32, i32, flex_vertadr, nflex, (const 1)),
            #[doc = "Number of vertices (nflex x 1)."]
            (i32, i32, flex_vertnum, nflex, (const 1)),
            #[doc = "First edge address (nflex x 1)."]
            (i32, i32, flex_edgeadr, nflex, (const 1)),
            #[doc = "Number of edges (nflex x 1)."]
            (i32, i32, flex_edgenum, nflex, (const 1)),
            #[doc = "First element address (nflex x 1)."]
            (i32, i32, flex_elemadr, nflex, (const 1)),
            #[doc = "Number of elements (nflex x 1)."]
            (i32, i32, flex_elemnum, nflex, (const 1)),
            #[doc = "First element vertex id address (nflex x 1)."]
            (i32, i32, flex_elemdataadr, nflex, (const 1)),
            #[doc = "Stiffness matrix address (nflex x 1)."]
            (i32, i32, flex_stiffnessadr, nflex, (const 1)),
            #[doc = "First element edge id address (nflex x 1)."]
            (i32, i32, flex_elemedgeadr, nflex, (const 1)),
            #[doc = "First bending data address (nflex x 1)."]
            (i32, i32, flex_bendingadr, nflex, (const 1)),
            #[doc = "Plastic state address; -1: elastic (nflex x 1)."]
            (i32, i32, flex_plasticadr, nflex, (const 1)),
            #[doc = "Plastic state bits; 1: bend, 2: stretch (nflex x 1)."]
            (i32, i32, flex_plasticmode, nflex, (const 1)),
            #[doc = "Number of shells (nflex x 1)."]
            (i32, i32, flex_shellnum, nflex, (const 1)),
            #[doc = "First shell data address (nflex x 1)."]
            (i32, i32, flex_shelldataadr, nflex, (const 1)),
            #[doc = "Address in `flex_texcoord`; -1: none (nflex x 1)."]
            (i32, i32, flex_texcoordadr, nflex, (const 1)),
            #[doc = "Node body ids (nflexnode x 1)."]
            (i32, i32, flex_nodebodyid, nflexnode, (const 1)),
            #[doc = "Vertex body ids (nflexvert x 1)."]
            (i32, i32, flex_vertbodyid, nflexvert, (const 1)),
            #[doc = "Finite cell index for vertex; -1: none (nflexvert x 1)."]
            (i32, i32, flex_vertcell, nflexvert, (const 1)),
            #[doc = "Is finite cell empty (pruned) (nflexcell x 1)."]
            (bool, bool, flex_cellempty, nflexcell, (const 1)),
            #[doc = "Shell quad diagonal split (0:0-2, 1:1-3) (nflexcell x 1)."]
            (bool, bool, flex_cagediag, nflexcell, (const 1)),
            #[doc = "4 local cage node ids per bound vertex (nflexcagevert x 4)."]
            (i32, i32, flex_vertnode, nflexcagevert, (const 4)),
            #[doc = "4 linear cage weights per bound vertex (nflexcagevert x 4)."]
            (Real, real, flex_vertweight, nflexcagevert, (const 4)),
            #[doc = "Edge vertex ids (2 per edge) (nflexedge x 2)."]
            (i32, i32, flex_edge, nflexedge, (const 2)),
            #[doc = "Adjacent vertex ids (dim=2 only) (nflexedge x 2)."]
            (i32, i32, flex_edgeflap, nflexedge, (const 2)),
            #[doc = "Element vertex ids (dim+1 per elem) (nflexelemdata x 1)."]
            (i32, i32, flex_elem, nflexelemdata, (const 1)),
            #[doc = "Element texture coordinates (dim+1) (nflexelemdata x 1)."]
            (i32, i32, flex_elemtexcoord, nflexelemdata, (const 1)),
            #[doc = "Element edge ids (nflexelemedge x 1)."]
            (i32, i32, flex_elemedge, nflexelemedge, (const 1)),
            #[doc = "Element distance from surface, `3D` only (nflexelem x 1)."]
            (i32, i32, flex_elemlayer, nflexelem, (const 1)),
            #[doc = "Shell fragment vertex ids (dim per frag) (nflexshelldata x 1)."]
            (i32, i32, flex_shell, nflexshelldata, (const 1)),
            #[doc = "Vertex positions in local body frames (nflexvert x 3)."]
            (Real, real, flex_vert, nflexvert, (const 3)),
            #[doc = "Vertex positions in `qpos0` on [0, 1]^d (nflexvert x 3)."]
            (Real, real, flex_vert0, nflexvert, (const 3)),
            #[doc = "Node positions in local body frames (nflexnode x 3)."]
            (Real, real, flex_node, nflexnode, (const 3)),
            #[doc = "Cartesian node positions in `qpos0` (nflexnode x 3)."]
            (Real, real, flex_node0, nflexnode, (const 3)),
            #[doc = "Edge lengths in `qpos0` (nflexedge x 1)."]
            (Real, real, flexedge_length0, nflexedge, (const 1)),
            #[doc = "Edge inv. weight in `qpos0` (nflexedge x 1)."]
            (Real, real, flexedge_invweight0, nflexedge, (const 1)),
            #[doc = "Vertex contact quadrature weights (nflexvert x 1)."]
            (Real, real, flexvert_weight0, nflexvert, (const 1)),
            #[doc = "Element contact quadrature weights (nflexelem x 1)."]
            (Real, real, flexelem_weight0, nflexelem, (const 1)),
            #[doc = "Radius around primitive element (nflex x 1)."]
            (Real, real, flex_radius, nflex, (const 1)),
            #[doc = "Vertex bounding box half sizes in `qpos0` (nflex x 3)."]
            (Real, real, flex_size, nflex, (const 3)),
            #[doc = "Finite element stiffness matrix (nflexstiffness x 1)."]
            (Real, real, flex_stiffness, nflexstiffness, (const 1)),
            #[doc = "Bending stiffness (nflexbending x 1)."]
            (Real, real, flex_bending, nflexbending, (const 1)),
            #[doc = "Sparse factor order: vertex dof or -1 (`nefmCvert` x 1)."]
            (i32, i32, efmC_perm, nefmCvert, (const 1)),
            #[doc = "Rayleigh's damping coefficient (nflex x 1)."]
            (Real, real, flex_damping, nflex, (const 1)),
            #[doc = "Yield strain (stretch, bend); 0: elastic (nflex x 2)."]
            (Real, real, flex_yield, nflex, (const 2)),
            #[doc = "Edge stiffness (nflex x 1)."]
            (Real, real, flex_edgestiffness, nflex, (const 1)),
            #[doc = "Edge damping (nflex x 1)."]
            (Real, real, flex_edgedamping, nflex, (const 1)),
            #[doc = "0:none, 1:edges, 3:strain (nflex x 1)."]
            (i32, i32, flex_edgeequality, nflex, (const 1)),
            #[doc = "Are all vertices in the same body (nflex x 1)."]
            (bool, bool, flex_rigid, nflex, (const 1)),
            #[doc = "Are both edge vertices in same body (nflexedge x 1)."]
            (bool, bool, flexedge_rigid, nflexedge, (const 1)),
            #[doc = "Are all vertex coordinates (0,0,0) (nflex x 1)."]
            (bool, bool, flex_centered, nflex, (const 1)),
            #[doc = "Render flex skin with flat shading (nflex x 1)."]
            (bool, bool, flex_flatskin, nflex, (const 1)),
            #[doc = "Address of bvh root; -1: no bvh (nflex x 1)."]
            (i32, i32, flex_bvhadr, nflex, (const 1)),
            #[doc = "Number of bounding volumes (nflex x 1)."]
            (i32, i32, flex_bvhnum, nflex, (const 1)),
            #[doc = "Number of non-zeros in Jacobian row (nflexedge x 1)."]
            (i32, i32, flexedge_J_rownnz, nflexedge, (const 1)),
            #[doc = "Row start address in colind array (nflexedge x 1)."]
            (i32, i32, flexedge_J_rowadr, nflexedge, (const 1)),
            #[doc = "Column indices in sparse Jacobian (`nJfe` x 1)."]
            (i32, i32, flexedge_J_colind, nJfe, (const 1)),
            #[doc = "Rgba when material is omitted (nflex x 4)."]
            (f32, f32, flex_rgba, nflex, (const 4)),
            #[doc = "Vertex texture coordinates (nflextexcoord x 2)."]
            (f32, f32, flex_texcoord, nflextexcoord, (const 2)),
            #[doc = "First vertex address (nmesh x 1)."]
            (i32, i32, mesh_vertadr, nmesh, (const 1)),
            #[doc = "Number of vertices (nmesh x 1)."]
            (i32, i32, mesh_vertnum, nmesh, (const 1)),
            #[doc = "First face address (nmesh x 1)."]
            (i32, i32, mesh_faceadr, nmesh, (const 1)),
            #[doc = "Number of faces (nmesh x 1)."]
            (i32, i32, mesh_facenum, nmesh, (const 1)),
            #[doc = "Address of bvh root (nmesh x 1)."]
            (i32, i32, mesh_bvhadr, nmesh, (const 1)),
            #[doc = "Number of bvh (nmesh x 1)."]
            (i32, i32, mesh_bvhnum, nmesh, (const 1)),
            #[doc = "Address of octree root (nmesh x 1)."]
            (i32, i32, mesh_octadr, nmesh, (const 1)),
            #[doc = "Number of octree nodes (nmesh x 1)."]
            (i32, i32, mesh_octnum, nmesh, (const 1)),
            #[doc = "First normal address (nmesh x 1)."]
            (i32, i32, mesh_normaladr, nmesh, (const 1)),
            #[doc = "Number of normals (nmesh x 1)."]
            (i32, i32, mesh_normalnum, nmesh, (const 1)),
            #[doc = "Texcoord data address; -1: no texcoord (nmesh x 1)."]
            (i32, i32, mesh_texcoordadr, nmesh, (const 1)),
            #[doc = "Number of texcoord (nmesh x 1)."]
            (i32, i32, mesh_texcoordnum, nmesh, (const 1)),
            #[doc = "Graph data address; -1: no graph (nmesh x 1)."]
            (i32, i32, mesh_graphadr, nmesh, (const 1)),
            #[doc = "Hull vertex address; -1: no hull blocks (nmesh x 1)."]
            (i32, i32, mesh_hullvertadr, nmesh, (const 1)),
            #[doc = "Extremum vertices in 3x3x3 directions (nmesh x 27)."]
            (i32, i32, mesh_extrema, nmesh, (const 27)),
            #[doc = "Vertex positions for all meshes (nmeshvert x 3)."]
            (f32, f32, mesh_vert, nmeshvert, (const 3)),
            #[doc = "Normals for all meshes (nmeshnormal x 3)."]
            (f32, f32, mesh_normal, nmeshnormal, (const 3)),
            #[doc = "Vertex texcoords for all meshes (nmeshtexcoord x 2)."]
            (f32, f32, mesh_texcoord, nmeshtexcoord, (const 2)),
            #[doc = "Vertex face data (nmeshface x 3)."]
            (i32, i32, mesh_face, nmeshface, (const 3)),
            #[doc = "Normal face data (nmeshface x 3)."]
            (i32, i32, mesh_facenormal, nmeshface, (const 3)),
            #[doc = "Texture face data (nmeshface x 3)."]
            (i32, i32, mesh_facetexcoord, nmeshface, (const 3)),
            #[doc = "Convex graph data (nmeshgraph x 1)."]
            (i32, i32, mesh_graph, nmeshgraph, (const 1)),
            #[doc = "Hull vertex block [start, end) (nmeshhullvert x 2)."]
            (i32, i32, mesh_hullblk, nmeshhullvert, (const 2)),
            #[doc = "4-wide `SoA` neighbor coords (x4,y4,z4) (nmeshhullblk x 12)."]
            (f32, f32, mesh_hulledge_vert, nmeshhullblk, (const 12)),
            #[doc = "4-wide neighbor local ids (nmeshhullblk x 4)."]
            (i32, i32, mesh_hulledge_id, nmeshhullblk, (const 4)),
            #[doc = "Scaling applied to asset vertices (nmesh x 3)."]
            (Real, real, mesh_scale, nmesh, (const 3)),
            #[doc = "Translation applied to asset vertices (nmesh x 3)."]
            (Real, real, mesh_pos, nmesh, (const 3)),
            #[doc = "Rotation applied to asset vertices (nmesh x 4)."]
            (Real, real, mesh_quat, nmesh, (const 4)),
            #[doc = "Address of asset path for mesh; -1: none (nmesh x 1)."]
            (i32, i32, mesh_pathadr, nmesh, (const 1)),
            #[doc = "Number of polygons per mesh (nmesh x 1)."]
            (i32, i32, mesh_polynum, nmesh, (const 1)),
            #[doc = "First polygon address per mesh (nmesh x 1)."]
            (i32, i32, mesh_polyadr, nmesh, (const 1)),
            #[doc = "All polygon normals (nmeshpoly x 3)."]
            (Real, real, mesh_polynormal, nmeshpoly, (const 3)),
            #[doc = "Polygon vertex start address (nmeshpoly x 1)."]
            (i32, i32, mesh_polyvertadr, nmeshpoly, (const 1)),
            #[doc = "Number of vertices per polygon (nmeshpoly x 1)."]
            (i32, i32, mesh_polyvertnum, nmeshpoly, (const 1)),
            #[doc = "All polygon vertices (nmeshpolyvert x 1)."]
            (i32, i32, mesh_polyvert, nmeshpolyvert, (const 1)),
            #[doc = "First polygon address per vertex (nmeshvert x 1)."]
            (i32, i32, mesh_polymapadr, nmeshvert, (const 1)),
            #[doc = "Number of polygons per vertex (nmeshvert x 1)."]
            (i32, i32, mesh_polymapnum, nmeshvert, (const 1)),
            #[doc = "Vertex to polygon map (nmeshpolymap x 1)."]
            (i32, i32, mesh_polymap, nmeshpolymap, (const 1)),
            #[doc = "Skin material id; -1: none (nskin x 1)."]
            (i32, i32, skin_matid, nskin, (const 1)),
            #[doc = "Group for visibility (nskin x 1)."]
            (i32, i32, skin_group, nskin, (const 1)),
            #[doc = "Skin rgba (nskin x 4)."]
            (f32, f32, skin_rgba, nskin, (const 4)),
            #[doc = "Inflate skin in normal direction (nskin x 1)."]
            (f32, f32, skin_inflate, nskin, (const 1)),
            #[doc = "First vertex address (nskin x 1)."]
            (i32, i32, skin_vertadr, nskin, (const 1)),
            #[doc = "Number of vertices (nskin x 1)."]
            (i32, i32, skin_vertnum, nskin, (const 1)),
            #[doc = "Texcoord data address; -1: no texcoord (nskin x 1)."]
            (i32, i32, skin_texcoordadr, nskin, (const 1)),
            #[doc = "First face address (nskin x 1)."]
            (i32, i32, skin_faceadr, nskin, (const 1)),
            #[doc = "Number of faces (nskin x 1)."]
            (i32, i32, skin_facenum, nskin, (const 1)),
            #[doc = "First bone in skin (nskin x 1)."]
            (i32, i32, skin_boneadr, nskin, (const 1)),
            #[doc = "Number of bones in skin (nskin x 1)."]
            (i32, i32, skin_bonenum, nskin, (const 1)),
            #[doc = "Vertex positions for all skin meshes (nskinvert x 3)."]
            (f32, f32, skin_vert, nskinvert, (const 3)),
            #[doc = "Vertex texcoords for all skin meshes (nskintexvert x 2)."]
            (f32, f32, skin_texcoord, nskintexvert, (const 2)),
            #[doc = "Triangle faces for all skin meshes (nskinface x 3)."]
            (i32, i32, skin_face, nskinface, (const 3)),
            #[doc = "First vertex in each bone (nskinbone x 1)."]
            (i32, i32, skin_bonevertadr, nskinbone, (const 1)),
            #[doc = "Number of vertices in each bone (nskinbone x 1)."]
            (i32, i32, skin_bonevertnum, nskinbone, (const 1)),
            #[doc = "Bind pos of each bone (nskinbone x 3)."]
            (f32, f32, skin_bonebindpos, nskinbone, (const 3)),
            #[doc = "Bind quat of each bone (nskinbone x 4)."]
            (f32, f32, skin_bonebindquat, nskinbone, (const 4)),
            #[doc = "Body id of each bone (nskinbone x 1)."]
            (i32, i32, skin_bonebodyid, nskinbone, (const 1)),
            #[doc = "Mesh ids of vertices in each bone (nskinbonevert x 1)."]
            (i32, i32, skin_bonevertid, nskinbonevert, (const 1)),
            #[doc = "Weights of vertices in each bone (nskinbonevert x 1)."]
            (f32, f32, skin_bonevertweight, nskinbonevert, (const 1)),
            #[doc = "Address of asset path for skin; -1: none (nskin x 1)."]
            (i32, i32, skin_pathadr, nskin, (const 1)),
            #[doc = "(x, y, `z_top`, `z_bottom`) (nhfield x 4)."]
            (Real, real, hfield_size, nhfield, (const 4)),
            #[doc = "Number of rows in grid (nhfield x 1)."]
            (i32, i32, hfield_nrow, nhfield, (const 1)),
            #[doc = "Number of columns in grid (nhfield x 1)."]
            (i32, i32, hfield_ncol, nhfield, (const 1)),
            #[doc = "Address in `hfield_data` (nhfield x 1)."]
            (i32, i32, hfield_adr, nhfield, (const 1)),
            #[doc = "Elevation data (nhfielddata x 1)."]
            (f32, f32, hfield_data, nhfielddata, (const 1)),
            #[doc = "Address of hfield asset path; -1: none (nhfield x 1)."]
            (i32, i32, hfield_pathadr, nhfield, (const 1)),
            #[doc = "Texture type (`mjtTexture`) (ntex x 1)."]
            (i32, i32, tex_type, ntex, (const 1)),
            #[doc = "Texture colorspace (`mjtColorSpace`) (ntex x 1)."]
            (i32, i32, tex_colorspace, ntex, (const 1)),
            #[doc = "Number of rows in texture image (ntex x 1)."]
            (i32, i32, tex_height, ntex, (const 1)),
            #[doc = "Number of columns in texture image (ntex x 1)."]
            (i32, i32, tex_width, ntex, (const 1)),
            #[doc = "Number of channels in texture image (ntex x 1)."]
            (i32, i32, tex_nchannel, ntex, (const 1)),
            #[doc = "Start address in `tex_data` (ntex x 1)."]
            (MjSize, mjsize, tex_adr, ntex, (const 1)),
            #[doc = "Pixel values (ntexdata x 1)."]
            (u8, u8, tex_data, ntexdata, (const 1)),
            #[doc = "Address of texture asset path; -1: none (ntex x 1)."]
            (i32, i32, tex_pathadr, ntex, (const 1)),
            #[doc = "Content type address in paths; -1: none (ntex x 1)."]
            (i32, i32, tex_contenttypeadr, ntex, (const 1)),
            #[doc = "Indices of textures; -1: none (nmat x `mjNTEXROLE`)."]
            (i32, i32, mat_texid, nmat, (const $crate::enums::MJ_NTEXROLE)),
            #[doc = "Make texture cube uniform (nmat x 1)."]
            (bool, bool, mat_texuniform, nmat, (const 1)),
            #[doc = "Texture repetition for 2d mapping (nmat x 2)."]
            (f32, f32, mat_texrepeat, nmat, (const 2)),
            #[doc = "Emission (x rgb) (nmat x 1)."]
            (f32, f32, mat_emission, nmat, (const 1)),
            #[doc = "Specular (x white) (nmat x 1)."]
            (f32, f32, mat_specular, nmat, (const 1)),
            #[doc = "Shininess coef (nmat x 1)."]
            (f32, f32, mat_shininess, nmat, (const 1)),
            #[doc = "Reflectance (0: disable) (nmat x 1)."]
            (f32, f32, mat_reflectance, nmat, (const 1)),
            #[doc = "Metallic coef (nmat x 1)."]
            (f32, f32, mat_metallic, nmat, (const 1)),
            #[doc = "Roughness coef (nmat x 1)."]
            (f32, f32, mat_roughness, nmat, (const 1)),
            #[doc = "Rgba (nmat x 4)."]
            (f32, f32, mat_rgba, nmat, (const 4)),
            #[doc = "Contact dimensionality (npair x 1)."]
            (i32, i32, pair_dim, npair, (const 1)),
            #[doc = "Id of geom1 (npair x 1)."]
            (i32, i32, pair_geom1, npair, (const 1)),
            #[doc = "Id of geom2 (npair x 1)."]
            (i32, i32, pair_geom2, npair, (const 1)),
            #[doc = "Body1 << 16 + body2 (npair x 1)."]
            (i32, i32, pair_signature, npair, (const 1)),
            #[doc = "Solver reference: contact normal (npair x `mjNREF`)."]
            (Real, real, pair_solref, npair, (const $crate::scalar::MJ_NREF)),
            #[doc = "Solver reference: contact friction (npair x `mjNREF`)."]
            (Real, real, pair_solreffriction, npair, (const $crate::scalar::MJ_NREF)),
            #[doc = "Solver impedance: contact (npair x `mjNIMP`)."]
            (Real, real, pair_solimp, npair, (const $crate::scalar::MJ_NIMP)),
            #[doc = "Geometric inflation for contact (npair x 1)."]
            (Real, real, pair_margin, npair, (const 1)),
            #[doc = "Additional contact detection buffer (npair x 1)."]
            (Real, real, pair_gap, npair, (const 1)),
            #[doc = "Adhesive force of contacts (npair x 1)."]
            (Real, real, pair_adhesion, npair, (const 1)),
            #[doc = "Tangent1, 2, spin, roll1, 2 (npair x 5)."]
            (Real, real, pair_friction, npair, (const 5)),
            #[doc = "Body1 << 16 + body2 (nexclude x 1)."]
            (i32, i32, exclude_signature, nexclude, (const 1)),
            #[doc = "Constraint type (`mjtEq`) (neq x 1)."]
            (i32, i32, eq_type, neq, (const 1)),
            #[doc = "Id of object 1 (neq x 1)."]
            (i32, i32, eq_obj1id, neq, (const 1)),
            #[doc = "Id of object 2 (neq x 1)."]
            (i32, i32, eq_obj2id, neq, (const 1)),
            #[doc = "Type of both objects (`mjtObj`) (neq x 1)."]
            (i32, i32, eq_objtype, neq, (const 1)),
            #[doc = "Initial enable/disable constraint state (neq x 1)."]
            (bool, bool, eq_active0, neq, (const 1)),
            #[doc = "Constraint solver reference (neq x `mjNREF`)."]
            (Real, real, eq_solref, neq, (const $crate::scalar::MJ_NREF)),
            #[doc = "Constraint solver impedance (neq x `mjNIMP`)."]
            (Real, real, eq_solimp, neq, (const $crate::scalar::MJ_NIMP)),
            #[doc = "Numeric data for constraint (neq x `mjNEQDATA`)."]
            (Real, real, eq_data, neq, (const $crate::scalar::MJ_NEQDATA)),
            #[doc = "Type of tendon (`mjtTendon`) (ntendon x 1)."]
            (i32, i32, tendon_type, ntendon, (const 1)),
            #[doc = "Address of first object in tendon's path (ntendon x 1)."]
            (i32, i32, tendon_adr, ntendon, (const 1)),
            #[doc = "Number of objects in tendon's path (ntendon x 1)."]
            (i32, i32, tendon_num, ntendon, (const 1)),
            #[doc = "Material id for rendering (ntendon x 1)."]
            (i32, i32, tendon_matid, ntendon, (const 1)),
            #[doc = "Actuator contributing damping / armature (ntendon x 1)."]
            (i32, i32, tendon_actuatorid, ntendon, (const 1)),
            #[doc = "Group for visibility (ntendon x 1)."]
            (i32, i32, tendon_group, ntendon, (const 1)),
            #[doc = "Start addr in plastic state (-1: none) (ntendon x 1)."]
            (i32, i32, tendon_plasticadr, ntendon, (const 1)),
            #[doc = "Number of trees along tendon's path (ntendon x 1)."]
            (i32, i32, tendon_treenum, ntendon, (const 1)),
            #[doc = "First two trees along tendon's path (ntendon x 2)."]
            (i32, i32, tendon_treeid, ntendon, (const 2)),
            #[doc = "Number of non-zeros in Jacobian row (ntendon x 1)."]
            (i32, i32, ten_J_rownnz, ntendon, (const 1)),
            #[doc = "Row start address in colind array (ntendon x 1)."]
            (i32, i32, ten_J_rowadr, ntendon, (const 1)),
            #[doc = "Column indices in sparse Jacobian (`nJten` x 1)."]
            (i32, i32, ten_J_colind, nJten, (const 1)),
            #[doc = "Does tendon have length limits (ntendon x 1)."]
            (bool, bool, tendon_limited, ntendon, (const 1)),
            #[doc = "Does tendon have actuator force limits (ntendon x 1)."]
            (bool, bool, tendon_actfrclimited, ntendon, (const 1)),
            #[doc = "Width for rendering (ntendon x 1)."]
            (Real, real, tendon_width, ntendon, (const 1)),
            #[doc = "Constraint solver reference: limit (ntendon x `mjNREF`)."]
            (Real, real, tendon_solref_lim, ntendon, (const $crate::scalar::MJ_NREF)),
            #[doc = "Constraint solver impedance: limit (ntendon x `mjNIMP`)."]
            (Real, real, tendon_solimp_lim, ntendon, (const $crate::scalar::MJ_NIMP)),
            #[doc = "Constraint solver reference: friction (ntendon x `mjNREF`)."]
            (Real, real, tendon_solref_fri, ntendon, (const $crate::scalar::MJ_NREF)),
            #[doc = "Constraint solver impedance: friction (ntendon x `mjNIMP`)."]
            (Real, real, tendon_solimp_fri, ntendon, (const $crate::scalar::MJ_NIMP)),
            #[doc = "Tendon length limits (ntendon x 2)."]
            (Real, real, tendon_range, ntendon, (const 2)),
            #[doc = "Range of total actuator force (ntendon x 2)."]
            (Real, real, tendon_actfrcrange, ntendon, (const 2)),
            #[doc = "Min distance for limit detection (ntendon x 1)."]
            (Real, real, tendon_margin, ntendon, (const 1)),
            #[doc = "Linear stiffness coefficient (ntendon x 1)."]
            (Real, real, tendon_stiffness, ntendon, (const 1)),
            #[doc = "High-order stiffness coefficients (ntendon x `mjNPOLY`)."]
            (Real, real, tendon_stiffnesspoly, ntendon, (const $crate::scalar::MJ_NPOLY)),
            #[doc = "Linear damping coefficient (ntendon x 1)."]
            (Real, real, tendon_damping, ntendon, (const 1)),
            #[doc = "High-order damping coefficients (ntendon x `mjNPOLY`)."]
            (Real, real, tendon_dampingpoly, ntendon, (const $crate::scalar::MJ_NPOLY)),
            #[doc = "Inertia associated with tendon velocity (ntendon x 1)."]
            (Real, real, tendon_armature, ntendon, (const 1)),
            #[doc = "Loss due to friction (ntendon x 1)."]
            (Real, real, tendon_frictionloss, ntendon, (const 1)),
            #[doc = "Spring resting length range (ntendon x 2)."]
            (Real, real, tendon_lengthspring, ntendon, (const 2)),
            #[doc = "Plastic yield threshold (ntendon x 1)."]
            (Real, real, tendon_springyield, ntendon, (const 1)),
            #[doc = "Tendon length in `qpos0` (ntendon x 1)."]
            (Real, real, tendon_length0, ntendon, (const 1)),
            #[doc = "Inv. weight in `qpos0` (ntendon x 1)."]
            (Real, real, tendon_invweight0, ntendon, (const 1)),
            #[doc = "User data (ntendon x `nuser_tendon`)."]
            (Real, real, tendon_user, ntendon, (dyn nuser_tendon, 1)),
            #[doc = "Rgba when material is omitted (ntendon x 4)."]
            (f32, f32, tendon_rgba, ntendon, (const 4)),
            #[doc = "Wrap object type (`mjtWrap`) (nwrap x 1)."]
            (i32, i32, wrap_type, nwrap, (const 1)),
            #[doc = "Object id: geom, site, joint (nwrap x 1)."]
            (i32, i32, wrap_objid, nwrap, (const 1)),
            #[doc = "Divisor, coef, site id, winding (nwrap x 1)."]
            (Real, real, wrap_prm, nwrap, (const 1)),
            #[doc = "Transmission type (`mjtTrn`) (nactuator x 1)."]
            (i32, i32, actuator_trntype, nactuator, (const 1)),
            #[doc = "Dynamics type (`mjtDyn`) (nactuator x 1)."]
            (i32, i32, actuator_dyntype, nactuator, (const 1)),
            #[doc = "Gain type (`mjtGain`) (nactuator x 1)."]
            (i32, i32, actuator_gaintype, nactuator, (const 1)),
            #[doc = "Bias type (`mjtBias`) (nactuator x 1)."]
            (i32, i32, actuator_biastype, nactuator, (const 1)),
            #[doc = "Address of first control (nactuator x 1)."]
            (i32, i32, actuator_ctrladr, nactuator, (const 1)),
            #[doc = "Number of controls (nactuator x 1)."]
            (i32, i32, actuator_ctrlnum, nactuator, (const 1)),
            #[doc = "Input signature, scoped by gaintype (nactuator x 1)."]
            (i32, i32, actuator_ctrlspec, nactuator, (const 1)),
            #[doc = "Address of first force output (nactuator x 1)."]
            (i32, i32, actuator_outadr, nactuator, (const 1)),
            #[doc = "Number of force outputs, from trntype (nactuator x 1)."]
            (i32, i32, actuator_outnum, nactuator, (const 1)),
            #[doc = "First activation address; -1: stateless (nactuator x 1)."]
            (i32, i32, actuator_actadr, nactuator, (const 1)),
            #[doc = "Number of activation variables (nactuator x 1)."]
            (i32, i32, actuator_actnum, nactuator, (const 1)),
            #[doc = "Transmission id: joint, tendon, site (nactuator x 2)."]
            (i32, i32, actuator_trnid, nactuator, (const 2)),
            #[doc = "Crank length for slider-crank (nactuator x 1)."]
            (Real, real, actuator_cranklength, nactuator, (const 1)),
            #[doc = "Dynamics parameters (nactuator x `mjNDYN`)."]
            (Real, real, actuator_dynprm, nactuator, (const $crate::scalar::MJ_NDYN)),
            #[doc = "Gain parameters (nactuator x `mjNGAIN`)."]
            (Real, real, actuator_gainprm, nactuator, (const $crate::scalar::MJ_NGAIN)),
            #[doc = "Bias parameters (nactuator x `mjNBIAS`)."]
            (Real, real, actuator_biasprm, nactuator, (const $crate::scalar::MJ_NBIAS)),
            #[doc = "Is activation limited (nactuator x 1)."]
            (bool, bool, actuator_actlimited, nactuator, (const 1)),
            #[doc = "Range of activations (nactuator x 2)."]
            (Real, real, actuator_actrange, nactuator, (const 2)),
            #[doc = "Step activation before force (nactuator x 1)."]
            (bool, bool, actuator_actearly, nactuator, (const 1)),
            #[doc = "History buffer: [nsample, interp] (nactuator x 2)."]
            (i32, i32, actuator_history, nactuator, (const 2)),
            #[doc = "Address in history buffer; -1: none (nactuator x 1)."]
            (i32, i32, actuator_historyadr, nactuator, (const 1)),
            #[doc = "Delay time in seconds; 0: no delay (nactuator x 1)."]
            (Real, real, actuator_delay, nactuator, (const 1)),
            #[doc = "Linear damping coefficient (nactuator x 1)."]
            (Real, real, actuator_damping, nactuator, (const 1)),
            #[doc = "High-order damping coefficients (nactuator x `mjNPOLY`)."]
            (Real, real, actuator_dampingpoly, nactuator, (const $crate::scalar::MJ_NPOLY)),
            #[doc = "Armature added to target (joint, tendon) (nactuator x 1)."]
            (Real, real, actuator_armature, nactuator, (const 1)),
            #[doc = "Group for visibility (nactuator x 1)."]
            (i32, i32, actuator_group, nactuator, (const 1)),
            #[doc = "User data (nactuator x `nuser_actuator`)."]
            (Real, real, actuator_user, nactuator, (dyn nuser_actuator, 1)),
            #[doc = "Plugin instance id; -1: not a plugin (nactuator x 1)."]
            (i32, i32, actuator_plugin, nactuator, (const 1)),
            #[doc = "Is force limited (nactuator x 1)."]
            (bool, bool, actuator_forcelimited, nactuator, (const 1)),
            #[doc = "Range of forces (nactuator x 2)."]
            (Real, real, actuator_forcerange, nactuator, (const 2)),
            #[doc = "Is control limited (nu x 1)."]
            (bool, bool, actuator_ctrllimited, nu, (const 1)),
            #[doc = "Range of controls (nu x 2)."]
            (Real, real, actuator_ctrlrange, nu, (const 2)),
            #[doc = "Scale length and transmitted force (nout x 6)."]
            (Real, real, actuator_gear, nout, (const 6)),
            #[doc = "Acceleration from unit force in `qpos0` (nout x 1)."]
            (Real, real, actuator_acc0, nout, (const 1)),
            #[doc = "Actuator length in `qpos0` (nout x 1)."]
            (Real, real, actuator_length0, nout, (const 1)),
            #[doc = "Feasible actuator length range (nout x 2)."]
            (Real, real, actuator_lengthrange, nout, (const 2)),
            #[doc = "Sensor type (`mjtSensor`) (nsensor x 1)."]
            (i32, i32, sensor_type, nsensor, (const 1)),
            #[doc = "Numeric data type (`mjtDataType`) (nsensor x 1)."]
            (i32, i32, sensor_datatype, nsensor, (const 1)),
            #[doc = "Required compute stage (`mjtStage`) (nsensor x 1)."]
            (i32, i32, sensor_needstage, nsensor, (const 1)),
            #[doc = "Type of sensorized object (`mjtObj`) (nsensor x 1)."]
            (i32, i32, sensor_objtype, nsensor, (const 1)),
            #[doc = "Id of sensorized object (nsensor x 1)."]
            (i32, i32, sensor_objid, nsensor, (const 1)),
            #[doc = "Type of reference frame (`mjtObj`) (nsensor x 1)."]
            (i32, i32, sensor_reftype, nsensor, (const 1)),
            #[doc = "Id of reference frame; -1: global frame (nsensor x 1)."]
            (i32, i32, sensor_refid, nsensor, (const 1)),
            #[doc = "Sensor parameters (nsensor x `mjNSENS`)."]
            (i32, i32, sensor_intprm, nsensor, (const $crate::scalar::MJ_NSENS)),
            #[doc = "Number of scalar outputs (nsensor x 1)."]
            (i32, i32, sensor_dim, nsensor, (const 1)),
            #[doc = "Address in sensor array (nsensor x 1)."]
            (i32, i32, sensor_adr, nsensor, (const 1)),
            #[doc = "Cutoff for real and positive; 0: ignore (nsensor x 1)."]
            (Real, real, sensor_cutoff, nsensor, (const 1)),
            #[doc = "Noise standard deviation (nsensor x 1)."]
            (Real, real, sensor_noise, nsensor, (const 1)),
            #[doc = "History buffer: [nsample, interp] (nsensor x 2)."]
            (i32, i32, sensor_history, nsensor, (const 2)),
            #[doc = "Address in history buffer; -1: none (nsensor x 1)."]
            (i32, i32, sensor_historyadr, nsensor, (const 1)),
            #[doc = "Delay time in seconds; 0: no delay (nsensor x 1)."]
            (Real, real, sensor_delay, nsensor, (const 1)),
            #[doc = "Interval: [period, phase] in seconds (nsensor x 2)."]
            (Real, real, sensor_interval, nsensor, (const 2)),
            #[doc = "User data (nsensor x `nuser_sensor`)."]
            (Real, real, sensor_user, nsensor, (dyn nuser_sensor, 1)),
            #[doc = "Plugin instance id; -1: not a plugin (nsensor x 1)."]
            (i32, i32, sensor_plugin, nsensor, (const 1)),
            #[doc = "Globally registered plugin slot number (nplugin x 1)."]
            (i32, i32, plugin, nplugin, (const 1)),
            #[doc = "Address in the plugin state array (nplugin x 1)."]
            (i32, i32, plugin_stateadr, nplugin, (const 1)),
            #[doc = "Number of states in the plugin instance (nplugin x 1)."]
            (i32, i32, plugin_statenum, nplugin, (const 1)),
            #[doc = "Config attributes of plugin instances (npluginattr x 1)."]
            (u8, char, plugin_attr, npluginattr, (const 1)),
            #[doc = "Address to each instance's config attrib (nplugin x 1)."]
            (i32, i32, plugin_attradr, nplugin, (const 1)),
            #[doc = "Address of field in `numeric_data` (nnumeric x 1)."]
            (i32, i32, numeric_adr, nnumeric, (const 1)),
            #[doc = "Size of numeric field (nnumeric x 1)."]
            (i32, i32, numeric_size, nnumeric, (const 1)),
            #[doc = "Array of all numeric fields (nnumericdata x 1)."]
            (Real, real, numeric_data, nnumericdata, (const 1)),
            #[doc = "Address of text in `text_data` (ntext x 1)."]
            (i32, i32, text_adr, ntext, (const 1)),
            #[doc = "Size of text field (strlen+1) (ntext x 1)."]
            (i32, i32, text_size, ntext, (const 1)),
            #[doc = "Array of all text fields (0-terminated) (ntextdata x 1)."]
            (u8, char, text_data, ntextdata, (const 1)),
            #[doc = "Address of tuple in `tuple_obj*` (ntuple x 1)."]
            (i32, i32, tuple_adr, ntuple, (const 1)),
            #[doc = "Number of objects in tuple (ntuple x 1)."]
            (i32, i32, tuple_size, ntuple, (const 1)),
            #[doc = "Array of object types in all tuples (ntupledata x 1)."]
            (i32, i32, tuple_objtype, ntupledata, (const 1)),
            #[doc = "Array of object ids in all tuples (ntupledata x 1)."]
            (i32, i32, tuple_objid, ntupledata, (const 1)),
            #[doc = "Array of object params in all tuples (ntupledata x 1)."]
            (Real, real, tuple_objprm, ntupledata, (const 1)),
            #[doc = "Key time (nkey x 1)."]
            (Real, real, key_time, nkey, (const 1)),
            #[doc = "Key position (nkey x nq)."]
            (Real, real, key_qpos, nkey, (dyn nq, 1)),
            #[doc = "Key velocity (nkey x nv)."]
            (Real, real, key_qvel, nkey, (dyn nv, 1)),
            #[doc = "Key activation (nkey x na)."]
            (Real, real, key_act, nkey, (dyn na, 1)),
            #[doc = "Key mocap position (nkey x nmocap*3)."]
            (Real, real, key_mpos, nkey, (dyn nmocap, 3)),
            #[doc = "Key mocap quaternion (nkey x nmocap*4)."]
            (Real, real, key_mquat, nkey, (dyn nmocap, 4)),
            #[doc = "Key control (nkey x nu)."]
            (Real, real, key_ctrl, nkey, (dyn nu, 1)),
            #[doc = "Key plastic state (nkey x nplastic)."]
            (Real, real, key_plastic, nkey, (dyn nplastic, 1)),
            #[doc = "Body name pointers (nbody x 1)."]
            (i32, i32, name_bodyadr, nbody, (const 1)),
            #[doc = "Joint name pointers (njnt x 1)."]
            (i32, i32, name_jntadr, njnt, (const 1)),
            #[doc = "Geom name pointers (ngeom x 1)."]
            (i32, i32, name_geomadr, ngeom, (const 1)),
            #[doc = "Site name pointers (nsite x 1)."]
            (i32, i32, name_siteadr, nsite, (const 1)),
            #[doc = "Camera name pointers (ncam x 1)."]
            (i32, i32, name_camadr, ncam, (const 1)),
            #[doc = "Light name pointers (nlight x 1)."]
            (i32, i32, name_lightadr, nlight, (const 1)),
            #[doc = "Flex name pointers (nflex x 1)."]
            (i32, i32, name_flexadr, nflex, (const 1)),
            #[doc = "Mesh name pointers (nmesh x 1)."]
            (i32, i32, name_meshadr, nmesh, (const 1)),
            #[doc = "Skin name pointers (nskin x 1)."]
            (i32, i32, name_skinadr, nskin, (const 1)),
            #[doc = "Hfield name pointers (nhfield x 1)."]
            (i32, i32, name_hfieldadr, nhfield, (const 1)),
            #[doc = "Texture name pointers (ntex x 1)."]
            (i32, i32, name_texadr, ntex, (const 1)),
            #[doc = "Material name pointers (nmat x 1)."]
            (i32, i32, name_matadr, nmat, (const 1)),
            #[doc = "Geom pair name pointers (npair x 1)."]
            (i32, i32, name_pairadr, npair, (const 1)),
            #[doc = "Exclude name pointers (nexclude x 1)."]
            (i32, i32, name_excludeadr, nexclude, (const 1)),
            #[doc = "Equality constraint name pointers (neq x 1)."]
            (i32, i32, name_eqadr, neq, (const 1)),
            #[doc = "Tendon name pointers (ntendon x 1)."]
            (i32, i32, name_tendonadr, ntendon, (const 1)),
            #[doc = "Actuator name pointers (nactuator x 1)."]
            (i32, i32, name_actuatoradr, nactuator, (const 1)),
            #[doc = "Sensor name pointers (nsensor x 1)."]
            (i32, i32, name_sensoradr, nsensor, (const 1)),
            #[doc = "Numeric name pointers (nnumeric x 1)."]
            (i32, i32, name_numericadr, nnumeric, (const 1)),
            #[doc = "Text name pointers (ntext x 1)."]
            (i32, i32, name_textadr, ntext, (const 1)),
            #[doc = "Tuple name pointers (ntuple x 1)."]
            (i32, i32, name_tupleadr, ntuple, (const 1)),
            #[doc = "Keyframe name pointers (nkey x 1)."]
            (i32, i32, name_keyadr, nkey, (const 1)),
            #[doc = "Plugin instance name pointers (nplugin x 1)."]
            (i32, i32, name_pluginadr, nplugin, (const 1)),
            #[doc = "Names of all objects, 0-terminated (nnames x 1)."]
            (u8, char, names, nnames, (const 1)),
            #[doc = "Internal hash map of names (`nnames_map` x 1)."]
            (i32, i32, names_map, nnames_map, (const 1)),
            #[doc = "Resolved paths to assets, 0-terminated (npaths x 1)."]
            (u8, char, paths, npaths, (const 1)),
            #[doc = "Body-dof: non-zeros in each row (nbody x 1)."]
            (i32, i32, B_rownnz, nbody, (const 1)),
            #[doc = "Body-dof: row addresses (nbody x 1)."]
            (i32, i32, B_rowadr, nbody, (const 1)),
            #[doc = "Body-dof: column indices (`nB` x 1)."]
            (i32, i32, B_colind, nB, (const 1)),
            #[doc = "Reduced inertia: non-zeros in each row (nv x 1)."]
            (i32, i32, M_rownnz, nv, (const 1)),
            #[doc = "Reduced inertia: row addresses (nv x 1)."]
            (i32, i32, M_rowadr, nv, (const 1)),
            #[doc = "Reduced inertia: column indices (`nC` x 1)."]
            (i32, i32, M_colind, nC, (const 1)),
            #[doc = "Index mapping from `qM` to M (`nC` x 1)."]
            (i32, i32, mapM2M, nC, (const 1)),
            #[doc = "Full inertia: non-zeros in each row (nv x 1)."]
            (i32, i32, D_rownnz, nv, (const 1)),
            #[doc = "Full inertia: row addresses (nv x 1)."]
            (i32, i32, D_rowadr, nv, (const 1)),
            #[doc = "Full inertia: index of diagonal element (nv x 1)."]
            (i32, i32, D_diag, nv, (const 1)),
            #[doc = "Full inertia: column indices (`nD` x 1)."]
            (i32, i32, D_colind, nD, (const 1)),
            #[doc = "Index mapping from M to D (`nD` x 1)."]
            (i32, i32, mapM2D, nD, (const 1)),
            #[doc = "Index mapping from D to M (`nC` x 1)."]
            (i32, i32, mapD2M, nC, (const 1)),
        }
    };
}

/// Invoke `$mac!` with all 100 `MJDATA_POINTERS` entries `(rust_ty, tag, field, model_row_field, cols)`.
#[macro_export]
macro_rules! mjdata_pointers {
    ($mac:ident) => {
        $mac! {
            #[doc = "Position (nq x 1)."]
            (Real, real, qpos, nq, 1),
            #[doc = "Velocity (nv x 1)."]
            (Real, real, qvel, nv, 1),
            #[doc = "Actuator activation (na x 1)."]
            (Real, real, act, na, 1),
            #[doc = "History buffer (nhistory x 1)."]
            (Real, real, history, nhistory, 1),
            #[doc = "Plastic state (nplastic x 1)."]
            (Real, real, plastic, nplastic, 1),
            #[doc = "Acceleration used for warmstart (nv x 1)."]
            (Real, real, qacc_warmstart, nv, 1),
            #[doc = "Plugin state (npluginstate x 1)."]
            (Real, real, plugin_state, npluginstate, 1),
            #[doc = "Control (nu x 1)."]
            (Real, real, ctrl, nu, 1),
            #[doc = "Applied generalized force (nv x 1)."]
            (Real, real, qfrc_applied, nv, 1),
            #[doc = "Applied Cartesian force/torque (nbody x 6)."]
            (Real, real, xfrc_applied, nbody, 6),
            #[doc = "Enable/disable constraints (neq x 1)."]
            (bool, bool, eq_active, neq, 1),
            #[doc = "Positions of mocap bodies (nmocap x 3)."]
            (Real, real, mocap_pos, nmocap, 3),
            #[doc = "Orientations of mocap bodies (nmocap x 4)."]
            (Real, real, mocap_quat, nmocap, 4),
            #[doc = "Acceleration (nv x 1)."]
            (Real, real, qacc, nv, 1),
            #[doc = "Time-derivative of actuator activation (na x 1)."]
            (Real, real, act_dot, na, 1),
            #[doc = "User data, not touched by engine (nuserdata x 1)."]
            (Real, real, userdata, nuserdata, 1),
            #[doc = "Sensor data array (nsensordata x 1)."]
            (Real, real, sensordata, nsensordata, 1),
            #[doc = "<0: awake; >=0: index cycle of sleeping trees (ntree x 1)."]
            (i32, i32, tree_asleep, ntree, 1),
            #[doc = "Copy of m->plugin, required for deletion (nplugin x 1)."]
            (i32, i32, plugin, nplugin, 1),
            #[doc = "Pointer to plugin-managed data structure (nplugin x 1)."]
            (usize, usize, plugin_data, nplugin, 1),
            #[doc = "Cartesian position of body frame (nbody x 3)."]
            (Real, real, xpos, nbody, 3),
            #[doc = "Cartesian orientation of body frame (nbody x 4)."]
            (Real, real, xquat, nbody, 4),
            #[doc = "Cartesian orientation of body frame (nbody x 9)."]
            (Real, real, xmat, nbody, 9),
            #[doc = "Cartesian position of body com (nbody x 3)."]
            (Real, real, xipos, nbody, 3),
            #[doc = "Cartesian orientation of body inertia (nbody x 4)."]
            (Real, real, xiquat, nbody, 4),
            #[doc = "Cartesian orientation of body inertia (nbody x 9)."]
            (Real, real, ximat, nbody, 9),
            #[doc = "Cartesian position of joint anchor (njnt x 3)."]
            (Real, real, xanchor, njnt, 3),
            #[doc = "Cartesian joint axis (njnt x 3)."]
            (Real, real, xaxis, njnt, 3),
            #[doc = "Cartesian geom position (ngeom x 3)."]
            (Real, real, geom_xpos, ngeom, 3),
            #[doc = "Cartesian geom orientation (ngeom x 4)."]
            (Real, real, geom_xquat, ngeom, 4),
            #[doc = "Cartesian geom orientation (ngeom x 9)."]
            (Real, real, geom_xmat, ngeom, 9),
            #[doc = "Cartesian site position (nsite x 3)."]
            (Real, real, site_xpos, nsite, 3),
            #[doc = "Cartesian site orientation (nsite x 4)."]
            (Real, real, site_xquat, nsite, 4),
            #[doc = "Cartesian site orientation (nsite x 9)."]
            (Real, real, site_xmat, nsite, 9),
            #[doc = "Cartesian camera position (ncam x 3)."]
            (Real, real, cam_xpos, ncam, 3),
            #[doc = "Cartesian camera orientation (ncam x 9)."]
            (Real, real, cam_xmat, ncam, 9),
            #[doc = "Cartesian light position (nlight x 3)."]
            (Real, real, light_xpos, nlight, 3),
            #[doc = "Cartesian light direction (nlight x 3)."]
            (Real, real, light_xdir, nlight, 3),
            #[doc = "Center of mass of each subtree (nbody x 3)."]
            (Real, real, subtree_com, nbody, 3),
            #[doc = "Com-based motion axis of each dof (rot:lin) (nv x 6)."]
            (Real, real, cdof, nv, 6),
            #[doc = "Com-based body inertia and mass (nbody x 10)."]
            (Real, real, cinert, nbody, 10),
            #[doc = "Cartesian flex vertex positions (nflexvert x 3)."]
            (Real, real, flexvert_xpos, nflexvert, 3),
            #[doc = "Flex element bounding boxes (center, size) (nflexelem x 6)."]
            (Real, real, flexelem_aabb, nflexelem, 6),
            #[doc = "Corotated element stiffness (implicit only) (nflexstiffness x 1)."]
            (Real, real, flexelem_krot, nflexstiffness, 1),
            #[doc = "Cartesian stretch Hessian cache is current (nflex x 1)."]
            (bool, bool, flex_hessian_valid, nflex, 1),
            #[doc = "Symmetric diagonal Hessian blocks (nflexvert x 6)."]
            (Real, real, flexvert_hessian, nflexvert, 6),
            #[doc = "Oriented off-diagonal Hessian blocks (nflexedge x 9)."]
            (Real, real, flexedge_hessian, nflexedge, 9),
            #[doc = "Flex edge Jacobian (`nJfe` x 1)."]
            (Real, real, flexedge_J, nJfe, 1),
            #[doc = "Flex edge lengths (nflexedge x 1)."]
            (Real, real, flexedge_length, nflexedge, 1),
            #[doc = "Global bounding box (center, size) (nbvhdynamic x 6)."]
            (Real, real, bvh_aabb_dyn, nbvhdynamic, 6),
            #[doc = "Weighted sum of flex contact multipliers (nflexvert x 1)."]
            (Real, real, flexvert_lambda, nflexvert, 1),
            #[doc = "Flex contact age: <0 loaded, >0 steps since (nflexvert x 1)."]
            (i32, i32, flexvert_conage, nflexvert, 1),
            #[doc = "Start address of tendon's path (ntendon x 1)."]
            (i32, i32, ten_wrapadr, ntendon, 1),
            #[doc = "Number of wrap points in path (ntendon x 1)."]
            (i32, i32, ten_wrapnum, ntendon, 1),
            #[doc = "Tendon Jacobian (`nJten` x 1)."]
            (Real, real, ten_J, nJten, 1),
            #[doc = "Tendon lengths (ntendon x 1)."]
            (Real, real, ten_length, ntendon, 1),
            #[doc = "Geom id; -1: site; -2: pulley (nwrap x 2)."]
            (i32, i32, wrap_obj, nwrap, 2),
            #[doc = "Cartesian `3D` points in all paths (nwrap x 6)."]
            (Real, real, wrap_xpos, nwrap, 6),
            #[doc = "Actuator lengths, one per force output (nout x 1)."]
            (Real, real, actuator_length, nout, 1),
            #[doc = "Number of non-zeros in `actuator_moment` row (nout x 1)."]
            (i32, i32, moment_rownnz, nout, 1),
            #[doc = "Row start address in colind array (nout x 1)."]
            (i32, i32, moment_rowadr, nout, 1),
            #[doc = "Column indices in sparse Jacobian (`nJmom` x 1)."]
            (i32, i32, moment_colind, nJmom, 1),
            #[doc = "Actuator moments (`nJmom` x 1)."]
            (Real, real, actuator_moment, nJmom, 1),
            #[doc = "Com-based composite inertia and mass (nbody x 10)."]
            (Real, real, crb, nbody, 10),
            #[doc = "Inertia (sparse) (`nC` x 1)."]
            (Real, real, M, nC, 1),
            #[doc = "L'*D*L factorization of M (sparse) (`nC` x 1)."]
            (Real, real, qLD, nC, 1),
            #[doc = "1/diag(D) (nv x 1)."]
            (Real, real, qLDiagInv, nv, 1),
            #[doc = "Was bounding volume checked for collision (nbvh x 1)."]
            (bool, bool, bvh_active, nbvh, 1),
            #[doc = "Is tree awake; 0: asleep; 1: awake (ntree x 1)."]
            (i32, i32, tree_awake, ntree, 1),
            #[doc = "Body sleep state (`mjtSleepState`) (nbody x 1)."]
            (i32, i32, body_awake, nbody, 1),
            #[doc = "Indices of awake and static bodies (nbody x 1)."]
            (i32, i32, body_awake_ind, nbody, 1),
            #[doc = "Indices of bodies with awake or static parents (nbody x 1)."]
            (i32, i32, parent_awake_ind, nbody, 1),
            #[doc = "Indices of awake dofs (nv x 1)."]
            (i32, i32, dof_awake_ind, nv, 1),
            #[doc = "Flex edge velocities (nflexedge x 1)."]
            (Real, real, flexedge_velocity, nflexedge, 1),
            #[doc = "Tendon velocities (ntendon x 1)."]
            (Real, real, ten_velocity, ntendon, 1),
            #[doc = "Actuator velocities, one per force output (nout x 1)."]
            (Real, real, actuator_velocity, nout, 1),
            #[doc = "Com-based velocity (rot:lin) (nbody x 6)."]
            (Real, real, cvel, nbody, 6),
            #[doc = "Time-derivative of cdof (rot:lin) (nv x 6)."]
            (Real, real, cdof_dot, nv, 6),
            #[doc = "C(qpos,qvel) (nv x 1)."]
            (Real, real, qfrc_bias, nv, 1),
            #[doc = "Passive spring force (nv x 1)."]
            (Real, real, qfrc_spring, nv, 1),
            #[doc = "Passive damper force (nv x 1)."]
            (Real, real, qfrc_damper, nv, 1),
            #[doc = "Passive gravity compensation force (nv x 1)."]
            (Real, real, qfrc_gravcomp, nv, 1),
            #[doc = "Passive fluid force (nv x 1)."]
            (Real, real, qfrc_fluid, nv, 1),
            #[doc = "Passive contact adhesion force (nv x 1)."]
            (Real, real, qfrc_adhesion, nv, 1),
            #[doc = "Total passive force (nv x 1)."]
            (Real, real, qfrc_passive, nv, 1),
            #[doc = "Linear velocity of subtree com (nbody x 3)."]
            (Real, real, subtree_linvel, nbody, 3),
            #[doc = "Angular momentum about subtree com (nbody x 3)."]
            (Real, real, subtree_angmom, nbody, 3),
            #[doc = "L'*D*L factorization of modified M (`nC` x 1)."]
            (Real, real, qH, nC, 1),
            #[doc = "1/diag(D) of modified M (nv x 1)."]
            (Real, real, qHDiagInv, nv, 1),
            #[doc = "D (passive + actuator - bias) / d `qvel` (`nD` x 1)."]
            (Real, real, qDeriv, nD, 1),
            #[doc = "Sparse `LU` of (M - dt*qDeriv) (`nD` x 1)."]
            (Real, real, qLU, nD, 1),
            #[doc = "Actuator force in actuation space (nout x 1)."]
            (Real, real, actuator_force, nout, 1),
            #[doc = "Actuator force in joint space (nv x 1)."]
            (Real, real, qfrc_actuator, nv, 1),
            #[doc = "Net unconstrained force (nv x 1)."]
            (Real, real, qfrc_smooth, nv, 1),
            #[doc = "Unconstrained acceleration (nv x 1)."]
            (Real, real, qacc_smooth, nv, 1),
            #[doc = "Constraint force (flag ipc: incl. flex contact) (nv x 1)."]
            (Real, real, qfrc_constraint, nv, 1),
            #[doc = "Net external force; should equal:."]
            (Real, real, qfrc_inverse, nv, 1),
            #[doc = "Com-based acceleration (nbody x 6)."]
            (Real, real, cacc, nbody, 6),
            #[doc = "Com-based interaction force with parent (nbody x 6)."]
            (Real, real, cfrc_int, nbody, 6),
            #[doc = "Com-based external force on body (nbody x 6)."]
            (Real, real, cfrc_ext, nbody, 6),
        }
    };
}

/// Invoke `$mac!` with all 79 `MJDATA_ARENA_POINTERS` entries `(rust_ty, tag, field, src_kind, row_field, cols)`.
#[macro_export]
macro_rules! mjdata_arena_pointers {
    ($mac:ident) => {
        $mac! {
            #[doc = "Array of all detected contacts (ncon x 1)."]
            (MjContact, contact, contact, d, ncon, 1),
            #[doc = "Constraint type (`mjtConstraint`) (nefc x 1)."]
            (i32, i32, efc_type, d, nefc, 1),
            #[doc = "Id of object of specified type (nefc x 1)."]
            (i32, i32, efc_id, d, nefc, 1),
            #[doc = "Number of non-zeros in constraint Jacobian row (nefc x 1)."]
            (i32, i32, efc_J_rownnz, d, nefc, 1),
            #[doc = "Row start address in colind array (nefc x 1)."]
            (i32, i32, efc_J_rowadr, d, nefc, 1),
            #[doc = "Number of subsequent rows in supernode (nefc x 1)."]
            (i32, i32, efc_J_rowsuper, d, nefc, 1),
            #[doc = "Column indices in constraint Jacobian (`nJ` x 1)."]
            (i32, i32, efc_J_colind, d, nJ, 1),
            #[doc = "Constraint Jacobian (`nJ` x 1)."]
            (Real, real, efc_J, d, nJ, 1),
            #[doc = "Constraint position (equality, limit, contact) (nefc x 1)."]
            (Real, real, efc_pos, d, nefc, 1),
            #[doc = "Inclusion margin (limit, contact) (nefc x 1)."]
            (Real, real, efc_margin, d, nefc, 1),
            #[doc = "Frictionloss (friction) (nefc x 1)."]
            (Real, real, efc_frictionloss, d, nefc, 1),
            #[doc = "Diagonal of A matrix, approximate or exact (nefc x 1)."]
            (Real, real, efc_diagA, d, nefc, 1),
            #[doc = "Stiffness, damping, impedance, imp' (nefc x 4)."]
            (Real, real, efc_KBIP, d, nefc, 4),
            #[doc = "Constraint mass (nefc x 1)."]
            (Real, real, efc_D, d, nefc, 1),
            #[doc = "Inverse constraint mass (nefc x 1)."]
            (Real, real, efc_R, d, nefc, 1),
            #[doc = "First efc address involving tendon; -1: none (ntendon x 1)."]
            (i32, i32, tendon_efcadr, m, ntendon, 1),
            #[doc = "Velocity in constraint space: J*qvel (nefc x 1)."]
            (Real, real, efc_vel, d, nefc, 1),
            #[doc = "Reference pseudo-acceleration (nefc x 1)."]
            (Real, real, efc_aref, d, nefc, 1),
            #[doc = "Linear cost term: `J*qacc_smooth` - aref (nefc x 1)."]
            (Real, real, efc_b, d, nefc, 1),
            #[doc = "Constraint state (`mjtConstraintState`) (nefc x 1)."]
            (i32, i32, efc_state, d, nefc, 1),
            #[doc = "Constraint force in constraint space (nefc x 1)."]
            (Real, real, efc_force, d, nefc, 1),
            #[doc = "Number of non-zeros in Y row (nefc x 1)."]
            (i32, i32, efc_Y_rownnz, d, nefc, 1),
            #[doc = "Row start address in Y colind array (nefc x 1)."]
            (i32, i32, efc_Y_rowadr, d, nefc, 1),
            #[doc = "Column indices in sparse Y (`nY` x 1)."]
            (i32, i32, efc_Y_colind, d, nY, 1),
            #[doc = "Whitened Jacobian Y = J*M^(-1/2) (`nY` x 1)."]
            (Real, real, efc_Y, d, nY, 1),
            #[doc = "Number of non-zeros in `AR` (nefc x 1)."]
            (i32, i32, efc_AR_rownnz, d, nefc, 1),
            #[doc = "Row start address in `AR` colind array (nefc x 1)."]
            (i32, i32, efc_AR_rowadr, d, nefc, 1),
            #[doc = "Column indices in sparse `AR` (`nA` x 1)."]
            (i32, i32, efc_AR_colind, d, nA, 1),
            #[doc = "J*inv(M)*J' + R (`nA` x 1)."]
            (Real, real, efc_AR, d, nA, 1),
            #[doc = "Island id of this tree; -1: none (ntree x 1)."]
            (i32, i32, tree_island, m, ntree, 1),
            #[doc = "Number of trees in this island (nisland x 1)."]
            (i32, i32, island_ntree, d, nisland, 1),
            #[doc = "Island start address in itree vector (nisland x 1)."]
            (i32, i32, island_itreeadr, d, nisland, 1),
            #[doc = "Map from itree to tree (ntree x 1)."]
            (i32, i32, map_itree2tree, m, ntree, 1),
            #[doc = "Island id of this dof; -1: none (nv x 1)."]
            (i32, i32, dof_island, m, nv, 1),
            #[doc = "Number of dofs in this island (nisland x 1)."]
            (i32, i32, island_nv, d, nisland, 1),
            #[doc = "Island start address in idof vector (nisland x 1)."]
            (i32, i32, island_idofadr, d, nisland, 1),
            #[doc = "Island start address in dof vector (nisland x 1)."]
            (i32, i32, island_dofadr, d, nisland, 1),
            #[doc = "Map from dof to idof (nv x 1)."]
            (i32, i32, map_dof2idof, m, nv, 1),
            #[doc = "Map from idof to dof; >= nidof: unconstrained (nv x 1)."]
            (i32, i32, map_idof2dof, m, nv, 1),
            #[doc = "Net unconstrained force (nidof x 1)."]
            (Real, real, ifrc_smooth, d, nidof, 1),
            #[doc = "Unconstrained acceleration (nidof x 1)."]
            (Real, real, iacc_smooth, d, nidof, 1),
            #[doc = "Acceleration (nidof x 1)."]
            (Real, real, iacc, d, nidof, 1),
            #[doc = "Island id of this constraint (nefc x 1)."]
            (i32, i32, efc_island, d, nefc, 1),
            #[doc = "Number of equality constraints in island (nisland x 1)."]
            (i32, i32, island_ne, d, nisland, 1),
            #[doc = "Number of friction constraints in island (nisland x 1)."]
            (i32, i32, island_nf, d, nisland, 1),
            #[doc = "Number of constraints in island (nisland x 1)."]
            (i32, i32, island_nefc, d, nisland, 1),
            #[doc = "Start address in iefc vector (nisland x 1)."]
            (i32, i32, island_iefcadr, d, nisland, 1),
            #[doc = "Map from efc to iefc (nefc x 1)."]
            (i32, i32, map_efc2iefc, d, nefc, 1),
            #[doc = "Map from iefc to efc (nefc x 1)."]
            (i32, i32, map_iefc2efc, d, nefc, 1),
            #[doc = "Constraint type (`mjtConstraint`) (nefc x 1)."]
            (i32, i32, iefc_type, d, nefc, 1),
            #[doc = "Id of object of specified type (nefc x 1)."]
            (i32, i32, iefc_id, d, nefc, 1),
            #[doc = "Frictionloss (friction) (nefc x 1)."]
            (Real, real, iefc_frictionloss, d, nefc, 1),
            #[doc = "Constraint mass (nefc x 1)."]
            (Real, real, iefc_D, d, nefc, 1),
            #[doc = "Inverse constraint mass (nefc x 1)."]
            (Real, real, iefc_R, d, nefc, 1),
            #[doc = "Reference pseudo-acceleration (nefc x 1)."]
            (Real, real, iefc_aref, d, nefc, 1),
            #[doc = "Constraint state (`mjtConstraintState`) (nefc x 1)."]
            (i32, i32, iefc_state, d, nefc, 1),
            #[doc = "Constraint force in constraint space (nefc x 1)."]
            (Real, real, iefc_force, d, nefc, 1),
            #[doc = "Constraint force (nidof x 1)."]
            (Real, real, ifrc_constraint, d, nidof, 1),
            #[doc = "Smooth-force shift h*K*qvel (nv x 1)."]
            (Real, real, efm_c, m, nv, 1),
            #[doc = "Effective-metric diagonal h*D + h^2*K (nv x 1)."]
            (Real, real, efm_diag, m, nv, 1),
            #[doc = "Diagonal stiffness h*k, for the smooth shift (nv x 1)."]
            (Real, real, efm_ck, m, nv, 1),
            #[doc = "Diagonal additions to M in the backbone (nv x 1)."]
            (Real, real, efm_sdiag, m, nv, 1),
            #[doc = "Fluid drag blocks in M's sparsity pattern (`nC` x 1)."]
            (Real, real, efm_fluid, m, nC, 1),
            #[doc = "Ids of tendons with terms in the metric (ntendon x 1)."]
            (i32, i32, efm_tid, m, ntendon, 1),
            #[doc = "Tendon metric scale h^2*k + h*b, tid indexed (ntendon x 1)."]
            (Real, real, efm_ts, m, ntendon, 1),
            #[doc = "Tendon stiffness h*k for shift, tid indexed (ntendon x 1)."]
            (Real, real, efm_tk, m, ntendon, 1),
            #[doc = "Ids of actuators with terms in the metric (nactuator x 1)."]
            (i32, i32, efm_aid, m, nactuator, 1),
            #[doc = "Actuator metric scale h^2*gp + h*gv, aid indexed (nactuator x 1)."]
            (Real, real, efm_as, m, nactuator, 1),
            #[doc = "Actuator stiffness h*gp, aid indexed (nactuator x 1)."]
            (Real, real, efm_ak, m, nactuator, 1),
            #[doc = "Actuation-stage smooth-force shift (nv x 1)."]
            (Real, real, efm_ca, m, nv, 1),
            #[doc = "Effective-stiffness `CSR` row nonzeros (nv x 1)."]
            (i32, i32, efm_K_rownnz, m, nv, 1),
            #[doc = "Effective-stiffness `CSR` row addresses (nv x 1)."]
            (i32, i32, efm_K_rowadr, m, nv, 1),
            #[doc = "Effective-stiffness `CSR` column indices (`nefmK` x 1)."]
            (i32, i32, efm_K_colind, d, nefmK, 1),
            #[doc = "Effective-stiffness `CSR` values (`nefmK` x 1)."]
            (Real, real, efm_K_val, d, nefmK, 1),
            #[doc = "Block k -> dof address of its vertex triple (nefmdof x 1)."]
            (i32, i32, efm_dofid, d, nefmdof, 1),
            #[doc = "Contact rows, packed [nnz, conid, colind...] (nefmcon x 1)."]
            (i32, i32, efm_con_ind, d, nefmcon, 1),
            #[doc = "Contact rows, packed [scale, force, val...] (nefmcon x 1)."]
            (Real, real, efm_con_val, d, nefmcon, 1),
            #[doc = "Packed aggregated contact lower-triangle `CSR` (`nefmconK` x 1)."]
            (Real, real, efm_conK, d, nefmconK, 1),
            #[doc = "Packed Cholesky factor of M+K or island lists (`nefmL` x 1)."]
            (Real, real, efm_L, d, nefmL, 1),
        }
    };
}

/// Invoke `$mac!` with both `sizes: [...]` (100) and `ptrs: [...]` (497).
#[macro_export]
macro_rules! mjmodel_sizes_and_pointers {
    ($mac:ident) => {
        $mac! {
            sizes: [
                #[doc = "Number of generalized coordinates = dim(qpos)."]
                nq,
                #[doc = "Number of degrees of freedom = dim(qvel)."]
                nv,
                #[doc = "Number of scalar controls = dim(ctrl)."]
                nu,
                #[doc = "Number of actuators."]
                nactuator,
                #[doc = "Number of force outputs, derived from transmission type."]
                nout,
                #[doc = "Number of activation states = dim(act)."]
                na,
                #[doc = "Number of bodies."]
                nbody,
                #[doc = "Number of total bounding volumes in all bodies."]
                nbvh,
                #[doc = "Number of static bounding volumes (aabb stored in `mjModel`)."]
                nbvhstatic,
                #[doc = "Number of dynamic bounding volumes (aabb stored in `mjData`)."]
                nbvhdynamic,
                #[doc = "Number of total octree cells in all meshes."]
                noct,
                #[doc = "Number of joints."]
                njnt,
                #[doc = "Number of kinematic trees under world body."]
                ntree,
                #[doc = "Number of non-zeros in sparse inertia matrix."]
                nM,
                #[doc = "Number of non-zeros in sparse body-dof matrix."]
                nB,
                #[doc = "Number of non-zeros in sparse reduced dof-dof matrix."]
                nC,
                #[doc = "Number of non-zeros in sparse dof-dof matrix."]
                nD,
                #[doc = "Number of geoms."]
                ngeom,
                #[doc = "Number of sites."]
                nsite,
                #[doc = "Number of cameras."]
                ncam,
                #[doc = "Number of lights."]
                nlight,
                #[doc = "Number of flexes."]
                nflex,
                #[doc = "Number of dofs in all flexes."]
                nflexnode,
                #[doc = "Number of vertices in all flexes."]
                nflexvert,
                #[doc = "Number of edges in all flexes."]
                nflexedge,
                #[doc = "Number of elements in all flexes."]
                nflexelem,
                #[doc = "Number of element vertex ids in all flexes."]
                nflexelemdata,
                #[doc = "Number of stiffness parameters in all flexes."]
                nflexstiffness,
                #[doc = "Number of bending parameters in all flexes."]
                nflexbending,
                #[doc = "Number of sparse metric factor ordering slots."]
                nefmCvert,
                #[doc = "Number of element edge ids in all flexes."]
                nflexelemedge,
                #[doc = "Number of shell fragment vertex ids in all flexes."]
                nflexshelldata,
                #[doc = "Number of finite cells/quads in interpolated flexes."]
                nflexcell,
                #[doc = "Number of cage-bound vertices in all shell flexes."]
                nflexcagevert,
                #[doc = "Number of vertices with texture coordinates."]
                nflextexcoord,
                #[doc = "Number of non-zeros in sparse flexedge Jacobian matrix."]
                nJfe,
                #[doc = "Number of meshes."]
                nmesh,
                #[doc = "Number of vertices in all meshes."]
                nmeshvert,
                #[doc = "Number of normals in all meshes."]
                nmeshnormal,
                #[doc = "Number of texcoords in all meshes."]
                nmeshtexcoord,
                #[doc = "Number of triangular faces in all meshes."]
                nmeshface,
                #[doc = "Number of ints in mesh auxiliary data."]
                nmeshgraph,
                #[doc = "Number of hull vertices in all meshes."]
                nmeshhullvert,
                #[doc = "Number of 4-wide hull edge blocks in all meshes."]
                nmeshhullblk,
                #[doc = "Number of polygons in all meshes."]
                nmeshpoly,
                #[doc = "Number of vertices in all polygons."]
                nmeshpolyvert,
                #[doc = "Number of polygons in vertex map."]
                nmeshpolymap,
                #[doc = "Number of skins."]
                nskin,
                #[doc = "Number of vertices in all skins."]
                nskinvert,
                #[doc = "Number of vertices with texcoords in all skins."]
                nskintexvert,
                #[doc = "Number of triangular faces in all skins."]
                nskinface,
                #[doc = "Number of bones in all skins."]
                nskinbone,
                #[doc = "Number of vertices in all skin bones."]
                nskinbonevert,
                #[doc = "Number of heightfields."]
                nhfield,
                #[doc = "Number of data points in all heightfields."]
                nhfielddata,
                #[doc = "Number of textures."]
                ntex,
                #[doc = "Number of bytes in texture pixel data."]
                ntexdata,
                #[doc = "Number of materials."]
                nmat,
                #[doc = "Number of predefined geom pairs."]
                npair,
                #[doc = "Number of excluded body pairs."]
                nexclude,
                #[doc = "Number of equality constraints."]
                neq,
                #[doc = "Number of tendons."]
                ntendon,
                #[doc = "Number of non-zeros in sparse `ten_J` matrix."]
                nJten,
                #[doc = "Number of wrap objects in all tendon paths."]
                nwrap,
                #[doc = "Number of sensors."]
                nsensor,
                #[doc = "Number of numeric custom fields."]
                nnumeric,
                #[doc = "Number of `mjtNums` in all numeric fields."]
                nnumericdata,
                #[doc = "Number of text custom fields."]
                ntext,
                #[doc = "Number of `mjtBytes` in all text fields."]
                ntextdata,
                #[doc = "Number of tuple custom fields."]
                ntuple,
                #[doc = "Number of objects in all tuple fields."]
                ntupledata,
                #[doc = "Number of keyframes."]
                nkey,
                #[doc = "Number of mocap bodies."]
                nmocap,
                #[doc = "Number of plugin instances."]
                nplugin,
                #[doc = "Number of chars in all plugin config attributes."]
                npluginattr,
                #[doc = "Number of `mjtNums` in `body_user`."]
                nuser_body,
                #[doc = "Number of `mjtNums` in `jnt_user`."]
                nuser_jnt,
                #[doc = "Number of `mjtNums` in `geom_user`."]
                nuser_geom,
                #[doc = "Number of `mjtNums` in `site_user`."]
                nuser_site,
                #[doc = "Number of `mjtNums` in `cam_user`."]
                nuser_cam,
                #[doc = "Number of `mjtNums` in `tendon_user`."]
                nuser_tendon,
                #[doc = "Number of `mjtNums` in `actuator_user`."]
                nuser_actuator,
                #[doc = "Number of `mjtNums` in `sensor_user`."]
                nuser_sensor,
                #[doc = "Number of chars in all names."]
                nnames,
                #[doc = "Number of chars in all paths."]
                npaths,
                #[doc = "Number of `mjtNums` in plastic state vector."]
                nplastic,
                #[doc = "Number of slots in the names hash map."]
                nnames_map,
                #[doc = "Number of non-zeros in sparse `actuator_moment` matrix."]
                nJmom,
                #[doc = "Number of bodies with nonzero gravcomp."]
                ngravcomp,
                #[doc = "Number of potential equality-constraint rows."]
                nemax,
                #[doc = "Number of available rows in constraint Jacobian (legacy)."]
                njmax,
                #[doc = "Number of potential contacts in contact list (legacy)."]
                nconmax,
                #[doc = "Maximum number of vertices in a mesh polygon."]
                npolygonmax,
                #[doc = "Maximum number of edges adjacent to a mesh vertex."]
                nmeshdegmax,
                #[doc = "Number of `mjtNums` reserved for the user."]
                nuserdata,
                #[doc = "Number of `mjtNums` in sensor data vector."]
                nsensordata,
                #[doc = "Number of `mjtNums` in plugin state vector."]
                npluginstate,
                #[doc = "Number of `mjtNums` in history buffer."]
                nhistory,
                #[doc = "Number of bytes in the `mjData` arena (inclusive of stack)."]
                narena,
                #[doc = "Number of bytes in buffer."]
                nbuffer,
            ],
            ptrs: [
                #[doc = "`qpos` values at default pose (nq x 1)."]
                (Real, real, qpos0, nq, (const 1)),
                #[doc = "Reference pose for springs (nq x 1)."]
                (Real, real, qpos_spring, nq, (const 1)),
                #[doc = "Id of body's parent (nbody x 1)."]
                (i32, i32, body_parentid, nbody, (const 1)),
                #[doc = "Ancestor that is direct child of world (nbody x 1)."]
                (i32, i32, body_rootid, nbody, (const 1)),
                #[doc = "Top dof-less ancestor; mocap: own root (nbody x 1)."]
                (i32, i32, body_weldid, nbody, (const 1)),
                #[doc = "Id of mocap data; -1: none (nbody x 1)."]
                (i32, i32, body_mocapid, nbody, (const 1)),
                #[doc = "Number of joints for this body (nbody x 1)."]
                (i32, i32, body_jntnum, nbody, (const 1)),
                #[doc = "Start addr of joints; -1: no joints (nbody x 1)."]
                (i32, i32, body_jntadr, nbody, (const 1)),
                #[doc = "Number of motion degrees of freedom (nbody x 1)."]
                (i32, i32, body_dofnum, nbody, (const 1)),
                #[doc = "Start addr of dofs; -1: no dofs (nbody x 1)."]
                (i32, i32, body_dofadr, nbody, (const 1)),
                #[doc = "Id of body's kinematic tree; -1: static (nbody x 1)."]
                (i32, i32, body_treeid, nbody, (const 1)),
                #[doc = "Number of geoms (nbody x 1)."]
                (i32, i32, body_geomnum, nbody, (const 1)),
                #[doc = "Start addr of geoms; -1: no geoms (nbody x 1)."]
                (i32, i32, body_geomadr, nbody, (const 1)),
                #[doc = "1: diag M; 2: diag M, sliders only (nbody x 1)."]
                (u8, u8, body_simple, nbody, (const 1)),
                #[doc = "Same frame as inertia (`mjtSameFrame`) (nbody x 1)."]
                (u8, u8, body_sameframe, nbody, (const 1)),
                #[doc = "Position offset rel. to parent body (nbody x 3)."]
                (Real, real, body_pos, nbody, (const 3)),
                #[doc = "Orientation offset rel. to parent body (nbody x 4)."]
                (Real, real, body_quat, nbody, (const 4)),
                #[doc = "Local position of center of mass (nbody x 3)."]
                (Real, real, body_ipos, nbody, (const 3)),
                #[doc = "Local orientation of inertia ellipsoid (nbody x 4)."]
                (Real, real, body_iquat, nbody, (const 4)),
                #[doc = "Mass (nbody x 1)."]
                (Real, real, body_mass, nbody, (const 1)),
                #[doc = "Mass of subtree starting at this body (nbody x 1)."]
                (Real, real, body_subtreemass, nbody, (const 1)),
                #[doc = "Diagonal inertia in ipos/iquat frame (nbody x 3)."]
                (Real, real, body_inertia, nbody, (const 3)),
                #[doc = "Mean inv inert in `qpos0` (trn, rot) (nbody x 2)."]
                (Real, real, body_invweight0, nbody, (const 2)),
                #[doc = "Antigravity force, units of body weight (nbody x 1)."]
                (Real, real, body_gravcomp, nbody, (const 1)),
                #[doc = "`MAX` over all geom margins+gaps (nbody x 1)."]
                (Real, real, body_margin, nbody, (const 1)),
                #[doc = "User data (nbody x `nuser_body`)."]
                (Real, real, body_user, nbody, (dyn nuser_body, 1)),
                #[doc = "Plugin instance id; -1: not in use (nbody x 1)."]
                (i32, i32, body_plugin, nbody, (const 1)),
                #[doc = "`OR` over all geom contypes (nbody x 1)."]
                (i32, i32, body_contype, nbody, (const 1)),
                #[doc = "`OR` over all geom conaffinities (nbody x 1)."]
                (i32, i32, body_conaffinity, nbody, (const 1)),
                #[doc = "Address of bvh root (nbody x 1)."]
                (i32, i32, body_bvhadr, nbody, (const 1)),
                #[doc = "Number of bounding volumes (nbody x 1)."]
                (i32, i32, body_bvhnum, nbody, (const 1)),
                #[doc = "Depth in the bounding volume hierarchy (nbvh x 1)."]
                (i32, i32, bvh_depth, nbvh, (const 1)),
                #[doc = "Left and right children in tree (nbvh x 2)."]
                (i32, i32, bvh_child, nbvh, (const 2)),
                #[doc = "Geom or elem id of node; -1: non-leaf (nbvh x 1)."]
                (i32, i32, bvh_nodeid, nbvh, (const 1)),
                #[doc = "Local bounding box (center, size) (nbvhstatic x 6)."]
                (Real, real, bvh_aabb, nbvhstatic, (const 6)),
                #[doc = "Depth in the octree (noct x 1)."]
                (i32, i32, oct_depth, noct, (const 1)),
                #[doc = "Children of octree node (noct x 8)."]
                (i32, i32, oct_child, noct, (const 8)),
                #[doc = "Octree node bounding box (center, size) (noct x 6)."]
                (Real, real, oct_aabb, noct, (const 6)),
                #[doc = "Octree interpolation coefficients (noct x 8)."]
                (Real, real, oct_coeff, noct, (const 8)),
                #[doc = "Type of joint (`mjtJoint`) (njnt x 1)."]
                (i32, i32, jnt_type, njnt, (const 1)),
                #[doc = "Start addr in 'qpos' for joint's data (njnt x 1)."]
                (i32, i32, jnt_qposadr, njnt, (const 1)),
                #[doc = "Start addr in 'qvel' for joint's data (njnt x 1)."]
                (i32, i32, jnt_dofadr, njnt, (const 1)),
                #[doc = "Id of joint's body (njnt x 1)."]
                (i32, i32, jnt_bodyid, njnt, (const 1)),
                #[doc = "Actuator contributing damping / armature (njnt x 1)."]
                (i32, i32, jnt_actuatorid, njnt, (const 1)),
                #[doc = "Group for visibility (njnt x 1)."]
                (i32, i32, jnt_group, njnt, (const 1)),
                #[doc = "Start addr in plastic state (-1: none) (njnt x 1)."]
                (i32, i32, jnt_plasticadr, njnt, (const 1)),
                #[doc = "Does joint have limits (njnt x 1)."]
                (bool, bool, jnt_limited, njnt, (const 1)),
                #[doc = "Does joint have actuator force limits (njnt x 1)."]
                (bool, bool, jnt_actfrclimited, njnt, (const 1)),
                #[doc = "Is gravcomp force applied via actuators (njnt x 1)."]
                (bool, bool, jnt_actgravcomp, njnt, (const 1)),
                #[doc = "Constraint solver reference: limit (njnt x `mjNREF`)."]
                (Real, real, jnt_solref, njnt, (const $crate::scalar::MJ_NREF)),
                #[doc = "Constraint solver impedance: limit (njnt x `mjNIMP`)."]
                (Real, real, jnt_solimp, njnt, (const $crate::scalar::MJ_NIMP)),
                #[doc = "Local anchor position (njnt x 3)."]
                (Real, real, jnt_pos, njnt, (const 3)),
                #[doc = "Local joint axis (njnt x 3)."]
                (Real, real, jnt_axis, njnt, (const 3)),
                #[doc = "Linear stiffness coefficient (njnt x 1)."]
                (Real, real, jnt_stiffness, njnt, (const 1)),
                #[doc = "High-order stiffness coefficients (njnt x `mjNPOLY`)."]
                (Real, real, jnt_stiffnesspoly, njnt, (const $crate::scalar::MJ_NPOLY)),
                #[doc = "Plastic yield threshold (njnt x 1)."]
                (Real, real, jnt_springyield, njnt, (const 1)),
                #[doc = "Joint limits (njnt x 2)."]
                (Real, real, jnt_range, njnt, (const 2)),
                #[doc = "Range of total actuator force (njnt x 2)."]
                (Real, real, jnt_actfrcrange, njnt, (const 2)),
                #[doc = "Min distance for limit detection (njnt x 1)."]
                (Real, real, jnt_margin, njnt, (const 1)),
                #[doc = "User data (njnt x `nuser_jnt`)."]
                (Real, real, jnt_user, njnt, (dyn nuser_jnt, 1)),
                #[doc = "Id of dof's body (nv x 1)."]
                (i32, i32, dof_bodyid, nv, (const 1)),
                #[doc = "Id of dof's joint (nv x 1)."]
                (i32, i32, dof_jntid, nv, (const 1)),
                #[doc = "Id of dof's parent; -1: none (nv x 1)."]
                (i32, i32, dof_parentid, nv, (const 1)),
                #[doc = "Id of dof's kinematic tree (nv x 1)."]
                (i32, i32, dof_treeid, nv, (const 1)),
                #[doc = "Dof address in M-diagonal (nv x 1)."]
                (i32, i32, dof_Madr, nv, (const 1)),
                #[doc = "Number of consecutive simple dofs (nv x 1)."]
                (i32, i32, dof_simplenum, nv, (const 1)),
                #[doc = "Constraint solver reference:frictionloss (nv x `mjNREF`)."]
                (Real, real, dof_solref, nv, (const $crate::scalar::MJ_NREF)),
                #[doc = "Constraint solver impedance:frictionloss (nv x `mjNIMP`)."]
                (Real, real, dof_solimp, nv, (const $crate::scalar::MJ_NIMP)),
                #[doc = "Dof friction loss (nv x 1)."]
                (Real, real, dof_frictionloss, nv, (const 1)),
                #[doc = "Dof armature inertia/mass (nv x 1)."]
                (Real, real, dof_armature, nv, (const 1)),
                #[doc = "Linear damping coefficient (nv x 1)."]
                (Real, real, dof_damping, nv, (const 1)),
                #[doc = "High-order damping coefficients (nv x `mjNPOLY`)."]
                (Real, real, dof_dampingpoly, nv, (const $crate::scalar::MJ_NPOLY)),
                #[doc = "Diag. inverse inertia in `qpos0` (nv x 1)."]
                (Real, real, dof_invweight0, nv, (const 1)),
                #[doc = "Diag. inertia in `qpos0` (nv x 1)."]
                (Real, real, dof_M0, nv, (const 1)),
                #[doc = "Linear: 1; angular: approx. length scale (nv x 1)."]
                (Real, real, dof_length, nv, (const 1)),
                #[doc = "Start addr of bodies (ntree x 1)."]
                (i32, i32, tree_bodyadr, ntree, (const 1)),
                #[doc = "Number of bodies in tree (ntree x 1)."]
                (i32, i32, tree_bodynum, ntree, (const 1)),
                #[doc = "Start addr of dofs (ntree x 1)."]
                (i32, i32, tree_dofadr, ntree, (const 1)),
                #[doc = "Number of dofs in tree (ntree x 1)."]
                (i32, i32, tree_dofnum, ntree, (const 1)),
                #[doc = "Sleep policy (`mjtSleepPolicy`) (ntree x 1)."]
                (i32, i32, tree_sleep_policy, ntree, (const 1)),
                #[doc = "Geometric type (`mjtGeom`) (ngeom x 1)."]
                (i32, i32, geom_type, ngeom, (const 1)),
                #[doc = "Geom contact type (ngeom x 1)."]
                (i32, i32, geom_contype, ngeom, (const 1)),
                #[doc = "Geom contact affinity (ngeom x 1)."]
                (i32, i32, geom_conaffinity, ngeom, (const 1)),
                #[doc = "Contact dimensionality (1, 3, 4, 6) (ngeom x 1)."]
                (i32, i32, geom_condim, ngeom, (const 1)),
                #[doc = "Id of geom's body (ngeom x 1)."]
                (i32, i32, geom_bodyid, ngeom, (const 1)),
                #[doc = "Id of geom's mesh/hfield; -1: none (ngeom x 1)."]
                (i32, i32, geom_dataid, ngeom, (const 1)),
                #[doc = "Material id for rendering; -1: none (ngeom x 1)."]
                (i32, i32, geom_matid, ngeom, (const 1)),
                #[doc = "Group for visibility (ngeom x 1)."]
                (i32, i32, geom_group, ngeom, (const 1)),
                #[doc = "Geom contact priority (ngeom x 1)."]
                (i32, i32, geom_priority, ngeom, (const 1)),
                #[doc = "Plugin instance id; -1: not in use (ngeom x 1)."]
                (i32, i32, geom_plugin, ngeom, (const 1)),
                #[doc = "Same frame as body (`mjtSameFrame`) (ngeom x 1)."]
                (u8, u8, geom_sameframe, ngeom, (const 1)),
                #[doc = "Does geom cast shadows (ngeom x 1)."]
                (bool, bool, geom_castshadow, ngeom, (const 1)),
                #[doc = "Constraint solver reference: contact (ngeom x `mjNREF`)."]
                (Real, real, geom_solref, ngeom, (const $crate::scalar::MJ_NREF)),
                #[doc = "Constraint solver impedance: contact (ngeom x `mjNIMP`)."]
                (Real, real, geom_solimp, ngeom, (const $crate::scalar::MJ_NIMP)),
                #[doc = "Geom-specific size parameters (ngeom x 3)."]
                (Real, real, geom_size, ngeom, (const 3)),
                #[doc = "Bounding box, (center, size) (ngeom x 6)."]
                (Real, real, geom_aabb, ngeom, (const 6)),
                #[doc = "Radius of bounding sphere (ngeom x 1)."]
                (Real, real, geom_rbound, ngeom, (const 1)),
                #[doc = "Local position offset rel. to body (ngeom x 3)."]
                (Real, real, geom_pos, ngeom, (const 3)),
                #[doc = "Local orientation offset rel. to body (ngeom x 4)."]
                (Real, real, geom_quat, ngeom, (const 4)),
                #[doc = "Friction for (slide, spin, roll) (ngeom x 3)."]
                (Real, real, geom_friction, ngeom, (const 3)),
                #[doc = "Geometric inflation for contact (ngeom x 1)."]
                (Real, real, geom_margin, ngeom, (const 1)),
                #[doc = "Additional contact detection buffer (ngeom x 1)."]
                (Real, real, geom_gap, ngeom, (const 1)),
                #[doc = "Surface velocity in local frame: lin,ang (ngeom x 6)."]
                (Real, real, geom_surfacevel, ngeom, (const 6)),
                #[doc = "Adhesive force of contacts (ngeom x 1)."]
                (Real, real, geom_adhesion, ngeom, (const 1)),
                #[doc = "Fluid interaction parameters (ngeom x `mjNFLUID`)."]
                (Real, real, geom_fluid, ngeom, (const $crate::scalar::MJ_NFLUID)),
                #[doc = "User data (ngeom x `nuser_geom`)."]
                (Real, real, geom_user, ngeom, (dyn nuser_geom, 1)),
                #[doc = "Rgba when material is omitted (ngeom x 4)."]
                (f32, f32, geom_rgba, ngeom, (const 4)),
                #[doc = "Geom type for rendering (`mjtGeom`) (nsite x 1)."]
                (i32, i32, site_type, nsite, (const 1)),
                #[doc = "Id of site's body (nsite x 1)."]
                (i32, i32, site_bodyid, nsite, (const 1)),
                #[doc = "Id of site's mesh; -1: none (nsite x 1)."]
                (i32, i32, site_dataid, nsite, (const 1)),
                #[doc = "Material id for rendering; -1: none (nsite x 1)."]
                (i32, i32, site_matid, nsite, (const 1)),
                #[doc = "Group for visibility (nsite x 1)."]
                (i32, i32, site_group, nsite, (const 1)),
                #[doc = "Same frame as body (`mjtSameFrame`) (nsite x 1)."]
                (u8, u8, site_sameframe, nsite, (const 1)),
                #[doc = "Geom size for rendering (nsite x 3)."]
                (Real, real, site_size, nsite, (const 3)),
                #[doc = "Local position offset rel. to body (nsite x 3)."]
                (Real, real, site_pos, nsite, (const 3)),
                #[doc = "Local orientation offset rel. to body (nsite x 4)."]
                (Real, real, site_quat, nsite, (const 4)),
                #[doc = "User data (nsite x `nuser_site`)."]
                (Real, real, site_user, nsite, (dyn nuser_site, 1)),
                #[doc = "Rgba when material is omitted (nsite x 4)."]
                (f32, f32, site_rgba, nsite, (const 4)),
                #[doc = "Camera tracking mode (`mjtCamLight`) (ncam x 1)."]
                (i32, i32, cam_mode, ncam, (const 1)),
                #[doc = "Id of camera's body (ncam x 1)."]
                (i32, i32, cam_bodyid, ncam, (const 1)),
                #[doc = "Id of targeted body; -1: none (ncam x 1)."]
                (i32, i32, cam_targetbodyid, ncam, (const 1)),
                #[doc = "Position rel. to body frame (ncam x 3)."]
                (Real, real, cam_pos, ncam, (const 3)),
                #[doc = "Orientation rel. to body frame (ncam x 4)."]
                (Real, real, cam_quat, ncam, (const 4)),
                #[doc = "Global position rel. to sub-com in `qpos0` (ncam x 3)."]
                (Real, real, cam_poscom0, ncam, (const 3)),
                #[doc = "Global position rel. to body in `qpos0` (ncam x 3)."]
                (Real, real, cam_pos0, ncam, (const 3)),
                #[doc = "Global orientation in `qpos0` (ncam x 9)."]
                (Real, real, cam_mat0, ncam, (const 9)),
                #[doc = "Projection type (`mjtProjection`) (ncam x 1)."]
                (i32, i32, cam_projection, ncam, (const 1)),
                #[doc = "Y field-of-view (ortho ? len : deg) (ncam x 1)."]
                (Real, real, cam_fovy, ncam, (const 1)),
                #[doc = "Inter-pupillary distance (ncam x 1)."]
                (Real, real, cam_ipd, ncam, (const 1)),
                #[doc = "Resolution: pixels [width, height] (ncam x 2)."]
                (i32, i32, cam_resolution, ncam, (const 2)),
                #[doc = "Output types (`mjtCamOutBit`) (ncam x 1)."]
                (i32, i32, cam_output, ncam, (const 1)),
                #[doc = "Sensor size: length [width, height] (ncam x 2)."]
                (f32, f32, cam_sensorsize, ncam, (const 2)),
                #[doc = "[focal length; principal point] (ncam x 4)."]
                (f32, f32, cam_intrinsic, ncam, (const 4)),
                #[doc = "Lens distortion coefficients (ncam x `mjNDISTCOEF`)."]
                (f32, f32, cam_distortion, ncam, (const $crate::scalar::MJ_NDISTCOEF)),
                #[doc = "User data (ncam x `nuser_cam`)."]
                (Real, real, cam_user, ncam, (dyn nuser_cam, 1)),
                #[doc = "Light tracking mode (`mjtCamLight`) (nlight x 1)."]
                (i32, i32, light_mode, nlight, (const 1)),
                #[doc = "Id of light's body (nlight x 1)."]
                (i32, i32, light_bodyid, nlight, (const 1)),
                #[doc = "Id of targeted body; -1: none (nlight x 1)."]
                (i32, i32, light_targetbodyid, nlight, (const 1)),
                #[doc = "Spot, directional, etc. (`mjtLightType`) (nlight x 1)."]
                (i32, i32, light_type, nlight, (const 1)),
                #[doc = "Texture id for image lights (nlight x 1)."]
                (i32, i32, light_texid, nlight, (const 1)),
                #[doc = "Does light cast shadows (nlight x 1)."]
                (bool, bool, light_castshadow, nlight, (const 1)),
                #[doc = "Light radius for soft shadows (nlight x 1)."]
                (f32, f32, light_bulbradius, nlight, (const 1)),
                #[doc = "Intensity, in candela (nlight x 1)."]
                (f32, f32, light_intensity, nlight, (const 1)),
                #[doc = "Range of effectiveness (nlight x 1)."]
                (f32, f32, light_range, nlight, (const 1)),
                #[doc = "Is light on (nlight x 1)."]
                (bool, bool, light_active, nlight, (const 1)),
                #[doc = "Position rel. to body frame (nlight x 3)."]
                (Real, real, light_pos, nlight, (const 3)),
                #[doc = "Direction rel. to body frame (nlight x 3)."]
                (Real, real, light_dir, nlight, (const 3)),
                #[doc = "Global position rel. to sub-com in `qpos0` (nlight x 3)."]
                (Real, real, light_poscom0, nlight, (const 3)),
                #[doc = "Global position rel. to body in `qpos0` (nlight x 3)."]
                (Real, real, light_pos0, nlight, (const 3)),
                #[doc = "Global direction in `qpos0` (nlight x 3)."]
                (Real, real, light_dir0, nlight, (const 3)),
                #[doc = "`OpenGL` attenuation (quadratic model) (nlight x 3)."]
                (f32, f32, light_attenuation, nlight, (const 3)),
                #[doc = "`OpenGL` cutoff (nlight x 1)."]
                (f32, f32, light_cutoff, nlight, (const 1)),
                #[doc = "Spotlight edge softness (nlight x 1)."]
                (f32, f32, light_softness, nlight, (const 1)),
                #[doc = "`OpenGL` exponent (nlight x 1)."]
                (f32, f32, light_exponent, nlight, (const 1)),
                #[doc = "Ambient rgb (alpha=1) (nlight x 3)."]
                (f32, f32, light_ambient, nlight, (const 3)),
                #[doc = "Diffuse rgb (alpha=1) (nlight x 3)."]
                (f32, f32, light_diffuse, nlight, (const 3)),
                #[doc = "Specular rgb (alpha=1) (nlight x 3)."]
                (f32, f32, light_specular, nlight, (const 3)),
                #[doc = "Flex contact type (nflex x 1)."]
                (i32, i32, flex_contype, nflex, (const 1)),
                #[doc = "Flex contact affinity (nflex x 1)."]
                (i32, i32, flex_conaffinity, nflex, (const 1)),
                #[doc = "Contact dimensionality (1, 3, 4, 6) (nflex x 1)."]
                (i32, i32, flex_condim, nflex, (const 1)),
                #[doc = "Flex contact priority (nflex x 1)."]
                (i32, i32, flex_priority, nflex, (const 1)),
                #[doc = "Constraint solver reference: contact (nflex x `mjNREF`)."]
                (Real, real, flex_solref, nflex, (const $crate::scalar::MJ_NREF)),
                #[doc = "Constraint solver impedance: contact (nflex x `mjNIMP`)."]
                (Real, real, flex_solimp, nflex, (const $crate::scalar::MJ_NIMP)),
                #[doc = "Friction for (slide, spin, roll) (nflex x 3)."]
                (Real, real, flex_friction, nflex, (const 3)),
                #[doc = "Geometric inflation for contact (nflex x 1)."]
                (Real, real, flex_margin, nflex, (const 1)),
                #[doc = "Additional contact detection buffer (nflex x 1)."]
                (Real, real, flex_gap, nflex, (const 1)),
                #[doc = "Self collision mode (`mjtFlexSelf`) (nflex x 1)."]
                (i32, i32, flex_selfcollide, nflex, (const 1)),
                #[doc = "Number of active element layers, `3D` only (nflex x 1)."]
                (i32, i32, flex_activelayers, nflex, (const 1)),
                #[doc = "Passive collisions enabled (nflex x 1)."]
                (i32, i32, flex_passive, nflex, (const 1)),
                #[doc = "Peak adhesive stress (N/m^2) (nflex x 1)."]
                (Real, real, flex_adhesion, nflex, (const 1)),
                #[doc = "Adhesive side: 0:both, 1:+n, 2:-n (nflex x 1)."]
                (i32, i32, flex_adhesionside, nflex, (const 1)),
                #[doc = "1: lines, 2: triangles, 3: tetrahedra (nflex x 1)."]
                (i32, i32, flex_dim, nflex, (const 1)),
                #[doc = "Material id for rendering (nflexelem x 1)."]
                (i32, i32, flex_matid, nflexelem, (const 1)),
                #[doc = "Group for visibility (nflex x 1)."]
                (i32, i32, flex_group, nflex, (const 1)),
                #[doc = "Interp (0: vertex, >0: vol, <0: shell) (nflex x 1)."]
                (i32, i32, flex_interp, nflex, (const 1)),
                #[doc = "Finite cell num per dimension (nflex x 3)."]
                (i32, i32, flex_cellnum, nflex, (const 3)),
                #[doc = "First cell/quad address; -1: not interp (nflex x 1)."]
                (i32, i32, flex_celladr, nflex, (const 1)),
                #[doc = "First cage-bound vert address; -1: none (nflex x 1)."]
                (i32, i32, flex_cagevertadr, nflex, (const 1)),
                #[doc = "First node address (nflex x 1)."]
                (i32, i32, flex_nodeadr, nflex, (const 1)),
                #[doc = "Number of nodes (nflex x 1)."]
                (i32, i32, flex_nodenum, nflex, (const 1)),
                #[doc = "First vertex address (nflex x 1)."]
                (i32, i32, flex_vertadr, nflex, (const 1)),
                #[doc = "Number of vertices (nflex x 1)."]
                (i32, i32, flex_vertnum, nflex, (const 1)),
                #[doc = "First edge address (nflex x 1)."]
                (i32, i32, flex_edgeadr, nflex, (const 1)),
                #[doc = "Number of edges (nflex x 1)."]
                (i32, i32, flex_edgenum, nflex, (const 1)),
                #[doc = "First element address (nflex x 1)."]
                (i32, i32, flex_elemadr, nflex, (const 1)),
                #[doc = "Number of elements (nflex x 1)."]
                (i32, i32, flex_elemnum, nflex, (const 1)),
                #[doc = "First element vertex id address (nflex x 1)."]
                (i32, i32, flex_elemdataadr, nflex, (const 1)),
                #[doc = "Stiffness matrix address (nflex x 1)."]
                (i32, i32, flex_stiffnessadr, nflex, (const 1)),
                #[doc = "First element edge id address (nflex x 1)."]
                (i32, i32, flex_elemedgeadr, nflex, (const 1)),
                #[doc = "First bending data address (nflex x 1)."]
                (i32, i32, flex_bendingadr, nflex, (const 1)),
                #[doc = "Plastic state address; -1: elastic (nflex x 1)."]
                (i32, i32, flex_plasticadr, nflex, (const 1)),
                #[doc = "Plastic state bits; 1: bend, 2: stretch (nflex x 1)."]
                (i32, i32, flex_plasticmode, nflex, (const 1)),
                #[doc = "Number of shells (nflex x 1)."]
                (i32, i32, flex_shellnum, nflex, (const 1)),
                #[doc = "First shell data address (nflex x 1)."]
                (i32, i32, flex_shelldataadr, nflex, (const 1)),
                #[doc = "Address in `flex_texcoord`; -1: none (nflex x 1)."]
                (i32, i32, flex_texcoordadr, nflex, (const 1)),
                #[doc = "Node body ids (nflexnode x 1)."]
                (i32, i32, flex_nodebodyid, nflexnode, (const 1)),
                #[doc = "Vertex body ids (nflexvert x 1)."]
                (i32, i32, flex_vertbodyid, nflexvert, (const 1)),
                #[doc = "Finite cell index for vertex; -1: none (nflexvert x 1)."]
                (i32, i32, flex_vertcell, nflexvert, (const 1)),
                #[doc = "Is finite cell empty (pruned) (nflexcell x 1)."]
                (bool, bool, flex_cellempty, nflexcell, (const 1)),
                #[doc = "Shell quad diagonal split (0:0-2, 1:1-3) (nflexcell x 1)."]
                (bool, bool, flex_cagediag, nflexcell, (const 1)),
                #[doc = "4 local cage node ids per bound vertex (nflexcagevert x 4)."]
                (i32, i32, flex_vertnode, nflexcagevert, (const 4)),
                #[doc = "4 linear cage weights per bound vertex (nflexcagevert x 4)."]
                (Real, real, flex_vertweight, nflexcagevert, (const 4)),
                #[doc = "Edge vertex ids (2 per edge) (nflexedge x 2)."]
                (i32, i32, flex_edge, nflexedge, (const 2)),
                #[doc = "Adjacent vertex ids (dim=2 only) (nflexedge x 2)."]
                (i32, i32, flex_edgeflap, nflexedge, (const 2)),
                #[doc = "Element vertex ids (dim+1 per elem) (nflexelemdata x 1)."]
                (i32, i32, flex_elem, nflexelemdata, (const 1)),
                #[doc = "Element texture coordinates (dim+1) (nflexelemdata x 1)."]
                (i32, i32, flex_elemtexcoord, nflexelemdata, (const 1)),
                #[doc = "Element edge ids (nflexelemedge x 1)."]
                (i32, i32, flex_elemedge, nflexelemedge, (const 1)),
                #[doc = "Element distance from surface, `3D` only (nflexelem x 1)."]
                (i32, i32, flex_elemlayer, nflexelem, (const 1)),
                #[doc = "Shell fragment vertex ids (dim per frag) (nflexshelldata x 1)."]
                (i32, i32, flex_shell, nflexshelldata, (const 1)),
                #[doc = "Vertex positions in local body frames (nflexvert x 3)."]
                (Real, real, flex_vert, nflexvert, (const 3)),
                #[doc = "Vertex positions in `qpos0` on [0, 1]^d (nflexvert x 3)."]
                (Real, real, flex_vert0, nflexvert, (const 3)),
                #[doc = "Node positions in local body frames (nflexnode x 3)."]
                (Real, real, flex_node, nflexnode, (const 3)),
                #[doc = "Cartesian node positions in `qpos0` (nflexnode x 3)."]
                (Real, real, flex_node0, nflexnode, (const 3)),
                #[doc = "Edge lengths in `qpos0` (nflexedge x 1)."]
                (Real, real, flexedge_length0, nflexedge, (const 1)),
                #[doc = "Edge inv. weight in `qpos0` (nflexedge x 1)."]
                (Real, real, flexedge_invweight0, nflexedge, (const 1)),
                #[doc = "Vertex contact quadrature weights (nflexvert x 1)."]
                (Real, real, flexvert_weight0, nflexvert, (const 1)),
                #[doc = "Element contact quadrature weights (nflexelem x 1)."]
                (Real, real, flexelem_weight0, nflexelem, (const 1)),
                #[doc = "Radius around primitive element (nflex x 1)."]
                (Real, real, flex_radius, nflex, (const 1)),
                #[doc = "Vertex bounding box half sizes in `qpos0` (nflex x 3)."]
                (Real, real, flex_size, nflex, (const 3)),
                #[doc = "Finite element stiffness matrix (nflexstiffness x 1)."]
                (Real, real, flex_stiffness, nflexstiffness, (const 1)),
                #[doc = "Bending stiffness (nflexbending x 1)."]
                (Real, real, flex_bending, nflexbending, (const 1)),
                #[doc = "Sparse factor order: vertex dof or -1 (`nefmCvert` x 1)."]
                (i32, i32, efmC_perm, nefmCvert, (const 1)),
                #[doc = "Rayleigh's damping coefficient (nflex x 1)."]
                (Real, real, flex_damping, nflex, (const 1)),
                #[doc = "Yield strain (stretch, bend); 0: elastic (nflex x 2)."]
                (Real, real, flex_yield, nflex, (const 2)),
                #[doc = "Edge stiffness (nflex x 1)."]
                (Real, real, flex_edgestiffness, nflex, (const 1)),
                #[doc = "Edge damping (nflex x 1)."]
                (Real, real, flex_edgedamping, nflex, (const 1)),
                #[doc = "0:none, 1:edges, 3:strain (nflex x 1)."]
                (i32, i32, flex_edgeequality, nflex, (const 1)),
                #[doc = "Are all vertices in the same body (nflex x 1)."]
                (bool, bool, flex_rigid, nflex, (const 1)),
                #[doc = "Are both edge vertices in same body (nflexedge x 1)."]
                (bool, bool, flexedge_rigid, nflexedge, (const 1)),
                #[doc = "Are all vertex coordinates (0,0,0) (nflex x 1)."]
                (bool, bool, flex_centered, nflex, (const 1)),
                #[doc = "Render flex skin with flat shading (nflex x 1)."]
                (bool, bool, flex_flatskin, nflex, (const 1)),
                #[doc = "Address of bvh root; -1: no bvh (nflex x 1)."]
                (i32, i32, flex_bvhadr, nflex, (const 1)),
                #[doc = "Number of bounding volumes (nflex x 1)."]
                (i32, i32, flex_bvhnum, nflex, (const 1)),
                #[doc = "Number of non-zeros in Jacobian row (nflexedge x 1)."]
                (i32, i32, flexedge_J_rownnz, nflexedge, (const 1)),
                #[doc = "Row start address in colind array (nflexedge x 1)."]
                (i32, i32, flexedge_J_rowadr, nflexedge, (const 1)),
                #[doc = "Column indices in sparse Jacobian (`nJfe` x 1)."]
                (i32, i32, flexedge_J_colind, nJfe, (const 1)),
                #[doc = "Rgba when material is omitted (nflex x 4)."]
                (f32, f32, flex_rgba, nflex, (const 4)),
                #[doc = "Vertex texture coordinates (nflextexcoord x 2)."]
                (f32, f32, flex_texcoord, nflextexcoord, (const 2)),
                #[doc = "First vertex address (nmesh x 1)."]
                (i32, i32, mesh_vertadr, nmesh, (const 1)),
                #[doc = "Number of vertices (nmesh x 1)."]
                (i32, i32, mesh_vertnum, nmesh, (const 1)),
                #[doc = "First face address (nmesh x 1)."]
                (i32, i32, mesh_faceadr, nmesh, (const 1)),
                #[doc = "Number of faces (nmesh x 1)."]
                (i32, i32, mesh_facenum, nmesh, (const 1)),
                #[doc = "Address of bvh root (nmesh x 1)."]
                (i32, i32, mesh_bvhadr, nmesh, (const 1)),
                #[doc = "Number of bvh (nmesh x 1)."]
                (i32, i32, mesh_bvhnum, nmesh, (const 1)),
                #[doc = "Address of octree root (nmesh x 1)."]
                (i32, i32, mesh_octadr, nmesh, (const 1)),
                #[doc = "Number of octree nodes (nmesh x 1)."]
                (i32, i32, mesh_octnum, nmesh, (const 1)),
                #[doc = "First normal address (nmesh x 1)."]
                (i32, i32, mesh_normaladr, nmesh, (const 1)),
                #[doc = "Number of normals (nmesh x 1)."]
                (i32, i32, mesh_normalnum, nmesh, (const 1)),
                #[doc = "Texcoord data address; -1: no texcoord (nmesh x 1)."]
                (i32, i32, mesh_texcoordadr, nmesh, (const 1)),
                #[doc = "Number of texcoord (nmesh x 1)."]
                (i32, i32, mesh_texcoordnum, nmesh, (const 1)),
                #[doc = "Graph data address; -1: no graph (nmesh x 1)."]
                (i32, i32, mesh_graphadr, nmesh, (const 1)),
                #[doc = "Hull vertex address; -1: no hull blocks (nmesh x 1)."]
                (i32, i32, mesh_hullvertadr, nmesh, (const 1)),
                #[doc = "Extremum vertices in 3x3x3 directions (nmesh x 27)."]
                (i32, i32, mesh_extrema, nmesh, (const 27)),
                #[doc = "Vertex positions for all meshes (nmeshvert x 3)."]
                (f32, f32, mesh_vert, nmeshvert, (const 3)),
                #[doc = "Normals for all meshes (nmeshnormal x 3)."]
                (f32, f32, mesh_normal, nmeshnormal, (const 3)),
                #[doc = "Vertex texcoords for all meshes (nmeshtexcoord x 2)."]
                (f32, f32, mesh_texcoord, nmeshtexcoord, (const 2)),
                #[doc = "Vertex face data (nmeshface x 3)."]
                (i32, i32, mesh_face, nmeshface, (const 3)),
                #[doc = "Normal face data (nmeshface x 3)."]
                (i32, i32, mesh_facenormal, nmeshface, (const 3)),
                #[doc = "Texture face data (nmeshface x 3)."]
                (i32, i32, mesh_facetexcoord, nmeshface, (const 3)),
                #[doc = "Convex graph data (nmeshgraph x 1)."]
                (i32, i32, mesh_graph, nmeshgraph, (const 1)),
                #[doc = "Hull vertex block [start, end) (nmeshhullvert x 2)."]
                (i32, i32, mesh_hullblk, nmeshhullvert, (const 2)),
                #[doc = "4-wide `SoA` neighbor coords (x4,y4,z4) (nmeshhullblk x 12)."]
                (f32, f32, mesh_hulledge_vert, nmeshhullblk, (const 12)),
                #[doc = "4-wide neighbor local ids (nmeshhullblk x 4)."]
                (i32, i32, mesh_hulledge_id, nmeshhullblk, (const 4)),
                #[doc = "Scaling applied to asset vertices (nmesh x 3)."]
                (Real, real, mesh_scale, nmesh, (const 3)),
                #[doc = "Translation applied to asset vertices (nmesh x 3)."]
                (Real, real, mesh_pos, nmesh, (const 3)),
                #[doc = "Rotation applied to asset vertices (nmesh x 4)."]
                (Real, real, mesh_quat, nmesh, (const 4)),
                #[doc = "Address of asset path for mesh; -1: none (nmesh x 1)."]
                (i32, i32, mesh_pathadr, nmesh, (const 1)),
                #[doc = "Number of polygons per mesh (nmesh x 1)."]
                (i32, i32, mesh_polynum, nmesh, (const 1)),
                #[doc = "First polygon address per mesh (nmesh x 1)."]
                (i32, i32, mesh_polyadr, nmesh, (const 1)),
                #[doc = "All polygon normals (nmeshpoly x 3)."]
                (Real, real, mesh_polynormal, nmeshpoly, (const 3)),
                #[doc = "Polygon vertex start address (nmeshpoly x 1)."]
                (i32, i32, mesh_polyvertadr, nmeshpoly, (const 1)),
                #[doc = "Number of vertices per polygon (nmeshpoly x 1)."]
                (i32, i32, mesh_polyvertnum, nmeshpoly, (const 1)),
                #[doc = "All polygon vertices (nmeshpolyvert x 1)."]
                (i32, i32, mesh_polyvert, nmeshpolyvert, (const 1)),
                #[doc = "First polygon address per vertex (nmeshvert x 1)."]
                (i32, i32, mesh_polymapadr, nmeshvert, (const 1)),
                #[doc = "Number of polygons per vertex (nmeshvert x 1)."]
                (i32, i32, mesh_polymapnum, nmeshvert, (const 1)),
                #[doc = "Vertex to polygon map (nmeshpolymap x 1)."]
                (i32, i32, mesh_polymap, nmeshpolymap, (const 1)),
                #[doc = "Skin material id; -1: none (nskin x 1)."]
                (i32, i32, skin_matid, nskin, (const 1)),
                #[doc = "Group for visibility (nskin x 1)."]
                (i32, i32, skin_group, nskin, (const 1)),
                #[doc = "Skin rgba (nskin x 4)."]
                (f32, f32, skin_rgba, nskin, (const 4)),
                #[doc = "Inflate skin in normal direction (nskin x 1)."]
                (f32, f32, skin_inflate, nskin, (const 1)),
                #[doc = "First vertex address (nskin x 1)."]
                (i32, i32, skin_vertadr, nskin, (const 1)),
                #[doc = "Number of vertices (nskin x 1)."]
                (i32, i32, skin_vertnum, nskin, (const 1)),
                #[doc = "Texcoord data address; -1: no texcoord (nskin x 1)."]
                (i32, i32, skin_texcoordadr, nskin, (const 1)),
                #[doc = "First face address (nskin x 1)."]
                (i32, i32, skin_faceadr, nskin, (const 1)),
                #[doc = "Number of faces (nskin x 1)."]
                (i32, i32, skin_facenum, nskin, (const 1)),
                #[doc = "First bone in skin (nskin x 1)."]
                (i32, i32, skin_boneadr, nskin, (const 1)),
                #[doc = "Number of bones in skin (nskin x 1)."]
                (i32, i32, skin_bonenum, nskin, (const 1)),
                #[doc = "Vertex positions for all skin meshes (nskinvert x 3)."]
                (f32, f32, skin_vert, nskinvert, (const 3)),
                #[doc = "Vertex texcoords for all skin meshes (nskintexvert x 2)."]
                (f32, f32, skin_texcoord, nskintexvert, (const 2)),
                #[doc = "Triangle faces for all skin meshes (nskinface x 3)."]
                (i32, i32, skin_face, nskinface, (const 3)),
                #[doc = "First vertex in each bone (nskinbone x 1)."]
                (i32, i32, skin_bonevertadr, nskinbone, (const 1)),
                #[doc = "Number of vertices in each bone (nskinbone x 1)."]
                (i32, i32, skin_bonevertnum, nskinbone, (const 1)),
                #[doc = "Bind pos of each bone (nskinbone x 3)."]
                (f32, f32, skin_bonebindpos, nskinbone, (const 3)),
                #[doc = "Bind quat of each bone (nskinbone x 4)."]
                (f32, f32, skin_bonebindquat, nskinbone, (const 4)),
                #[doc = "Body id of each bone (nskinbone x 1)."]
                (i32, i32, skin_bonebodyid, nskinbone, (const 1)),
                #[doc = "Mesh ids of vertices in each bone (nskinbonevert x 1)."]
                (i32, i32, skin_bonevertid, nskinbonevert, (const 1)),
                #[doc = "Weights of vertices in each bone (nskinbonevert x 1)."]
                (f32, f32, skin_bonevertweight, nskinbonevert, (const 1)),
                #[doc = "Address of asset path for skin; -1: none (nskin x 1)."]
                (i32, i32, skin_pathadr, nskin, (const 1)),
                #[doc = "(x, y, `z_top`, `z_bottom`) (nhfield x 4)."]
                (Real, real, hfield_size, nhfield, (const 4)),
                #[doc = "Number of rows in grid (nhfield x 1)."]
                (i32, i32, hfield_nrow, nhfield, (const 1)),
                #[doc = "Number of columns in grid (nhfield x 1)."]
                (i32, i32, hfield_ncol, nhfield, (const 1)),
                #[doc = "Address in `hfield_data` (nhfield x 1)."]
                (i32, i32, hfield_adr, nhfield, (const 1)),
                #[doc = "Elevation data (nhfielddata x 1)."]
                (f32, f32, hfield_data, nhfielddata, (const 1)),
                #[doc = "Address of hfield asset path; -1: none (nhfield x 1)."]
                (i32, i32, hfield_pathadr, nhfield, (const 1)),
                #[doc = "Texture type (`mjtTexture`) (ntex x 1)."]
                (i32, i32, tex_type, ntex, (const 1)),
                #[doc = "Texture colorspace (`mjtColorSpace`) (ntex x 1)."]
                (i32, i32, tex_colorspace, ntex, (const 1)),
                #[doc = "Number of rows in texture image (ntex x 1)."]
                (i32, i32, tex_height, ntex, (const 1)),
                #[doc = "Number of columns in texture image (ntex x 1)."]
                (i32, i32, tex_width, ntex, (const 1)),
                #[doc = "Number of channels in texture image (ntex x 1)."]
                (i32, i32, tex_nchannel, ntex, (const 1)),
                #[doc = "Start address in `tex_data` (ntex x 1)."]
                (MjSize, mjsize, tex_adr, ntex, (const 1)),
                #[doc = "Pixel values (ntexdata x 1)."]
                (u8, u8, tex_data, ntexdata, (const 1)),
                #[doc = "Address of texture asset path; -1: none (ntex x 1)."]
                (i32, i32, tex_pathadr, ntex, (const 1)),
                #[doc = "Content type address in paths; -1: none (ntex x 1)."]
                (i32, i32, tex_contenttypeadr, ntex, (const 1)),
                #[doc = "Indices of textures; -1: none (nmat x `mjNTEXROLE`)."]
                (i32, i32, mat_texid, nmat, (const $crate::enums::MJ_NTEXROLE)),
                #[doc = "Make texture cube uniform (nmat x 1)."]
                (bool, bool, mat_texuniform, nmat, (const 1)),
                #[doc = "Texture repetition for 2d mapping (nmat x 2)."]
                (f32, f32, mat_texrepeat, nmat, (const 2)),
                #[doc = "Emission (x rgb) (nmat x 1)."]
                (f32, f32, mat_emission, nmat, (const 1)),
                #[doc = "Specular (x white) (nmat x 1)."]
                (f32, f32, mat_specular, nmat, (const 1)),
                #[doc = "Shininess coef (nmat x 1)."]
                (f32, f32, mat_shininess, nmat, (const 1)),
                #[doc = "Reflectance (0: disable) (nmat x 1)."]
                (f32, f32, mat_reflectance, nmat, (const 1)),
                #[doc = "Metallic coef (nmat x 1)."]
                (f32, f32, mat_metallic, nmat, (const 1)),
                #[doc = "Roughness coef (nmat x 1)."]
                (f32, f32, mat_roughness, nmat, (const 1)),
                #[doc = "Rgba (nmat x 4)."]
                (f32, f32, mat_rgba, nmat, (const 4)),
                #[doc = "Contact dimensionality (npair x 1)."]
                (i32, i32, pair_dim, npair, (const 1)),
                #[doc = "Id of geom1 (npair x 1)."]
                (i32, i32, pair_geom1, npair, (const 1)),
                #[doc = "Id of geom2 (npair x 1)."]
                (i32, i32, pair_geom2, npair, (const 1)),
                #[doc = "Body1 << 16 + body2 (npair x 1)."]
                (i32, i32, pair_signature, npair, (const 1)),
                #[doc = "Solver reference: contact normal (npair x `mjNREF`)."]
                (Real, real, pair_solref, npair, (const $crate::scalar::MJ_NREF)),
                #[doc = "Solver reference: contact friction (npair x `mjNREF`)."]
                (Real, real, pair_solreffriction, npair, (const $crate::scalar::MJ_NREF)),
                #[doc = "Solver impedance: contact (npair x `mjNIMP`)."]
                (Real, real, pair_solimp, npair, (const $crate::scalar::MJ_NIMP)),
                #[doc = "Geometric inflation for contact (npair x 1)."]
                (Real, real, pair_margin, npair, (const 1)),
                #[doc = "Additional contact detection buffer (npair x 1)."]
                (Real, real, pair_gap, npair, (const 1)),
                #[doc = "Adhesive force of contacts (npair x 1)."]
                (Real, real, pair_adhesion, npair, (const 1)),
                #[doc = "Tangent1, 2, spin, roll1, 2 (npair x 5)."]
                (Real, real, pair_friction, npair, (const 5)),
                #[doc = "Body1 << 16 + body2 (nexclude x 1)."]
                (i32, i32, exclude_signature, nexclude, (const 1)),
                #[doc = "Constraint type (`mjtEq`) (neq x 1)."]
                (i32, i32, eq_type, neq, (const 1)),
                #[doc = "Id of object 1 (neq x 1)."]
                (i32, i32, eq_obj1id, neq, (const 1)),
                #[doc = "Id of object 2 (neq x 1)."]
                (i32, i32, eq_obj2id, neq, (const 1)),
                #[doc = "Type of both objects (`mjtObj`) (neq x 1)."]
                (i32, i32, eq_objtype, neq, (const 1)),
                #[doc = "Initial enable/disable constraint state (neq x 1)."]
                (bool, bool, eq_active0, neq, (const 1)),
                #[doc = "Constraint solver reference (neq x `mjNREF`)."]
                (Real, real, eq_solref, neq, (const $crate::scalar::MJ_NREF)),
                #[doc = "Constraint solver impedance (neq x `mjNIMP`)."]
                (Real, real, eq_solimp, neq, (const $crate::scalar::MJ_NIMP)),
                #[doc = "Numeric data for constraint (neq x `mjNEQDATA`)."]
                (Real, real, eq_data, neq, (const $crate::scalar::MJ_NEQDATA)),
                #[doc = "Type of tendon (`mjtTendon`) (ntendon x 1)."]
                (i32, i32, tendon_type, ntendon, (const 1)),
                #[doc = "Address of first object in tendon's path (ntendon x 1)."]
                (i32, i32, tendon_adr, ntendon, (const 1)),
                #[doc = "Number of objects in tendon's path (ntendon x 1)."]
                (i32, i32, tendon_num, ntendon, (const 1)),
                #[doc = "Material id for rendering (ntendon x 1)."]
                (i32, i32, tendon_matid, ntendon, (const 1)),
                #[doc = "Actuator contributing damping / armature (ntendon x 1)."]
                (i32, i32, tendon_actuatorid, ntendon, (const 1)),
                #[doc = "Group for visibility (ntendon x 1)."]
                (i32, i32, tendon_group, ntendon, (const 1)),
                #[doc = "Start addr in plastic state (-1: none) (ntendon x 1)."]
                (i32, i32, tendon_plasticadr, ntendon, (const 1)),
                #[doc = "Number of trees along tendon's path (ntendon x 1)."]
                (i32, i32, tendon_treenum, ntendon, (const 1)),
                #[doc = "First two trees along tendon's path (ntendon x 2)."]
                (i32, i32, tendon_treeid, ntendon, (const 2)),
                #[doc = "Number of non-zeros in Jacobian row (ntendon x 1)."]
                (i32, i32, ten_J_rownnz, ntendon, (const 1)),
                #[doc = "Row start address in colind array (ntendon x 1)."]
                (i32, i32, ten_J_rowadr, ntendon, (const 1)),
                #[doc = "Column indices in sparse Jacobian (`nJten` x 1)."]
                (i32, i32, ten_J_colind, nJten, (const 1)),
                #[doc = "Does tendon have length limits (ntendon x 1)."]
                (bool, bool, tendon_limited, ntendon, (const 1)),
                #[doc = "Does tendon have actuator force limits (ntendon x 1)."]
                (bool, bool, tendon_actfrclimited, ntendon, (const 1)),
                #[doc = "Width for rendering (ntendon x 1)."]
                (Real, real, tendon_width, ntendon, (const 1)),
                #[doc = "Constraint solver reference: limit (ntendon x `mjNREF`)."]
                (Real, real, tendon_solref_lim, ntendon, (const $crate::scalar::MJ_NREF)),
                #[doc = "Constraint solver impedance: limit (ntendon x `mjNIMP`)."]
                (Real, real, tendon_solimp_lim, ntendon, (const $crate::scalar::MJ_NIMP)),
                #[doc = "Constraint solver reference: friction (ntendon x `mjNREF`)."]
                (Real, real, tendon_solref_fri, ntendon, (const $crate::scalar::MJ_NREF)),
                #[doc = "Constraint solver impedance: friction (ntendon x `mjNIMP`)."]
                (Real, real, tendon_solimp_fri, ntendon, (const $crate::scalar::MJ_NIMP)),
                #[doc = "Tendon length limits (ntendon x 2)."]
                (Real, real, tendon_range, ntendon, (const 2)),
                #[doc = "Range of total actuator force (ntendon x 2)."]
                (Real, real, tendon_actfrcrange, ntendon, (const 2)),
                #[doc = "Min distance for limit detection (ntendon x 1)."]
                (Real, real, tendon_margin, ntendon, (const 1)),
                #[doc = "Linear stiffness coefficient (ntendon x 1)."]
                (Real, real, tendon_stiffness, ntendon, (const 1)),
                #[doc = "High-order stiffness coefficients (ntendon x `mjNPOLY`)."]
                (Real, real, tendon_stiffnesspoly, ntendon, (const $crate::scalar::MJ_NPOLY)),
                #[doc = "Linear damping coefficient (ntendon x 1)."]
                (Real, real, tendon_damping, ntendon, (const 1)),
                #[doc = "High-order damping coefficients (ntendon x `mjNPOLY`)."]
                (Real, real, tendon_dampingpoly, ntendon, (const $crate::scalar::MJ_NPOLY)),
                #[doc = "Inertia associated with tendon velocity (ntendon x 1)."]
                (Real, real, tendon_armature, ntendon, (const 1)),
                #[doc = "Loss due to friction (ntendon x 1)."]
                (Real, real, tendon_frictionloss, ntendon, (const 1)),
                #[doc = "Spring resting length range (ntendon x 2)."]
                (Real, real, tendon_lengthspring, ntendon, (const 2)),
                #[doc = "Plastic yield threshold (ntendon x 1)."]
                (Real, real, tendon_springyield, ntendon, (const 1)),
                #[doc = "Tendon length in `qpos0` (ntendon x 1)."]
                (Real, real, tendon_length0, ntendon, (const 1)),
                #[doc = "Inv. weight in `qpos0` (ntendon x 1)."]
                (Real, real, tendon_invweight0, ntendon, (const 1)),
                #[doc = "User data (ntendon x `nuser_tendon`)."]
                (Real, real, tendon_user, ntendon, (dyn nuser_tendon, 1)),
                #[doc = "Rgba when material is omitted (ntendon x 4)."]
                (f32, f32, tendon_rgba, ntendon, (const 4)),
                #[doc = "Wrap object type (`mjtWrap`) (nwrap x 1)."]
                (i32, i32, wrap_type, nwrap, (const 1)),
                #[doc = "Object id: geom, site, joint (nwrap x 1)."]
                (i32, i32, wrap_objid, nwrap, (const 1)),
                #[doc = "Divisor, coef, site id, winding (nwrap x 1)."]
                (Real, real, wrap_prm, nwrap, (const 1)),
                #[doc = "Transmission type (`mjtTrn`) (nactuator x 1)."]
                (i32, i32, actuator_trntype, nactuator, (const 1)),
                #[doc = "Dynamics type (`mjtDyn`) (nactuator x 1)."]
                (i32, i32, actuator_dyntype, nactuator, (const 1)),
                #[doc = "Gain type (`mjtGain`) (nactuator x 1)."]
                (i32, i32, actuator_gaintype, nactuator, (const 1)),
                #[doc = "Bias type (`mjtBias`) (nactuator x 1)."]
                (i32, i32, actuator_biastype, nactuator, (const 1)),
                #[doc = "Address of first control (nactuator x 1)."]
                (i32, i32, actuator_ctrladr, nactuator, (const 1)),
                #[doc = "Number of controls (nactuator x 1)."]
                (i32, i32, actuator_ctrlnum, nactuator, (const 1)),
                #[doc = "Input signature, scoped by gaintype (nactuator x 1)."]
                (i32, i32, actuator_ctrlspec, nactuator, (const 1)),
                #[doc = "Address of first force output (nactuator x 1)."]
                (i32, i32, actuator_outadr, nactuator, (const 1)),
                #[doc = "Number of force outputs, from trntype (nactuator x 1)."]
                (i32, i32, actuator_outnum, nactuator, (const 1)),
                #[doc = "First activation address; -1: stateless (nactuator x 1)."]
                (i32, i32, actuator_actadr, nactuator, (const 1)),
                #[doc = "Number of activation variables (nactuator x 1)."]
                (i32, i32, actuator_actnum, nactuator, (const 1)),
                #[doc = "Transmission id: joint, tendon, site (nactuator x 2)."]
                (i32, i32, actuator_trnid, nactuator, (const 2)),
                #[doc = "Crank length for slider-crank (nactuator x 1)."]
                (Real, real, actuator_cranklength, nactuator, (const 1)),
                #[doc = "Dynamics parameters (nactuator x `mjNDYN`)."]
                (Real, real, actuator_dynprm, nactuator, (const $crate::scalar::MJ_NDYN)),
                #[doc = "Gain parameters (nactuator x `mjNGAIN`)."]
                (Real, real, actuator_gainprm, nactuator, (const $crate::scalar::MJ_NGAIN)),
                #[doc = "Bias parameters (nactuator x `mjNBIAS`)."]
                (Real, real, actuator_biasprm, nactuator, (const $crate::scalar::MJ_NBIAS)),
                #[doc = "Is activation limited (nactuator x 1)."]
                (bool, bool, actuator_actlimited, nactuator, (const 1)),
                #[doc = "Range of activations (nactuator x 2)."]
                (Real, real, actuator_actrange, nactuator, (const 2)),
                #[doc = "Step activation before force (nactuator x 1)."]
                (bool, bool, actuator_actearly, nactuator, (const 1)),
                #[doc = "History buffer: [nsample, interp] (nactuator x 2)."]
                (i32, i32, actuator_history, nactuator, (const 2)),
                #[doc = "Address in history buffer; -1: none (nactuator x 1)."]
                (i32, i32, actuator_historyadr, nactuator, (const 1)),
                #[doc = "Delay time in seconds; 0: no delay (nactuator x 1)."]
                (Real, real, actuator_delay, nactuator, (const 1)),
                #[doc = "Linear damping coefficient (nactuator x 1)."]
                (Real, real, actuator_damping, nactuator, (const 1)),
                #[doc = "High-order damping coefficients (nactuator x `mjNPOLY`)."]
                (Real, real, actuator_dampingpoly, nactuator, (const $crate::scalar::MJ_NPOLY)),
                #[doc = "Armature added to target (joint, tendon) (nactuator x 1)."]
                (Real, real, actuator_armature, nactuator, (const 1)),
                #[doc = "Group for visibility (nactuator x 1)."]
                (i32, i32, actuator_group, nactuator, (const 1)),
                #[doc = "User data (nactuator x `nuser_actuator`)."]
                (Real, real, actuator_user, nactuator, (dyn nuser_actuator, 1)),
                #[doc = "Plugin instance id; -1: not a plugin (nactuator x 1)."]
                (i32, i32, actuator_plugin, nactuator, (const 1)),
                #[doc = "Is force limited (nactuator x 1)."]
                (bool, bool, actuator_forcelimited, nactuator, (const 1)),
                #[doc = "Range of forces (nactuator x 2)."]
                (Real, real, actuator_forcerange, nactuator, (const 2)),
                #[doc = "Is control limited (nu x 1)."]
                (bool, bool, actuator_ctrllimited, nu, (const 1)),
                #[doc = "Range of controls (nu x 2)."]
                (Real, real, actuator_ctrlrange, nu, (const 2)),
                #[doc = "Scale length and transmitted force (nout x 6)."]
                (Real, real, actuator_gear, nout, (const 6)),
                #[doc = "Acceleration from unit force in `qpos0` (nout x 1)."]
                (Real, real, actuator_acc0, nout, (const 1)),
                #[doc = "Actuator length in `qpos0` (nout x 1)."]
                (Real, real, actuator_length0, nout, (const 1)),
                #[doc = "Feasible actuator length range (nout x 2)."]
                (Real, real, actuator_lengthrange, nout, (const 2)),
                #[doc = "Sensor type (`mjtSensor`) (nsensor x 1)."]
                (i32, i32, sensor_type, nsensor, (const 1)),
                #[doc = "Numeric data type (`mjtDataType`) (nsensor x 1)."]
                (i32, i32, sensor_datatype, nsensor, (const 1)),
                #[doc = "Required compute stage (`mjtStage`) (nsensor x 1)."]
                (i32, i32, sensor_needstage, nsensor, (const 1)),
                #[doc = "Type of sensorized object (`mjtObj`) (nsensor x 1)."]
                (i32, i32, sensor_objtype, nsensor, (const 1)),
                #[doc = "Id of sensorized object (nsensor x 1)."]
                (i32, i32, sensor_objid, nsensor, (const 1)),
                #[doc = "Type of reference frame (`mjtObj`) (nsensor x 1)."]
                (i32, i32, sensor_reftype, nsensor, (const 1)),
                #[doc = "Id of reference frame; -1: global frame (nsensor x 1)."]
                (i32, i32, sensor_refid, nsensor, (const 1)),
                #[doc = "Sensor parameters (nsensor x `mjNSENS`)."]
                (i32, i32, sensor_intprm, nsensor, (const $crate::scalar::MJ_NSENS)),
                #[doc = "Number of scalar outputs (nsensor x 1)."]
                (i32, i32, sensor_dim, nsensor, (const 1)),
                #[doc = "Address in sensor array (nsensor x 1)."]
                (i32, i32, sensor_adr, nsensor, (const 1)),
                #[doc = "Cutoff for real and positive; 0: ignore (nsensor x 1)."]
                (Real, real, sensor_cutoff, nsensor, (const 1)),
                #[doc = "Noise standard deviation (nsensor x 1)."]
                (Real, real, sensor_noise, nsensor, (const 1)),
                #[doc = "History buffer: [nsample, interp] (nsensor x 2)."]
                (i32, i32, sensor_history, nsensor, (const 2)),
                #[doc = "Address in history buffer; -1: none (nsensor x 1)."]
                (i32, i32, sensor_historyadr, nsensor, (const 1)),
                #[doc = "Delay time in seconds; 0: no delay (nsensor x 1)."]
                (Real, real, sensor_delay, nsensor, (const 1)),
                #[doc = "Interval: [period, phase] in seconds (nsensor x 2)."]
                (Real, real, sensor_interval, nsensor, (const 2)),
                #[doc = "User data (nsensor x `nuser_sensor`)."]
                (Real, real, sensor_user, nsensor, (dyn nuser_sensor, 1)),
                #[doc = "Plugin instance id; -1: not a plugin (nsensor x 1)."]
                (i32, i32, sensor_plugin, nsensor, (const 1)),
                #[doc = "Globally registered plugin slot number (nplugin x 1)."]
                (i32, i32, plugin, nplugin, (const 1)),
                #[doc = "Address in the plugin state array (nplugin x 1)."]
                (i32, i32, plugin_stateadr, nplugin, (const 1)),
                #[doc = "Number of states in the plugin instance (nplugin x 1)."]
                (i32, i32, plugin_statenum, nplugin, (const 1)),
                #[doc = "Config attributes of plugin instances (npluginattr x 1)."]
                (u8, char, plugin_attr, npluginattr, (const 1)),
                #[doc = "Address to each instance's config attrib (nplugin x 1)."]
                (i32, i32, plugin_attradr, nplugin, (const 1)),
                #[doc = "Address of field in `numeric_data` (nnumeric x 1)."]
                (i32, i32, numeric_adr, nnumeric, (const 1)),
                #[doc = "Size of numeric field (nnumeric x 1)."]
                (i32, i32, numeric_size, nnumeric, (const 1)),
                #[doc = "Array of all numeric fields (nnumericdata x 1)."]
                (Real, real, numeric_data, nnumericdata, (const 1)),
                #[doc = "Address of text in `text_data` (ntext x 1)."]
                (i32, i32, text_adr, ntext, (const 1)),
                #[doc = "Size of text field (strlen+1) (ntext x 1)."]
                (i32, i32, text_size, ntext, (const 1)),
                #[doc = "Array of all text fields (0-terminated) (ntextdata x 1)."]
                (u8, char, text_data, ntextdata, (const 1)),
                #[doc = "Address of tuple in `tuple_obj*` (ntuple x 1)."]
                (i32, i32, tuple_adr, ntuple, (const 1)),
                #[doc = "Number of objects in tuple (ntuple x 1)."]
                (i32, i32, tuple_size, ntuple, (const 1)),
                #[doc = "Array of object types in all tuples (ntupledata x 1)."]
                (i32, i32, tuple_objtype, ntupledata, (const 1)),
                #[doc = "Array of object ids in all tuples (ntupledata x 1)."]
                (i32, i32, tuple_objid, ntupledata, (const 1)),
                #[doc = "Array of object params in all tuples (ntupledata x 1)."]
                (Real, real, tuple_objprm, ntupledata, (const 1)),
                #[doc = "Key time (nkey x 1)."]
                (Real, real, key_time, nkey, (const 1)),
                #[doc = "Key position (nkey x nq)."]
                (Real, real, key_qpos, nkey, (dyn nq, 1)),
                #[doc = "Key velocity (nkey x nv)."]
                (Real, real, key_qvel, nkey, (dyn nv, 1)),
                #[doc = "Key activation (nkey x na)."]
                (Real, real, key_act, nkey, (dyn na, 1)),
                #[doc = "Key mocap position (nkey x nmocap*3)."]
                (Real, real, key_mpos, nkey, (dyn nmocap, 3)),
                #[doc = "Key mocap quaternion (nkey x nmocap*4)."]
                (Real, real, key_mquat, nkey, (dyn nmocap, 4)),
                #[doc = "Key control (nkey x nu)."]
                (Real, real, key_ctrl, nkey, (dyn nu, 1)),
                #[doc = "Key plastic state (nkey x nplastic)."]
                (Real, real, key_plastic, nkey, (dyn nplastic, 1)),
                #[doc = "Body name pointers (nbody x 1)."]
                (i32, i32, name_bodyadr, nbody, (const 1)),
                #[doc = "Joint name pointers (njnt x 1)."]
                (i32, i32, name_jntadr, njnt, (const 1)),
                #[doc = "Geom name pointers (ngeom x 1)."]
                (i32, i32, name_geomadr, ngeom, (const 1)),
                #[doc = "Site name pointers (nsite x 1)."]
                (i32, i32, name_siteadr, nsite, (const 1)),
                #[doc = "Camera name pointers (ncam x 1)."]
                (i32, i32, name_camadr, ncam, (const 1)),
                #[doc = "Light name pointers (nlight x 1)."]
                (i32, i32, name_lightadr, nlight, (const 1)),
                #[doc = "Flex name pointers (nflex x 1)."]
                (i32, i32, name_flexadr, nflex, (const 1)),
                #[doc = "Mesh name pointers (nmesh x 1)."]
                (i32, i32, name_meshadr, nmesh, (const 1)),
                #[doc = "Skin name pointers (nskin x 1)."]
                (i32, i32, name_skinadr, nskin, (const 1)),
                #[doc = "Hfield name pointers (nhfield x 1)."]
                (i32, i32, name_hfieldadr, nhfield, (const 1)),
                #[doc = "Texture name pointers (ntex x 1)."]
                (i32, i32, name_texadr, ntex, (const 1)),
                #[doc = "Material name pointers (nmat x 1)."]
                (i32, i32, name_matadr, nmat, (const 1)),
                #[doc = "Geom pair name pointers (npair x 1)."]
                (i32, i32, name_pairadr, npair, (const 1)),
                #[doc = "Exclude name pointers (nexclude x 1)."]
                (i32, i32, name_excludeadr, nexclude, (const 1)),
                #[doc = "Equality constraint name pointers (neq x 1)."]
                (i32, i32, name_eqadr, neq, (const 1)),
                #[doc = "Tendon name pointers (ntendon x 1)."]
                (i32, i32, name_tendonadr, ntendon, (const 1)),
                #[doc = "Actuator name pointers (nactuator x 1)."]
                (i32, i32, name_actuatoradr, nactuator, (const 1)),
                #[doc = "Sensor name pointers (nsensor x 1)."]
                (i32, i32, name_sensoradr, nsensor, (const 1)),
                #[doc = "Numeric name pointers (nnumeric x 1)."]
                (i32, i32, name_numericadr, nnumeric, (const 1)),
                #[doc = "Text name pointers (ntext x 1)."]
                (i32, i32, name_textadr, ntext, (const 1)),
                #[doc = "Tuple name pointers (ntuple x 1)."]
                (i32, i32, name_tupleadr, ntuple, (const 1)),
                #[doc = "Keyframe name pointers (nkey x 1)."]
                (i32, i32, name_keyadr, nkey, (const 1)),
                #[doc = "Plugin instance name pointers (nplugin x 1)."]
                (i32, i32, name_pluginadr, nplugin, (const 1)),
                #[doc = "Names of all objects, 0-terminated (nnames x 1)."]
                (u8, char, names, nnames, (const 1)),
                #[doc = "Internal hash map of names (`nnames_map` x 1)."]
                (i32, i32, names_map, nnames_map, (const 1)),
                #[doc = "Resolved paths to assets, 0-terminated (npaths x 1)."]
                (u8, char, paths, npaths, (const 1)),
                #[doc = "Body-dof: non-zeros in each row (nbody x 1)."]
                (i32, i32, B_rownnz, nbody, (const 1)),
                #[doc = "Body-dof: row addresses (nbody x 1)."]
                (i32, i32, B_rowadr, nbody, (const 1)),
                #[doc = "Body-dof: column indices (`nB` x 1)."]
                (i32, i32, B_colind, nB, (const 1)),
                #[doc = "Reduced inertia: non-zeros in each row (nv x 1)."]
                (i32, i32, M_rownnz, nv, (const 1)),
                #[doc = "Reduced inertia: row addresses (nv x 1)."]
                (i32, i32, M_rowadr, nv, (const 1)),
                #[doc = "Reduced inertia: column indices (`nC` x 1)."]
                (i32, i32, M_colind, nC, (const 1)),
                #[doc = "Index mapping from `qM` to M (`nC` x 1)."]
                (i32, i32, mapM2M, nC, (const 1)),
                #[doc = "Full inertia: non-zeros in each row (nv x 1)."]
                (i32, i32, D_rownnz, nv, (const 1)),
                #[doc = "Full inertia: row addresses (nv x 1)."]
                (i32, i32, D_rowadr, nv, (const 1)),
                #[doc = "Full inertia: index of diagonal element (nv x 1)."]
                (i32, i32, D_diag, nv, (const 1)),
                #[doc = "Full inertia: column indices (`nD` x 1)."]
                (i32, i32, D_colind, nD, (const 1)),
                #[doc = "Index mapping from M to D (`nD` x 1)."]
                (i32, i32, mapM2D, nD, (const 1)),
                #[doc = "Index mapping from D to M (`nC` x 1)."]
                (i32, i32, mapD2M, nC, (const 1)),
            ]
        }
    };
}

/// Invoke `$mac!` with both `ptrs: [...]` (100) and `arena_ptrs: [...]` (79).
#[macro_export]
macro_rules! mjdata_all_pointers {
    ($mac:ident) => {
        $mac! {
            ptrs: [
                #[doc = "Position (nq x 1)."]
                (Real, real, qpos, nq, 1),
                #[doc = "Velocity (nv x 1)."]
                (Real, real, qvel, nv, 1),
                #[doc = "Actuator activation (na x 1)."]
                (Real, real, act, na, 1),
                #[doc = "History buffer (nhistory x 1)."]
                (Real, real, history, nhistory, 1),
                #[doc = "Plastic state (nplastic x 1)."]
                (Real, real, plastic, nplastic, 1),
                #[doc = "Acceleration used for warmstart (nv x 1)."]
                (Real, real, qacc_warmstart, nv, 1),
                #[doc = "Plugin state (npluginstate x 1)."]
                (Real, real, plugin_state, npluginstate, 1),
                #[doc = "Control (nu x 1)."]
                (Real, real, ctrl, nu, 1),
                #[doc = "Applied generalized force (nv x 1)."]
                (Real, real, qfrc_applied, nv, 1),
                #[doc = "Applied Cartesian force/torque (nbody x 6)."]
                (Real, real, xfrc_applied, nbody, 6),
                #[doc = "Enable/disable constraints (neq x 1)."]
                (bool, bool, eq_active, neq, 1),
                #[doc = "Positions of mocap bodies (nmocap x 3)."]
                (Real, real, mocap_pos, nmocap, 3),
                #[doc = "Orientations of mocap bodies (nmocap x 4)."]
                (Real, real, mocap_quat, nmocap, 4),
                #[doc = "Acceleration (nv x 1)."]
                (Real, real, qacc, nv, 1),
                #[doc = "Time-derivative of actuator activation (na x 1)."]
                (Real, real, act_dot, na, 1),
                #[doc = "User data, not touched by engine (nuserdata x 1)."]
                (Real, real, userdata, nuserdata, 1),
                #[doc = "Sensor data array (nsensordata x 1)."]
                (Real, real, sensordata, nsensordata, 1),
                #[doc = "<0: awake; >=0: index cycle of sleeping trees (ntree x 1)."]
                (i32, i32, tree_asleep, ntree, 1),
                #[doc = "Copy of m->plugin, required for deletion (nplugin x 1)."]
                (i32, i32, plugin, nplugin, 1),
                #[doc = "Pointer to plugin-managed data structure (nplugin x 1)."]
                (usize, usize, plugin_data, nplugin, 1),
                #[doc = "Cartesian position of body frame (nbody x 3)."]
                (Real, real, xpos, nbody, 3),
                #[doc = "Cartesian orientation of body frame (nbody x 4)."]
                (Real, real, xquat, nbody, 4),
                #[doc = "Cartesian orientation of body frame (nbody x 9)."]
                (Real, real, xmat, nbody, 9),
                #[doc = "Cartesian position of body com (nbody x 3)."]
                (Real, real, xipos, nbody, 3),
                #[doc = "Cartesian orientation of body inertia (nbody x 4)."]
                (Real, real, xiquat, nbody, 4),
                #[doc = "Cartesian orientation of body inertia (nbody x 9)."]
                (Real, real, ximat, nbody, 9),
                #[doc = "Cartesian position of joint anchor (njnt x 3)."]
                (Real, real, xanchor, njnt, 3),
                #[doc = "Cartesian joint axis (njnt x 3)."]
                (Real, real, xaxis, njnt, 3),
                #[doc = "Cartesian geom position (ngeom x 3)."]
                (Real, real, geom_xpos, ngeom, 3),
                #[doc = "Cartesian geom orientation (ngeom x 4)."]
                (Real, real, geom_xquat, ngeom, 4),
                #[doc = "Cartesian geom orientation (ngeom x 9)."]
                (Real, real, geom_xmat, ngeom, 9),
                #[doc = "Cartesian site position (nsite x 3)."]
                (Real, real, site_xpos, nsite, 3),
                #[doc = "Cartesian site orientation (nsite x 4)."]
                (Real, real, site_xquat, nsite, 4),
                #[doc = "Cartesian site orientation (nsite x 9)."]
                (Real, real, site_xmat, nsite, 9),
                #[doc = "Cartesian camera position (ncam x 3)."]
                (Real, real, cam_xpos, ncam, 3),
                #[doc = "Cartesian camera orientation (ncam x 9)."]
                (Real, real, cam_xmat, ncam, 9),
                #[doc = "Cartesian light position (nlight x 3)."]
                (Real, real, light_xpos, nlight, 3),
                #[doc = "Cartesian light direction (nlight x 3)."]
                (Real, real, light_xdir, nlight, 3),
                #[doc = "Center of mass of each subtree (nbody x 3)."]
                (Real, real, subtree_com, nbody, 3),
                #[doc = "Com-based motion axis of each dof (rot:lin) (nv x 6)."]
                (Real, real, cdof, nv, 6),
                #[doc = "Com-based body inertia and mass (nbody x 10)."]
                (Real, real, cinert, nbody, 10),
                #[doc = "Cartesian flex vertex positions (nflexvert x 3)."]
                (Real, real, flexvert_xpos, nflexvert, 3),
                #[doc = "Flex element bounding boxes (center, size) (nflexelem x 6)."]
                (Real, real, flexelem_aabb, nflexelem, 6),
                #[doc = "Corotated element stiffness (implicit only) (nflexstiffness x 1)."]
                (Real, real, flexelem_krot, nflexstiffness, 1),
                #[doc = "Cartesian stretch Hessian cache is current (nflex x 1)."]
                (bool, bool, flex_hessian_valid, nflex, 1),
                #[doc = "Symmetric diagonal Hessian blocks (nflexvert x 6)."]
                (Real, real, flexvert_hessian, nflexvert, 6),
                #[doc = "Oriented off-diagonal Hessian blocks (nflexedge x 9)."]
                (Real, real, flexedge_hessian, nflexedge, 9),
                #[doc = "Flex edge Jacobian (`nJfe` x 1)."]
                (Real, real, flexedge_J, nJfe, 1),
                #[doc = "Flex edge lengths (nflexedge x 1)."]
                (Real, real, flexedge_length, nflexedge, 1),
                #[doc = "Global bounding box (center, size) (nbvhdynamic x 6)."]
                (Real, real, bvh_aabb_dyn, nbvhdynamic, 6),
                #[doc = "Weighted sum of flex contact multipliers (nflexvert x 1)."]
                (Real, real, flexvert_lambda, nflexvert, 1),
                #[doc = "Flex contact age: <0 loaded, >0 steps since (nflexvert x 1)."]
                (i32, i32, flexvert_conage, nflexvert, 1),
                #[doc = "Start address of tendon's path (ntendon x 1)."]
                (i32, i32, ten_wrapadr, ntendon, 1),
                #[doc = "Number of wrap points in path (ntendon x 1)."]
                (i32, i32, ten_wrapnum, ntendon, 1),
                #[doc = "Tendon Jacobian (`nJten` x 1)."]
                (Real, real, ten_J, nJten, 1),
                #[doc = "Tendon lengths (ntendon x 1)."]
                (Real, real, ten_length, ntendon, 1),
                #[doc = "Geom id; -1: site; -2: pulley (nwrap x 2)."]
                (i32, i32, wrap_obj, nwrap, 2),
                #[doc = "Cartesian `3D` points in all paths (nwrap x 6)."]
                (Real, real, wrap_xpos, nwrap, 6),
                #[doc = "Actuator lengths, one per force output (nout x 1)."]
                (Real, real, actuator_length, nout, 1),
                #[doc = "Number of non-zeros in `actuator_moment` row (nout x 1)."]
                (i32, i32, moment_rownnz, nout, 1),
                #[doc = "Row start address in colind array (nout x 1)."]
                (i32, i32, moment_rowadr, nout, 1),
                #[doc = "Column indices in sparse Jacobian (`nJmom` x 1)."]
                (i32, i32, moment_colind, nJmom, 1),
                #[doc = "Actuator moments (`nJmom` x 1)."]
                (Real, real, actuator_moment, nJmom, 1),
                #[doc = "Com-based composite inertia and mass (nbody x 10)."]
                (Real, real, crb, nbody, 10),
                #[doc = "Inertia (sparse) (`nC` x 1)."]
                (Real, real, M, nC, 1),
                #[doc = "L'*D*L factorization of M (sparse) (`nC` x 1)."]
                (Real, real, qLD, nC, 1),
                #[doc = "1/diag(D) (nv x 1)."]
                (Real, real, qLDiagInv, nv, 1),
                #[doc = "Was bounding volume checked for collision (nbvh x 1)."]
                (bool, bool, bvh_active, nbvh, 1),
                #[doc = "Is tree awake; 0: asleep; 1: awake (ntree x 1)."]
                (i32, i32, tree_awake, ntree, 1),
                #[doc = "Body sleep state (`mjtSleepState`) (nbody x 1)."]
                (i32, i32, body_awake, nbody, 1),
                #[doc = "Indices of awake and static bodies (nbody x 1)."]
                (i32, i32, body_awake_ind, nbody, 1),
                #[doc = "Indices of bodies with awake or static parents (nbody x 1)."]
                (i32, i32, parent_awake_ind, nbody, 1),
                #[doc = "Indices of awake dofs (nv x 1)."]
                (i32, i32, dof_awake_ind, nv, 1),
                #[doc = "Flex edge velocities (nflexedge x 1)."]
                (Real, real, flexedge_velocity, nflexedge, 1),
                #[doc = "Tendon velocities (ntendon x 1)."]
                (Real, real, ten_velocity, ntendon, 1),
                #[doc = "Actuator velocities, one per force output (nout x 1)."]
                (Real, real, actuator_velocity, nout, 1),
                #[doc = "Com-based velocity (rot:lin) (nbody x 6)."]
                (Real, real, cvel, nbody, 6),
                #[doc = "Time-derivative of cdof (rot:lin) (nv x 6)."]
                (Real, real, cdof_dot, nv, 6),
                #[doc = "C(qpos,qvel) (nv x 1)."]
                (Real, real, qfrc_bias, nv, 1),
                #[doc = "Passive spring force (nv x 1)."]
                (Real, real, qfrc_spring, nv, 1),
                #[doc = "Passive damper force (nv x 1)."]
                (Real, real, qfrc_damper, nv, 1),
                #[doc = "Passive gravity compensation force (nv x 1)."]
                (Real, real, qfrc_gravcomp, nv, 1),
                #[doc = "Passive fluid force (nv x 1)."]
                (Real, real, qfrc_fluid, nv, 1),
                #[doc = "Passive contact adhesion force (nv x 1)."]
                (Real, real, qfrc_adhesion, nv, 1),
                #[doc = "Total passive force (nv x 1)."]
                (Real, real, qfrc_passive, nv, 1),
                #[doc = "Linear velocity of subtree com (nbody x 3)."]
                (Real, real, subtree_linvel, nbody, 3),
                #[doc = "Angular momentum about subtree com (nbody x 3)."]
                (Real, real, subtree_angmom, nbody, 3),
                #[doc = "L'*D*L factorization of modified M (`nC` x 1)."]
                (Real, real, qH, nC, 1),
                #[doc = "1/diag(D) of modified M (nv x 1)."]
                (Real, real, qHDiagInv, nv, 1),
                #[doc = "D (passive + actuator - bias) / d `qvel` (`nD` x 1)."]
                (Real, real, qDeriv, nD, 1),
                #[doc = "Sparse `LU` of (M - dt*qDeriv) (`nD` x 1)."]
                (Real, real, qLU, nD, 1),
                #[doc = "Actuator force in actuation space (nout x 1)."]
                (Real, real, actuator_force, nout, 1),
                #[doc = "Actuator force in joint space (nv x 1)."]
                (Real, real, qfrc_actuator, nv, 1),
                #[doc = "Net unconstrained force (nv x 1)."]
                (Real, real, qfrc_smooth, nv, 1),
                #[doc = "Unconstrained acceleration (nv x 1)."]
                (Real, real, qacc_smooth, nv, 1),
                #[doc = "Constraint force (flag ipc: incl. flex contact) (nv x 1)."]
                (Real, real, qfrc_constraint, nv, 1),
                #[doc = "Net external force; should equal:."]
                (Real, real, qfrc_inverse, nv, 1),
                #[doc = "Com-based acceleration (nbody x 6)."]
                (Real, real, cacc, nbody, 6),
                #[doc = "Com-based interaction force with parent (nbody x 6)."]
                (Real, real, cfrc_int, nbody, 6),
                #[doc = "Com-based external force on body (nbody x 6)."]
                (Real, real, cfrc_ext, nbody, 6),
            ],
            arena_ptrs: [
                #[doc = "Array of all detected contacts (ncon x 1)."]
                (MjContact, contact, contact, d, ncon, 1),
                #[doc = "Constraint type (`mjtConstraint`) (nefc x 1)."]
                (i32, i32, efc_type, d, nefc, 1),
                #[doc = "Id of object of specified type (nefc x 1)."]
                (i32, i32, efc_id, d, nefc, 1),
                #[doc = "Number of non-zeros in constraint Jacobian row (nefc x 1)."]
                (i32, i32, efc_J_rownnz, d, nefc, 1),
                #[doc = "Row start address in colind array (nefc x 1)."]
                (i32, i32, efc_J_rowadr, d, nefc, 1),
                #[doc = "Number of subsequent rows in supernode (nefc x 1)."]
                (i32, i32, efc_J_rowsuper, d, nefc, 1),
                #[doc = "Column indices in constraint Jacobian (`nJ` x 1)."]
                (i32, i32, efc_J_colind, d, nJ, 1),
                #[doc = "Constraint Jacobian (`nJ` x 1)."]
                (Real, real, efc_J, d, nJ, 1),
                #[doc = "Constraint position (equality, limit, contact) (nefc x 1)."]
                (Real, real, efc_pos, d, nefc, 1),
                #[doc = "Inclusion margin (limit, contact) (nefc x 1)."]
                (Real, real, efc_margin, d, nefc, 1),
                #[doc = "Frictionloss (friction) (nefc x 1)."]
                (Real, real, efc_frictionloss, d, nefc, 1),
                #[doc = "Diagonal of A matrix, approximate or exact (nefc x 1)."]
                (Real, real, efc_diagA, d, nefc, 1),
                #[doc = "Stiffness, damping, impedance, imp' (nefc x 4)."]
                (Real, real, efc_KBIP, d, nefc, 4),
                #[doc = "Constraint mass (nefc x 1)."]
                (Real, real, efc_D, d, nefc, 1),
                #[doc = "Inverse constraint mass (nefc x 1)."]
                (Real, real, efc_R, d, nefc, 1),
                #[doc = "First efc address involving tendon; -1: none (ntendon x 1)."]
                (i32, i32, tendon_efcadr, m, ntendon, 1),
                #[doc = "Velocity in constraint space: J*qvel (nefc x 1)."]
                (Real, real, efc_vel, d, nefc, 1),
                #[doc = "Reference pseudo-acceleration (nefc x 1)."]
                (Real, real, efc_aref, d, nefc, 1),
                #[doc = "Linear cost term: `J*qacc_smooth` - aref (nefc x 1)."]
                (Real, real, efc_b, d, nefc, 1),
                #[doc = "Constraint state (`mjtConstraintState`) (nefc x 1)."]
                (i32, i32, efc_state, d, nefc, 1),
                #[doc = "Constraint force in constraint space (nefc x 1)."]
                (Real, real, efc_force, d, nefc, 1),
                #[doc = "Number of non-zeros in Y row (nefc x 1)."]
                (i32, i32, efc_Y_rownnz, d, nefc, 1),
                #[doc = "Row start address in Y colind array (nefc x 1)."]
                (i32, i32, efc_Y_rowadr, d, nefc, 1),
                #[doc = "Column indices in sparse Y (`nY` x 1)."]
                (i32, i32, efc_Y_colind, d, nY, 1),
                #[doc = "Whitened Jacobian Y = J*M^(-1/2) (`nY` x 1)."]
                (Real, real, efc_Y, d, nY, 1),
                #[doc = "Number of non-zeros in `AR` (nefc x 1)."]
                (i32, i32, efc_AR_rownnz, d, nefc, 1),
                #[doc = "Row start address in `AR` colind array (nefc x 1)."]
                (i32, i32, efc_AR_rowadr, d, nefc, 1),
                #[doc = "Column indices in sparse `AR` (`nA` x 1)."]
                (i32, i32, efc_AR_colind, d, nA, 1),
                #[doc = "J*inv(M)*J' + R (`nA` x 1)."]
                (Real, real, efc_AR, d, nA, 1),
                #[doc = "Island id of this tree; -1: none (ntree x 1)."]
                (i32, i32, tree_island, m, ntree, 1),
                #[doc = "Number of trees in this island (nisland x 1)."]
                (i32, i32, island_ntree, d, nisland, 1),
                #[doc = "Island start address in itree vector (nisland x 1)."]
                (i32, i32, island_itreeadr, d, nisland, 1),
                #[doc = "Map from itree to tree (ntree x 1)."]
                (i32, i32, map_itree2tree, m, ntree, 1),
                #[doc = "Island id of this dof; -1: none (nv x 1)."]
                (i32, i32, dof_island, m, nv, 1),
                #[doc = "Number of dofs in this island (nisland x 1)."]
                (i32, i32, island_nv, d, nisland, 1),
                #[doc = "Island start address in idof vector (nisland x 1)."]
                (i32, i32, island_idofadr, d, nisland, 1),
                #[doc = "Island start address in dof vector (nisland x 1)."]
                (i32, i32, island_dofadr, d, nisland, 1),
                #[doc = "Map from dof to idof (nv x 1)."]
                (i32, i32, map_dof2idof, m, nv, 1),
                #[doc = "Map from idof to dof; >= nidof: unconstrained (nv x 1)."]
                (i32, i32, map_idof2dof, m, nv, 1),
                #[doc = "Net unconstrained force (nidof x 1)."]
                (Real, real, ifrc_smooth, d, nidof, 1),
                #[doc = "Unconstrained acceleration (nidof x 1)."]
                (Real, real, iacc_smooth, d, nidof, 1),
                #[doc = "Acceleration (nidof x 1)."]
                (Real, real, iacc, d, nidof, 1),
                #[doc = "Island id of this constraint (nefc x 1)."]
                (i32, i32, efc_island, d, nefc, 1),
                #[doc = "Number of equality constraints in island (nisland x 1)."]
                (i32, i32, island_ne, d, nisland, 1),
                #[doc = "Number of friction constraints in island (nisland x 1)."]
                (i32, i32, island_nf, d, nisland, 1),
                #[doc = "Number of constraints in island (nisland x 1)."]
                (i32, i32, island_nefc, d, nisland, 1),
                #[doc = "Start address in iefc vector (nisland x 1)."]
                (i32, i32, island_iefcadr, d, nisland, 1),
                #[doc = "Map from efc to iefc (nefc x 1)."]
                (i32, i32, map_efc2iefc, d, nefc, 1),
                #[doc = "Map from iefc to efc (nefc x 1)."]
                (i32, i32, map_iefc2efc, d, nefc, 1),
                #[doc = "Constraint type (`mjtConstraint`) (nefc x 1)."]
                (i32, i32, iefc_type, d, nefc, 1),
                #[doc = "Id of object of specified type (nefc x 1)."]
                (i32, i32, iefc_id, d, nefc, 1),
                #[doc = "Frictionloss (friction) (nefc x 1)."]
                (Real, real, iefc_frictionloss, d, nefc, 1),
                #[doc = "Constraint mass (nefc x 1)."]
                (Real, real, iefc_D, d, nefc, 1),
                #[doc = "Inverse constraint mass (nefc x 1)."]
                (Real, real, iefc_R, d, nefc, 1),
                #[doc = "Reference pseudo-acceleration (nefc x 1)."]
                (Real, real, iefc_aref, d, nefc, 1),
                #[doc = "Constraint state (`mjtConstraintState`) (nefc x 1)."]
                (i32, i32, iefc_state, d, nefc, 1),
                #[doc = "Constraint force in constraint space (nefc x 1)."]
                (Real, real, iefc_force, d, nefc, 1),
                #[doc = "Constraint force (nidof x 1)."]
                (Real, real, ifrc_constraint, d, nidof, 1),
                #[doc = "Smooth-force shift h*K*qvel (nv x 1)."]
                (Real, real, efm_c, m, nv, 1),
                #[doc = "Effective-metric diagonal h*D + h^2*K (nv x 1)."]
                (Real, real, efm_diag, m, nv, 1),
                #[doc = "Diagonal stiffness h*k, for the smooth shift (nv x 1)."]
                (Real, real, efm_ck, m, nv, 1),
                #[doc = "Diagonal additions to M in the backbone (nv x 1)."]
                (Real, real, efm_sdiag, m, nv, 1),
                #[doc = "Fluid drag blocks in M's sparsity pattern (`nC` x 1)."]
                (Real, real, efm_fluid, m, nC, 1),
                #[doc = "Ids of tendons with terms in the metric (ntendon x 1)."]
                (i32, i32, efm_tid, m, ntendon, 1),
                #[doc = "Tendon metric scale h^2*k + h*b, tid indexed (ntendon x 1)."]
                (Real, real, efm_ts, m, ntendon, 1),
                #[doc = "Tendon stiffness h*k for shift, tid indexed (ntendon x 1)."]
                (Real, real, efm_tk, m, ntendon, 1),
                #[doc = "Ids of actuators with terms in the metric (nactuator x 1)."]
                (i32, i32, efm_aid, m, nactuator, 1),
                #[doc = "Actuator metric scale h^2*gp + h*gv, aid indexed (nactuator x 1)."]
                (Real, real, efm_as, m, nactuator, 1),
                #[doc = "Actuator stiffness h*gp, aid indexed (nactuator x 1)."]
                (Real, real, efm_ak, m, nactuator, 1),
                #[doc = "Actuation-stage smooth-force shift (nv x 1)."]
                (Real, real, efm_ca, m, nv, 1),
                #[doc = "Effective-stiffness `CSR` row nonzeros (nv x 1)."]
                (i32, i32, efm_K_rownnz, m, nv, 1),
                #[doc = "Effective-stiffness `CSR` row addresses (nv x 1)."]
                (i32, i32, efm_K_rowadr, m, nv, 1),
                #[doc = "Effective-stiffness `CSR` column indices (`nefmK` x 1)."]
                (i32, i32, efm_K_colind, d, nefmK, 1),
                #[doc = "Effective-stiffness `CSR` values (`nefmK` x 1)."]
                (Real, real, efm_K_val, d, nefmK, 1),
                #[doc = "Block k -> dof address of its vertex triple (nefmdof x 1)."]
                (i32, i32, efm_dofid, d, nefmdof, 1),
                #[doc = "Contact rows, packed [nnz, conid, colind...] (nefmcon x 1)."]
                (i32, i32, efm_con_ind, d, nefmcon, 1),
                #[doc = "Contact rows, packed [scale, force, val...] (nefmcon x 1)."]
                (Real, real, efm_con_val, d, nefmcon, 1),
                #[doc = "Packed aggregated contact lower-triangle `CSR` (`nefmconK` x 1)."]
                (Real, real, efm_conK, d, nefmconK, 1),
                #[doc = "Packed Cholesky factor of M+K or island lists (`nefmL` x 1)."]
                (Real, real, efm_L, d, nefmL, 1),
            ]
        }
    };
}
