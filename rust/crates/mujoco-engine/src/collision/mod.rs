// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! MuJoCo 4.1+ collision detection pipeline: broadphase (SAP + dynamic/static BVH), primitive and
//! box-box narrowphase, convex GJK/EPA + multicontact, heightfield subgrids, flex collision,
//! unified zero-storage SDF narrowphase (+ [`mujoco_types::SdfPlugin`]), and continuous CCD.

pub mod box_box;
pub mod continuous;
pub mod convex;
pub mod driver;
pub mod flex;
pub mod gjk;
pub mod primitive;
pub mod sdf;

pub use box_box::{MJ_BOXBOX_MAXVERT, box_box, capsule_box, clip_half_plane, sphere_box};
pub use continuous::{
    CandSurf, CandTopo, FlexPair, FlexPairType, advance, advance_geom_pair, cand_topo_init,
    candidates, candidates_topo, geom_dist, geom_edges, geom_step_motion, geom_supported,
    geom_verts, ipc_owns_flex_flex, ipc_owns_flex_geom, pair_band, pair_gap, pair_verts, pt_tri,
    seg_seg, standoff,
};
pub use convex::{
    CcdObj, MJ_MESH_HILLCLIMB_MIN, center, convex, convex_elem, convex_hfield, fix_normal,
    hausdorff, hfield_cell_mask, hfield_prism_coords, hfield_prism_id, hfield_subgrid_elem,
    hfield_subgrid_geom, init_ccd_obj, init_ccd_obj_site, line_support, max_contacts, plane_convex,
    point_support, sub_convex, sub_convex_elem,
};
pub use driver::{collide_geoms, collide_obb, collision, max_contact};
pub use flex::{
    cell_range_shared, elem_elem, elem_shared_node, plane_flex, sub_geom_elem, vert_cell_range,
};
pub use gjk::{CcdConfig, CcdStatus, EpaStatus, ccd, ccd_size, gjk, multicontact};
pub use primitive::{
    capsule_capsule, plane_box, plane_capsule, plane_cylinder, plane_sphere, raw_capsule_capsule,
    raw_plane_sphere, raw_sphere_capsule, raw_sphere_sphere, sphere_capsule, sphere_cylinder,
    sphere_sphere,
};
pub use sdf::{MjSdf, distance, flex_sdf, gradient, hfield_sdf, init_single_sdf, mesh_sdf, sdf};
