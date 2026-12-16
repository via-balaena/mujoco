// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Procedural deformable body (`flexcomp`) generator (`mjCFlexcomp` in `src/user/user_flexcomp.cc`
//! and procedural mesh generators in `src/user/user_mesh.cc`).
//!
//! Includes:
//! - `D-FLEXCOMP-MESH-OOB`: validates all mesh face vertex indices before `+ 1` and indexing
//!   into `point` when constructing 3D tetrahedra from a surface mesh + `origin`.
//! - `D-FLEXCOMP-RIGID-PLUGIN`: validates and attaches active `plugin` specs before the `rigid`
//!   early return, rejecting blank plugin instances cleanly.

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

use mujoco_types::{
    EqualityType, JointType, MJ_MAXVAL, MJ_MINVAL, MJ_NIMP, MJ_NREF, MJ_PI, Real, default_solimp,
    default_solref, real_to_f64,
};

use crate::compile::tree::load_asset_bytes;
use crate::defaults::{SpecError, find_body_mut};
use crate::flex::elastic::{
    box_surface_node_count, compute_cell_empty, extract_boundary_triangles,
    extract_open_rod_chain_elem, grid_size, node_in_empty_cells, node_mass_weight,
    shrink_wrap_cage,
};
use crate::flex::gmsh::{decode_gmsh, is_gmsh_bytes};
use crate::mesh::{
    MeshCompileInput, RawMeshData, compile_mesh, decode_obj, decode_stl, make_builtin_mesh,
};
use crate::spec::{
    BodySpec, EqualitySpec, FlexSection, FlexSpec, JointSpec, MjSpec, Orientation, PluginSpec,
    USER_EPS, cross3, dot3, frame_accum, norm_vec, quat2mat, resolve_orientation, rot_vec_quat,
};
use crate::vfs::{FilePath, MjVfs};

/// Procedural geometry source for [`FlexcompSpec`] (`mjtFcompType`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FlexcompType {
    /// Regular 1D line, 2D triangle grid, or 3D tetrahedron grid.
    #[default]
    Grid,
    /// Box surface (2D) or center-tethered box volume (3D).
    Box,
    /// Cylinder surface (2D) or center-tethered cylinder volume (3D).
    Cylinder,
    /// Ellipsoid surface (2D) or center-tethered ellipsoid volume (3D).
    Ellipsoid,
    /// 2D square grid of triangles (`dim` forced to `2`).
    Square,
    /// 2D radially-projected disc of triangles (`dim` forced to `2`).
    Disc,
    /// 1D closed loop of `count[0] - 1` edges.
    Circle,
    /// Surface or volumetric mesh from an asset (`mesh`) or file (`file`).
    Mesh,
    /// GMSH v4.1 / v2.2 mesh from an asset (`mesh`) or file (`file`).
    Gmsh,
    /// User-supplied `point` and `element` arrays directly.
    Direct,
}

/// Degree-of-freedom allocation mode for [`FlexcompSpec`] (`mjtDof`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FlexcompDof {
    /// Three orthogonal slide joints per unpinned vertex (`x, y, z`).
    #[default]
    Full,
    /// One radial slide joint per unpinned vertex (center vertex 0 pinned).
    Radial,
    /// Trilinear (`order = 1`) interpolated finite-cell lattice or coarse shell cage.
    Trilinear,
    /// Quadratic (`order = 2`) interpolated finite-cell volumetric lattice.
    Quadratic,
    /// Two orthogonal slide joints per unpinned vertex (`x, y`).
    Dof2d,
}

impl FlexcompDof {
    /// Return `true` for interpolated lattice/cage modes (`Trilinear` or `Quadratic`).
    #[inline]
    #[must_use]
    pub const fn is_interpolated(self) -> bool {
        matches!(self, Self::Trilinear | Self::Quadratic)
    }
}

/// Procedural flex composite builder specification (`mjCFlexcomp`).
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct FlexcompSpec {
    /// Name of the generated flex and prefix for generated vertex/node/twist bodies.
    pub name: String,
    /// Procedural shape or input type (`Grid` default).
    pub kind: FlexcompType,
    /// Grid counts `[nx, ny, nz]` (`[10, 10, 10]` default).
    pub count: [i32; 3],
    /// Finite cell counts `[cx, cy, cz]` (`[-1, -1, -1]` -> single cell `[1, 1, 1]`).
    pub cellcount: [i32; 3],
    /// Grid spacing `[sx, sy, sz]` (`[0.02, 0.02, 0.02]` default).
    pub spacing: [f64; 3],
    /// Scale applied to `Direct`/`Mesh`/`Gmsh` points (`[1, 1, 1]` default).
    pub scale: [f64; 3],
    /// Center origin for 3D `Mesh` fan tetrahedra (`[0, 0, 0]` default).
    pub origin: [f64; 3],
    /// Total flex mass distributed across free bodies (`1.0` default).
    pub mass: f64,
    /// Inertia box half-size per vertex/node body (`0.005` default).
    pub inertiabox: f64,
    /// Edge/strain equality constraint mode (`0`: none, `1`: `Flex`, `3`: `FlexStrain`).
    pub equality: i32,
    /// Equality `solref` override (used when `equality != 0`).
    pub eq_solref: [Real; MJ_NREF],
    /// Equality `solimp` override (used when `equality != 0`).
    pub eq_solimp: [Real; MJ_NIMP],
    /// External mesh/GMSH file path.
    pub file: String,
    /// Named `MeshSpec` asset in `MjSpec::meshes`.
    pub mesh: String,
    /// Local position relative to `parent_body` (or enclosing `frame`).
    pub pos: [f64; 3],
    /// Local orientation quaternion `[w, x, y, z]`.
    pub quat: [f64; 4],
    /// Alternative orientation specifier.
    pub alt: Orientation,
    /// Optional enclosing frame index on `parent_body`.
    pub frame: Option<usize>,
    /// Pin all vertices/nodes onto `parent_body` (`false` default).
    pub rigid: bool,
    /// Degree-of-freedom allocation mode (`Full` default).
    pub doftype: FlexcompDof,
    /// Whether `flex.dim` was explicitly authored by the caller.
    pub has_dim: bool,
    /// Whether `origin` was explicitly authored by the caller.
    pub has_origin: bool,
    /// Whether `flex.flatskin` was explicitly authored by the caller.
    pub has_flatskin: bool,
    /// Whether a single yield value was authored (zeroed for `stressyield[1]` when unsupported).
    pub yield_single: bool,
    /// Generate texture coordinates on 2D grids/discs even without explicit shear/material.
    pub gen_texcoord: bool,
    /// Direct point coordinates (`3 * nvert`).
    pub point: Vec<f64>,
    /// Direct element vertex indices (`(dim + 1) * nelem`).
    pub element: Vec<i32>,
    /// Direct vertex texture coordinates (`2 * ntexcoord`).
    pub texcoord: Vec<f32>,
    /// Direct element texture coordinate indices.
    pub elemtexcoord: Vec<i32>,
    /// Pinned vertex/node indices.
    pub pinid: Vec<i32>,
    /// Inclusive `[start, end]` pinned index ranges.
    pub pinrange: Vec<i32>,
    /// Pinned grid coordinates (tuples of length `dim`).
    pub pingrid: Vec<i32>,
    /// Inclusive pinned grid boxes (tuples of length `2 * dim`).
    pub pingridrange: Vec<i32>,
    /// Base flex properties copied onto the generated [`FlexSpec`].
    pub flex: FlexSpec,
    /// Optional passive/body plugin attached to generated bodies.
    pub plugin: PluginSpec,
}

impl Default for FlexcompSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: FlexcompType::Grid,
            count: [10, 10, 10],
            cellcount: [-1, -1, -1],
            spacing: [0.02, 0.02, 0.02],
            scale: [1.0, 1.0, 1.0],
            origin: [0.0, 0.0, 0.0],
            mass: 1.0,
            inertiabox: 0.005,
            equality: 0,
            eq_solref: default_solref(),
            eq_solimp: default_solimp(),
            file: String::new(),
            mesh: String::new(),
            pos: [0.0, 0.0, 0.0],
            quat: [1.0, 0.0, 0.0, 0.0],
            alt: Orientation::default(),
            frame: None,
            rigid: false,
            doftype: FlexcompDof::Full,
            has_dim: false,
            has_origin: false,
            has_flatskin: false,
            yield_single: false,
            gen_texcoord: false,
            point: Vec::new(),
            element: Vec::new(),
            texcoord: Vec::new(),
            elemtexcoord: Vec::new(),
            pinid: Vec::new(),
            pinrange: Vec::new(),
            pingrid: Vec::new(),
            pingridrange: Vec::new(),
            flex: FlexSpec::default(),
            plugin: PluginSpec::default(),
        }
    }
}

// --------------------------- Procedural Geometry Generators (`user_mesh.cc`) ---------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoxShape {
    Box,
    Cylinder,
    Ellipsoid,
}

fn box_id(ix: i32, iy: i32, iz: i32, count: [i32; 3]) -> i32 {
    let nxy = count[0] * count[1];
    let nxz = count[0] * (count[2] - 2);
    let nyz = (count[1] - 2) * (count[2] - 2);
    if iz == 0 {
        ix * count[1] + iy + 1
    } else if iz == count[2] - 1 {
        nxy + ix * count[1] + iy + 1
    } else if iy == 0 {
        2 * nxy + ix * (count[2] - 2) + iz
    } else if iy == count[1] - 1 {
        2 * nxy + nxz + ix * (count[2] - 2) + iz
    } else if ix == 0 {
        2 * nxy + 2 * nxz + (iy - 1) * (count[2] - 2) + iz
    } else {
        2 * nxy + 2 * nxz + nyz + (iy - 1) * (count[2] - 2) + iz
    }
}

fn norm2_mut(v: &mut [f64; 3]) {
    let len = (v[0] * v[0] + v[1] * v[1]).sqrt();
    if len > real_to_f64(MJ_MINVAL) {
        v[0] /= len;
        v[1] /= len;
    }
}

fn box_project(
    ix: i32,
    iy: i32,
    iz: i32,
    count: [i32; 3],
    spacing: [f64; 3],
    shape: BoxShape,
) -> [f64; 3] {
    let mut pos = [
        2.0 * f64::from(ix) / f64::from(count[0] - 1) - 1.0,
        2.0 * f64::from(iy) / f64::from(count[1] - 1) - 1.0,
        2.0 * f64::from(iz) / f64::from(count[2] - 1) - 1.0,
    ];
    let size = [
        0.5 * spacing[0] * f64::from(count[0] - 1),
        0.5 * spacing[1] * f64::from(count[1] - 1),
        0.5 * spacing[2] * f64::from(count[2] - 1),
    ];
    match shape {
        BoxShape::Box => {
            pos[0] *= size[0];
            pos[1] *= size[1];
            pos[2] *= size[2];
        }
        BoxShape::Cylinder => {
            let l0 = pos[0].abs().max(pos[1].abs());
            norm2_mut(&mut pos);
            pos[0] *= size[0] * l0;
            pos[1] *= size[1] * l0;
            pos[2] *= size[2];
        }
        BoxShape::Ellipsoid => {
            norm_vec(&mut pos);
            pos[0] *= size[0];
            pos[1] *= size[1];
            pos[2] *= size[2];
        }
    }
    pos
}

#[inline]
fn mat2lin(ix: i32, iy: i32, iz: i32, count: [i32; 3]) -> usize {
    (ix * count[1] * count[2] + iy * count[2] + iz) as usize
}

fn grid_data(
    count: [i32; 3],
    spacing: [f64; 3],
    dim: i32,
    disc: bool,
    needtex: bool,
) -> (Vec<f64>, Vec<i32>, Vec<f32>) {
    let mut points = Vec::new();
    let mut elements = Vec::new();
    let mut texcoords = Vec::new();
    if grid_size(count).is_none() {
        return (points, elements, texcoords);
    }
    let eps = USER_EPS;

    if dim == 1 {
        for ix in 0..count[0] {
            points.push(spacing[0] * (f64::from(ix) - 0.5 * f64::from(count[0] - 1)));
            points.push(0.0);
            points.push(0.0);
        }
    } else if dim == 2 {
        for ix in 0..count[0] {
            for iy in 0..count[1] {
                let mut quad2tri = [[0_usize, 1, 2], [0, 2, 3]];
                let px = spacing[0] * (f64::from(ix) - 0.5 * f64::from(count[0] - 1));
                let py = spacing[1] * (f64::from(iy) - 0.5 * f64::from(count[1] - 1));
                points.push(px);
                points.push(py);
                points.push(0.0);

                if needtex {
                    texcoords.push((f64::from(ix) / f64::from((count[0] - 1).max(1))) as f32);
                    texcoords.push((f64::from(iy) / f64::from((count[1] - 1).max(1))) as f32);
                }

                if disc && ((px < -eps && py > -eps) || (px > -eps && py < -eps)) {
                    quad2tri[0][2] = 3;
                    quad2tri[1][0] = 1;
                }

                if ix < count[0] - 1 && iy < count[1] - 1 {
                    let vert = [
                        count[2] * count[1] * ix + count[2] * iy,
                        count[2] * count[1] * (ix + 1) + count[2] * iy,
                        count[2] * count[1] * (ix + 1) + count[2] * (iy + 1),
                        count[2] * count[1] * ix + count[2] * (iy + 1),
                    ];
                    for tri in quad2tri {
                        for v in tri {
                            elements.push(vert[v]);
                        }
                    }
                }
            }
        }
    } else {
        const CUBE2TETS: [[usize; 4]; 6] = [
            [0, 3, 1, 7],
            [0, 1, 4, 7],
            [1, 3, 2, 7],
            [1, 2, 6, 7],
            [1, 5, 4, 7],
            [1, 6, 5, 7],
        ];
        for ix in 0..count[0] {
            for iy in 0..count[1] {
                for iz in 0..count[2] {
                    points.push(spacing[0] * (f64::from(ix) - 0.5 * f64::from(count[0] - 1)));
                    points.push(spacing[1] * (f64::from(iy) - 0.5 * f64::from(count[1] - 1)));
                    points.push(spacing[2] * (f64::from(iz) - 0.5 * f64::from(count[2] - 1)));
                    if needtex {
                        texcoords.push(ix as f32 / ((count[0] - 1).max(1) as f32));
                        texcoords.push(iy as f32 / ((count[1] - 1).max(1) as f32));
                    }
                    if ix < count[0] - 1 && iy < count[1] - 1 && iz < count[2] - 1 {
                        let vert = [
                            count[2] * count[1] * ix + count[2] * iy + iz,
                            count[2] * count[1] * (ix + 1) + count[2] * iy + iz,
                            count[2] * count[1] * (ix + 1) + count[2] * (iy + 1) + iz,
                            count[2] * count[1] * ix + count[2] * (iy + 1) + iz,
                            count[2] * count[1] * ix + count[2] * iy + iz + 1,
                            count[2] * count[1] * (ix + 1) + count[2] * iy + iz + 1,
                            count[2] * count[1] * (ix + 1) + count[2] * (iy + 1) + iz + 1,
                            count[2] * count[1] * ix + count[2] * (iy + 1) + iz + 1,
                        ];
                        for tet in CUBE2TETS {
                            for v in tet {
                                elements.push(vert[v]);
                            }
                        }
                    }
                }
            }
        }
    }

    (points, elements, texcoords)
}

fn make_circle_data(count: [i32; 3], spacing: [f64; 3]) -> Vec<f64> {
    if count[0] < 4 {
        return Vec::new();
    }
    let pi = real_to_f64(MJ_PI);
    let n = count[0] - 1;
    let theta = 2.0 * pi / f64::from(n);
    let radius = spacing[0] / (0.5 * theta).sin() / 2.0;
    let mut points = Vec::with_capacity(3 * n as usize);
    for ix in 0..n {
        let ang = theta * f64::from(ix);
        points.push(radius * ang.cos());
        points.push(radius * ang.sin());
        points.push(0.0);
    }
    points
}

fn make_disc_data(
    count: [i32; 3],
    spacing: [f64; 3],
    needtex: bool,
) -> (Vec<f64>, Vec<i32>, Vec<f32>) {
    let (mut points, elements, texcoords) = grid_data(count, spacing, 2, true, needtex);
    let size = [
        0.5 * spacing[0] * f64::from(count[0] - 1),
        0.5 * spacing[1] * f64::from(count[1] - 1),
    ];
    let npnt = points.len() / 3;
    for i in 0..npnt {
        let mut p = [points[3 * i], points[3 * i + 1], points[3 * i + 2]];
        let l0 = p[0].abs().max(p[1].abs());
        norm2_mut(&mut p);
        points[3 * i] = p[0] * (size[0] * l0);
        points[3 * i + 1] = p[1] * (size[1] * l0);
    }
    (points, elements, texcoords)
}

fn box_data(
    count: [i32; 3],
    spacing: [f64; 3],
    dim: i32,
    needtex: bool,
    open: bool,
    shape: BoxShape,
) -> (Vec<f64>, Vec<i32>, Vec<f32>) {
    let mut points = Vec::new();
    let mut elements = Vec::new();
    let mut texcoords = Vec::new();
    if count[0] < 2 || count[1] < 2 || count[2] < 2 {
        return (points, elements, texcoords);
    }
    let Some(total) = grid_size(count) else {
        return (points, elements, texcoords);
    };

    if dim == 3 {
        points.extend_from_slice(&[0.0, 0.0, 0.0]);
        if needtex {
            texcoords.extend_from_slice(&[0.0, 0.0]);
        }
    }

    let mut n = 0_i32;
    let mut idx = vec![0_i32; total];
    let mut add_point = |ix: i32, iy: i32, iz: i32, u: usize, v: usize| {
        let ijk = [ix, iy, iz];
        let pos = box_project(ix, iy, iz, count, spacing, shape);
        points.extend_from_slice(&pos);
        idx[mat2lin(ix, iy, iz, count)] = n;
        n += 1;
        if needtex {
            texcoords.push(ijk[u] as f32 / ((count[u] - 1).max(1) as f32));
            texcoords.push(ijk[v] as f32 / ((count[v] - 1).max(1) as f32));
        }
    };

    // iz = 0 / max
    let mut iz = 0;
    while iz < count[2] {
        for ix in 0..count[0] {
            for iy in 0..count[1] {
                if open && dim == 2 && iz != 0 {
                    continue;
                }
                add_point(ix, iy, iz, 0, 1);
            }
        }
        iz += count[2] - 1;
    }

    // iy = 0 / max
    let mut iy = 0;
    while iy < count[1] {
        for ix in 0..count[0] {
            for iz in 0..count[2] {
                if iz > 0 && ((open && dim == 2) || iz < count[2] - 1) {
                    add_point(ix, iy, iz, 0, 2);
                }
            }
        }
        iy += count[1] - 1;
    }

    // ix = 0 / max
    let mut ix = 0;
    while ix < count[0] {
        for iy in 0..count[1] {
            for iz in 0..count[2] {
                if iz > 0
                    && ((open && dim == 2) || iz < count[2] - 1)
                    && iy > 0
                    && iy < count[1] - 1
                {
                    add_point(ix, iy, iz, 1, 2);
                }
            }
        }
        ix += count[0] - 1;
    }

    let add_quad_tets = |elems: &mut Vec<i32>, b0: i32, b1: i32, b2: i32, b3: i32| {
        elems.extend_from_slice(&[0, b0, b1, b2, 0, b0, b3, b2]);
    };

    // iz = 0 / max elements
    let mut iz = 0;
    while iz < count[2] {
        for ix in 0..count[0] {
            for iy in 0..count[1] {
                if open && dim == 2 && iz != 0 {
                    continue;
                }
                if ix < count[0] - 1 && iy < count[1] - 1 {
                    if dim == 3 {
                        add_quad_tets(
                            &mut elements,
                            box_id(ix, iy, iz, count),
                            box_id(ix + 1, iy, iz, count),
                            box_id(ix + 1, iy + 1, iz, count),
                            box_id(ix, iy + 1, iz, count),
                        );
                    } else {
                        let step1 = i32::from(iz == 0);
                        let step2 = i32::from(iz != 0);
                        elements.push(idx[mat2lin(ix, iy, iz, count)]);
                        elements.push(idx[mat2lin(ix + 1, iy + step1, iz, count)]);
                        elements.push(idx[mat2lin(ix + 1, iy + step2, iz, count)]);

                        elements.push(idx[mat2lin(ix, iy, iz, count)]);
                        elements.push(idx[mat2lin(ix + step2, iy + 1, iz, count)]);
                        elements.push(idx[mat2lin(ix + step1, iy + 1, iz, count)]);
                    }
                }
            }
        }
        iz += count[2] - 1;
    }

    // iy = 0 / max elements
    let mut iy = 0;
    while iy < count[1] {
        for ix in 0..count[0] {
            for iz in 0..count[2] {
                if ix < count[0] - 1 && iz < count[2] - 1 {
                    if dim == 3 {
                        add_quad_tets(
                            &mut elements,
                            box_id(ix, iy, iz, count),
                            box_id(ix + 1, iy, iz, count),
                            box_id(ix + 1, iy, iz + 1, count),
                            box_id(ix, iy, iz + 1, count),
                        );
                    } else {
                        let ix0 = if iy == 0 { ix } else { ix + 1 };
                        let dx = if iy == 0 { 1 } else { -1 };
                        elements.push(idx[mat2lin(ix0, iy, iz, count)]);
                        elements.push(idx[mat2lin(ix0 + dx, iy, iz, count)]);
                        elements.push(idx[mat2lin(ix0 + dx, iy, iz + 1, count)]);

                        elements.push(idx[mat2lin(ix0, iy, iz, count)]);
                        elements.push(idx[mat2lin(ix0 + dx, iy, iz + 1, count)]);
                        elements.push(idx[mat2lin(ix0, iy, iz + 1, count)]);
                    }
                }
            }
        }
        iy += count[1] - 1;
    }

    // ix = 0 / max elements
    let mut ix = 0;
    while ix < count[0] {
        for iy in 0..count[1] {
            for iz in 0..count[2] {
                if iy < count[1] - 1 && iz < count[2] - 1 {
                    if dim == 3 {
                        add_quad_tets(
                            &mut elements,
                            box_id(ix, iy, iz, count),
                            box_id(ix, iy + 1, iz, count),
                            box_id(ix, iy + 1, iz + 1, count),
                            box_id(ix, iy, iz + 1, count),
                        );
                    } else {
                        let iy0 = if ix != 0 { iy } else { iy + 1 };
                        let dy = if ix != 0 { 1 } else { -1 };
                        elements.push(idx[mat2lin(ix, iy0, iz, count)]);
                        elements.push(idx[mat2lin(ix, iy0 + dy, iz, count)]);
                        elements.push(idx[mat2lin(ix, iy0 + dy, iz + 1, count)]);

                        elements.push(idx[mat2lin(ix, iy0, iz, count)]);
                        elements.push(idx[mat2lin(ix, iy0 + dy, iz + 1, count)]);
                        elements.push(idx[mat2lin(ix, iy0, iz + 1, count)]);
                    }
                }
            }
        }
        ix += count[0] - 1;
    }

    (points, elements, texcoords)
}

// --------------------------- Helpers for `make_flexcomp` -----------------------------------------

fn add_slide_joints(body: &mut BodySpec, ndof: usize, base_joint: &JointSpec) {
    for j in 0..ndof {
        let mut axis = [0.0; 3];
        axis[j] = 1.0;
        let mut jnt = base_joint.clone();
        jnt.kind = JointType::Slide;
        jnt.pos = [0.0; 3];
        jnt.axis = axis;
        body.add_joint(jnt);
    }
}

fn attach_plugin(body: &mut BodySpec, plugin: &PluginSpec, instance_name: &str) {
    body.plugin.active = true;
    body.plugin.plugin_name.clone_from(&plugin.plugin_name);
    instance_name.clone_into(&mut body.plugin.name);
    body.plugin.config.clone_from(&plugin.config);
}

fn make_node_body(
    flex_name: &str,
    gi: usize,
    gj: usize,
    gk: usize,
    pos: [f64; 3],
    node_mass: f64,
    inertiabox: f64,
    base_joint: &JointSpec,
) -> BodySpec {
    let inert = node_mass * (2.0 * inertiabox * inertiabox) / 3.0;
    let mut pb = BodySpec::new(format!("{flex_name}_{gi}_{gj}_{gk}"));
    pb.pos = pos;
    pb.ipos = [0.0; 3];
    pb.mass = node_mass;
    pb.inertia = [inert; 3];
    pb.explicitinertial = true;
    add_slide_joints(&mut pb, 3, base_joint);
    pb
}

fn normalize_body_masses(bodies: &mut [BodySpec], target_mass: f64) {
    let total_mass: f64 = bodies.iter().map(|b| b.mass).sum();
    if total_mass > 0.0 {
        let scale = target_mass / total_mass;
        for b in bodies {
            b.mass *= scale;
            b.inertia[0] *= scale;
            b.inertia[1] *= scale;
            b.inertia[2] *= scale;
        }
    }
}

fn need_texcoord(flex: &FlexSpec, dim: i32, doftype: FlexcompDof, gen_texcoord: bool) -> bool {
    let interp = doftype.is_interpolated();
    let axes = dim == 2 && !interp && (gen_texcoord || (flex.shear > 0.0 && flex.elastic2d >= 2));
    !flex.material.is_empty() || axes
}

fn apply_mesh_user_transform(
    pts: &mut [f64],
    refpos: [f64; 3],
    refquat: [f64; 4],
    scale: [f64; 3],
) {
    let n = pts.len() / 3;
    if refpos != [0.0, 0.0, 0.0] {
        for i in 0..n {
            pts[3 * i] -= refpos[0];
            pts[3 * i + 1] -= refpos[1];
            pts[3 * i + 2] -= refpos[2];
        }
    }
    if refquat != [1.0, 0.0, 0.0, 0.0] {
        let mut q = refquat;
        norm_vec(&mut q);
        let m = quat2mat(q);
        for i in 0..n {
            let v = [pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]];
            pts[3 * i] = m[0] * v[0] + m[3] * v[1] + m[6] * v[2];
            pts[3 * i + 1] = m[1] * v[0] + m[4] * v[1] + m[7] * v[2];
            pts[3 * i + 2] = m[2] * v[0] + m[5] * v[1] + m[8] * v[2];
        }
    }
    if scale != [1.0, 1.0, 1.0] {
        for i in 0..n {
            pts[3 * i] *= scale[0];
            pts[3 * i + 1] *= scale[1];
            pts[3 * i + 2] *= scale[2];
        }
    }
}

fn to_asset_frame(pts: &mut [f64], pos: [f64; 3], quat: [f64; 4]) {
    let n = pts.len() / 3;
    for i in 0..n {
        let p = rot_vec_quat([pts[3 * i], pts[3 * i + 1], pts[3 * i + 2]], quat);
        pts[3 * i] = p[0] + pos[0];
        pts[3 * i + 1] = p[1] + pos[1];
        pts[3 * i + 2] = p[2] + pos[2];
    }
}

/// Loaded mesh/GMSH geometry ready for `make_mesh`.
struct LoadedFlexMesh {
    node: Vec<f64>,
    tet: Vec<i32>,
    vert: Vec<f64>,
    face: Vec<i32>,
    texcoord: Vec<f32>,
    facetexcoord: Vec<i32>,
}

fn load_flexcomp_mesh(
    spec: &MjSpec,
    fc: &FlexcompSpec,
    is_gmsh: bool,
    vfs: Option<&MjVfs>,
) -> Result<LoadedFlexMesh, SpecError> {
    if !fc.mesh.is_empty() {
        let mspec = spec
            .meshes
            .iter()
            .find(|m| m.name == fc.mesh)
            .ok_or_else(|| SpecError::new(format!("mesh '{}' not found", fc.mesh)))?;

        // Check if mesh asset comes from a GMSH file or explicit `usernode`/`usertet`.
        let mut node = mspec.usernode.clone();
        let mut tet = mspec.usertet.clone();
        let raw = if let Some((bkind, ref params)) = mspec.builtin {
            make_builtin_mesh(bkind, params)
                .map_err(|e| SpecError::new(format!("mesh '{}': {e}", mspec.name)))?
        } else if !mspec.file.is_empty() {
            let (bytes, rpath) = load_asset_bytes(
                &mspec.file,
                &spec.modelfiledir,
                &spec.compiler.meshdir,
                spec.strippath,
                vfs,
            )?;
            let ext = FilePath::new(&rpath).ext_lower();
            if mspec.content_type == "model/vnd.gmsh"
                || ext == ".gmsh"
                || (ext == ".msh" && is_gmsh_bytes(&bytes))
            {
                let g = decode_gmsh(&bytes)?;
                node = g.node;
                if g.dim == 3 {
                    tet = g.elem;
                }
                RawMeshData {
                    vert: g.surface_verts,
                    face: g.surface_faces,
                    ..RawMeshData::default()
                }
            } else {
                match ext.as_str() {
                    ".stl" => decode_stl(&bytes),
                    ".obj" => decode_obj(&bytes),
                    ".msh" => crate::mesh::decode_msh(&bytes),
                    #[cfg(feature = "extensions")]
                    ".ply" => crate::mesh::decode_ply(&bytes),
                    _ => {
                        return Err(SpecError::new(format!(
                            "unsupported mesh extension '{ext}' for '{}'",
                            mspec.name
                        )));
                    }
                }
                .map_err(|e| SpecError::new(format!("mesh '{}': {e}", mspec.name)))?
            }
        } else {
            RawMeshData {
                vert: mspec.uservert.clone(),
                normal: mspec.usernormal.clone(),
                texcoord: mspec.usertexcoord.clone(),
                face: mspec.userface.clone(),
                facenormal: mspec.userfacenormal.clone(),
                facetexcoord: mspec.userfacetexcoord.clone(),
                suggested_inertia: None,
                is_obj: false,
            }
        };

        if !tet.is_empty() {
            apply_mesh_user_transform(&mut node, mspec.refpos, mspec.refquat, mspec.scale);
            return Ok(LoadedFlexMesh {
                node,
                tet,
                vert: Vec::new(),
                face: Vec::new(),
                texcoord: raw.texcoord,
                facetexcoord: raw.facetexcoord,
            });
        }

        // Compile surface mesh and transform back to asset frame (matching `cmesh->Compile` + `ToAssetFrame`).
        let compiled = compile_mesh(&MeshCompileInput {
            name: mspec.name.clone(),
            raw,
            refpos: mspec.refpos,
            refquat: mspec.refquat,
            scale: mspec.scale,
            inertia: mspec.inertia,
            smoothnormal: mspec.smoothnormal,
            needhull: false,
            needsdf: false,
            maxhullvert: if mspec.maxhullvert == -1 {
                None
            } else {
                Some(mspec.maxhullvert)
            },
            needreorient: true,
            octree_max_depth: mspec.octree_maxdepth,
            octree_smoothing: 0,
        })
        .map_err(|e| SpecError::new(format!("mesh '{}': {e}", mspec.name)))?;

        let mut vert: Vec<f64> = compiled.vert.iter().map(|&v| f64::from(v)).collect();
        let pos = [
            real_to_f64(compiled.pos[0]),
            real_to_f64(compiled.pos[1]),
            real_to_f64(compiled.pos[2]),
        ];
        let quat = [
            real_to_f64(compiled.quat[0]),
            real_to_f64(compiled.quat[1]),
            real_to_f64(compiled.quat[2]),
            real_to_f64(compiled.quat[3]),
        ];
        to_asset_frame(&mut vert, pos, quat);

        return Ok(LoadedFlexMesh {
            node: Vec::new(),
            tet: Vec::new(),
            vert,
            face: compiled.face,
            texcoord: compiled.texcoord,
            facetexcoord: compiled.facetexcoord,
        });
    }

    // Load directly from file path.
    if fc.file.is_empty() {
        return Err(SpecError::new("File is required"));
    }
    let ext = FilePath::new(&fc.file).ext_lower();
    if !is_gmsh && ext == ".msh" {
        return Err(SpecError::new(
            "legacy MSH files are not supported in flexcomp",
        ));
    }

    let (bytes, rpath) = load_asset_bytes(
        &fc.file,
        &spec.modelfiledir,
        &spec.compiler.meshdir,
        spec.strippath,
        vfs,
    )?;
    let eff_ext = FilePath::new(&rpath).ext_lower();

    if is_gmsh || eff_ext == ".gmsh" {
        let g = decode_gmsh(&bytes)?;
        if g.dim == 3 {
            return Ok(LoadedFlexMesh {
                node: g.node,
                tet: g.elem,
                vert: Vec::new(),
                face: Vec::new(),
                texcoord: Vec::new(),
                facetexcoord: Vec::new(),
            });
        }
        return Ok(LoadedFlexMesh {
            node: Vec::new(),
            tet: Vec::new(),
            vert: g.node,
            face: g.elem,
            texcoord: Vec::new(),
            facetexcoord: Vec::new(),
        });
    }

    let mut raw = match eff_ext.as_str() {
        ".stl" => decode_stl(&bytes),
        ".obj" => decode_obj(&bytes),
        #[cfg(feature = "extensions")]
        ".ply" => crate::mesh::decode_ply(&bytes),
        _ => {
            return Err(SpecError::new(format!(
                "unsupported mesh extension '{eff_ext}' in flexcomp"
            )));
        }
    }
    .map_err(|e| SpecError::new(format!("flexcomp mesh decode error: {e}")))?;

    // Match `mjCFlexcomp::MakeMesh` (`local_mesh.LoadFromResource(resource, /*remove_repeated=*/true)`):
    // weld identical 3D vertex positions in first-appearance order and remap face indices while
    // keeping `texcoord` and `facetexcoord` untouched.
    let vert = dedup_mesh_vertices(&raw.vert, &mut raw.face)?;

    Ok(LoadedFlexMesh {
        node: Vec::new(),
        tet: Vec::new(),
        vert,
        face: raw.face,
        texcoord: raw.texcoord,
        facetexcoord: raw.facetexcoord,
    })
}

/// Deduplicate vertices by exact `f32` position (`mjCMesh::ProcessVertices(..., true)`),
/// preserving first-appearance order and remapping face indices.
fn dedup_mesh_vertices(vert: &[f32], face: &mut [i32]) -> Result<Vec<f64>, SpecError> {
    if !vert.len().is_multiple_of(3) {
        return Err(SpecError::new("vertex data must be a multiple of 3"));
    }
    if !face.len().is_multiple_of(3) {
        return Err(SpecError::new("face data must be a multiple of 3"));
    }
    let nvert = vert.len() / 3;
    let canon = |x: f32| -> u32 {
        if x == 0.0 {
            0.0_f32.to_bits()
        } else {
            x.to_bits()
        }
    };
    let mut map: std::collections::HashMap<[u32; 3], i32> =
        std::collections::HashMap::with_capacity(nvert);
    let mut unique: Vec<f64> = Vec::with_capacity(vert.len());
    let mut remap: Vec<i32> = Vec::with_capacity(nvert);
    for i in 0..nvert {
        let v0 = vert[3 * i];
        let v1 = vert[3 * i + 1];
        let v2 = vert[3 * i + 2];
        if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
            return Err(SpecError::new(format!(
                "vertex {i} has non-finite coordinates"
            )));
        }
        let key = [canon(v0), canon(v1), canon(v2)];
        let new_idx = if let Some(&idx) = map.get(&key) {
            idx
        } else {
            let idx = (unique.len() / 3) as i32;
            map.insert(key, idx);
            unique.push(f64::from(v0));
            unique.push(f64::from(v1));
            unique.push(f64::from(v2));
            idx
        };
        remap.push(new_idx);
    }
    if unique.len() < vert.len() {
        for idx in face.iter_mut() {
            if *idx < 0 || (*idx as usize) >= nvert {
                return Err(SpecError::new(format!(
                    "face vertex index {} out of range [0, {nvert})",
                    *idx
                )));
            }
            *idx = remap[*idx as usize];
        }
    }
    Ok(unique)
}

/// Expand a [`FlexcompSpec`] into bodies, joints, a [`FlexSpec`], and optional [`EqualitySpec`]s
/// attached under `parent_body` in `spec` (`mjCFlexcomp::Make`).
///
/// # Errors
/// Returns [`SpecError`] on invalid parameters, out-of-bounds mesh indices (`D-FLEXCOMP-MESH-OOB`),
/// blank active plugins (`D-FLEXCOMP-RIGID-PLUGIN`), missing assets, or invalid pins.
#[allow(clippy::missing_panics_doc, clippy::if_not_else)]
pub fn make_flexcomp(
    spec: &mut MjSpec,
    parent_body: &str,
    fc: &FlexcompSpec,
    vfs: Option<&MjVfs>,
) -> Result<(), SpecError> {
    let minv = real_to_f64(MJ_MINVAL);
    let maxv = real_to_f64(MJ_MAXVAL);

    if !fc.mesh.is_empty() && !matches!(fc.kind, FlexcompType::Mesh | FlexcompType::Gmsh) {
        return Err(SpecError::new(
            "mesh asset can only be used with flexcomp type mesh or gmsh",
        ));
    }
    if parent_body.is_empty() {
        return Err(SpecError::new("Parent body must have name"));
    }
    if find_body_mut(&mut spec.world, parent_body).is_none() {
        return Err(SpecError::new(format!(
            "Parent body '{parent_body}' not found"
        )));
    }

    // `D-FLEXCOMP-RIGID-PLUGIN`: validate active plugin before any early return (including `rigid`).
    let mut plugin_instance_name = fc.plugin.name.clone();
    if fc.plugin.active {
        if fc.plugin.plugin_name.is_empty() && fc.plugin.name.is_empty() {
            return Err(SpecError::new(format!(
                "blank plugin instance on flexcomp '{}'",
                fc.name
            )));
        }
        if plugin_instance_name.is_empty() {
            plugin_instance_name = format!("flexcomp_{}", fc.name);
        }
    }

    let mut flex = fc.flex.clone();
    let direct = matches!(
        fc.kind,
        FlexcompType::Direct | FlexcompType::Mesh | FlexcompType::Gmsh
    );

    if !(1..=3).contains(&flex.dim) {
        return Err(SpecError::new("Invalid dim, must be between 1 and 3"));
    }
    if fc.doftype == FlexcompDof::Quadratic && flex.elastic2d != 0 {
        return Err(SpecError::new(
            "dof='quadratic' is not supported with elastic2d; use dof='trilinear' with a finer cellcount",
        ));
    }
    if fc.equality == 3 && fc.doftype.is_interpolated() && flex.elastic2d != 0 {
        return Err(SpecError::new(
            "equality='strain' is not supported for interpolated shells (elastic2d != 'none'); use elastic2d='both' instead",
        ));
    }

    for k in 0..3 {
        if fc.count[k] < 1
            || (fc.doftype == FlexcompDof::Radial && fc.count[k] < 2 && flex.dim == 3)
        {
            return Err(SpecError::new("Count too small"));
        }
    }
    if grid_size(fc.count).is_none() {
        return Err(SpecError::new(
            "Count too large, the number of grid points must fit in an int",
        ));
    }

    let minspace = 2.0 * flex.radius + flex.margin;
    if !direct && (fc.spacing[0] < minspace || fc.spacing[1] < minspace || fc.spacing[2] < minspace)
    {
        return Err(SpecError::new("Spacing must be larger than geometry size"));
    }
    if fc.scale[0] < minv || fc.scale[1] < minv || fc.scale[2] < minv {
        return Err(SpecError::new("Scale must be larger than mjMINVAL"));
    }
    if fc.mass < minv || fc.inertiabox < minv {
        return Err(SpecError::new(
            "Mass and inertiabox must be larger than mjMINVAL",
        ));
    }
    if !matches!(fc.equality, 0 | 1 | 3) {
        return Err(SpecError::new(
            "Invalid edge equality, must be 0 (none), 1 (edge) or 3 (strain)",
        ));
    }

    // Resolve orientation and accumulate enclosing frame chain on `parent_body`.
    let mut pos = fc.pos;
    let mut quat = fc.quat;
    resolve_orientation(
        &mut quat,
        spec.compiler.degree,
        spec.compiler.eulerseq,
        &fc.alt,
    )
    .map_err(|e| SpecError::new(format!("flexcomp orientation error: {e}")))?;

    if let Some(mut fidx) = fc.frame {
        let par_ref = find_body_mut(&mut spec.world, parent_body).expect("parent exists");
        let mut steps = 0_usize;
        loop {
            let f = par_ref
                .frames
                .get(fidx)
                .ok_or_else(|| SpecError::new("invalid frame index in flexcomp"))?;
            let mut fquat = f.quat;
            resolve_orientation(
                &mut fquat,
                spec.compiler.degree,
                spec.compiler.eulerseq,
                &f.alt,
            )
            .map_err(|e| SpecError::new(format!("flexcomp frame orientation error: {e}")))?;
            norm_vec(&mut fquat);
            let mut acc_p = f.pos;
            let mut acc_q = fquat;
            frame_accum(&mut acc_p, &mut acc_q, pos, quat);
            pos = acc_p;
            quat = acc_q;
            if let Some(pf) = f.parent_frame {
                fidx = pf;
                steps += 1;
                if steps > par_ref.frames.len() {
                    return Err(SpecError::new("cyclic frame hierarchy in flexcomp"));
                }
            } else {
                break;
            }
        }
    }

    // Type-specific geometry generation.
    let mut point = fc.point.clone();
    let mut element = fc.element.clone();
    let mut texcoord = fc.texcoord.clone();
    let mut elemtexcoord = fc.elemtexcoord.clone();

    match fc.kind {
        FlexcompType::Grid | FlexcompType::Circle => {
            let dim = flex.dim;
            let needtex =
                texcoord.is_empty() && need_texcoord(&flex, dim, fc.doftype, fc.gen_texcoord);
            let circle = dim == 1 && fc.kind == FlexcompType::Circle;
            let (pts, elems, tcs) = if circle {
                (
                    make_circle_data(fc.count, fc.spacing),
                    Vec::new(),
                    Vec::new(),
                )
            } else {
                grid_data(fc.count, fc.spacing, dim, false, needtex)
            };
            point.extend_from_slice(&pts);
            texcoord.extend_from_slice(&tcs);
            if dim == 1 {
                let n = pts.len() / 3;
                if n > 0 {
                    let nedge = if circle { n } else { n - 1 };
                    for i in 0..nedge {
                        element.push(i as i32);
                        element.push(((i + 1) % n) as i32);
                    }
                }
            } else {
                element.extend_from_slice(&elems);
            }
            if element.is_empty() {
                return Err(SpecError::new("No elements were created in grid"));
            }
        }
        FlexcompType::Square | FlexcompType::Disc => {
            flex.dim = 2;
            let needtex =
                texcoord.is_empty() && need_texcoord(&flex, 2, fc.doftype, fc.gen_texcoord);
            let (pts, elems, tcs) = if fc.kind == FlexcompType::Disc {
                make_disc_data(fc.count, fc.spacing, needtex)
            } else {
                grid_data(fc.count, fc.spacing, 2, false, needtex)
            };
            point.extend_from_slice(&pts);
            element.extend_from_slice(&elems);
            texcoord.extend_from_slice(&tcs);
            if element.is_empty() {
                return Err(SpecError::new("No elements were created in grid"));
            }
        }
        FlexcompType::Box | FlexcompType::Cylinder | FlexcompType::Ellipsoid => {
            let dim = flex.dim;
            let needtex = texcoord.is_empty() && !flex.material.is_empty();
            let shape = match fc.kind {
                FlexcompType::Cylinder => BoxShape::Cylinder,
                FlexcompType::Ellipsoid => BoxShape::Ellipsoid,
                _ => BoxShape::Box,
            };
            let (pts, elems, tcs) = box_data(fc.count, fc.spacing, dim, needtex, true, shape);
            point.extend_from_slice(&pts);
            element.extend_from_slice(&elems);
            texcoord.extend_from_slice(&tcs);
            if element.is_empty() {
                return Err(SpecError::new("No elements were created in box"));
            }
        }
        FlexcompType::Mesh | FlexcompType::Gmsh => {
            let is_gmsh = fc.kind == FlexcompType::Gmsh;
            let loaded = load_flexcomp_mesh(spec, fc, is_gmsh, vfs)?;
            if !loaded.tet.is_empty() {
                if fc.has_dim && flex.dim != 3 {
                    return Err(SpecError::new(if is_gmsh {
                        "flexcomp dim does not match GMSH mesh dimensionality"
                    } else {
                        "flexcomp dim does not match mesh dimensionality"
                    }));
                }
                flex.dim = 3;
                if loaded.node.is_empty() {
                    return Err(SpecError::new(if is_gmsh {
                        "GMSH mesh has no nodes"
                    } else {
                        "mesh has no nodes"
                    }));
                }
                point = loaded.node;
                element = loaded.tet;
                if !loaded.texcoord.is_empty() && loaded.texcoord.len() == 2 * (point.len() / 3) {
                    texcoord = loaded.texcoord;
                }
            } else {
                if is_gmsh {
                    if fc.has_dim && flex.dim != 2 {
                        return Err(SpecError::new(
                            "flexcomp dim does not match GMSH mesh dimensionality",
                        ));
                    }
                    flex.dim = 2;
                }
                if flex.dim < 1 {
                    return Err(SpecError::new("Flex dim must be at least 1 for mesh"));
                }
                if loaded.vert.is_empty() || loaded.face.is_empty() {
                    return Err(SpecError::new(if is_gmsh {
                        "unsupported GMSH mesh dimensionality"
                    } else {
                        "Vertex and face data required"
                    }));
                }
                point = loaded.vert;
                let npnt_mesh = point.len() / 3;
                let has_tc = !loaded.texcoord.is_empty();
                if has_tc {
                    texcoord = loaded.texcoord;
                }
                if flex.dim == 2 {
                    element = loaded.face;
                    if has_tc {
                        elemtexcoord = loaded.facetexcoord;
                    }
                } else if flex.dim == 1 {
                    element.clear();
                    element.reserve(loaded.face.len() * 2 / 3);
                    if has_tc && !loaded.facetexcoord.is_empty() {
                        elemtexcoord.clear();
                        elemtexcoord.reserve(loaded.facetexcoord.len() * 2 / 3);
                    }
                    for i in (0..loaded.face.len()).step_by(3) {
                        if i + 2 >= loaded.face.len() {
                            break;
                        }
                        element.push(loaded.face[i]);
                        element.push(loaded.face[i + 1]);
                        if has_tc && i + 1 < loaded.facetexcoord.len() {
                            elemtexcoord.push(loaded.facetexcoord[i]);
                            elemtexcoord.push(loaded.facetexcoord[i + 1]);
                        }
                    }
                } else {
                    if !fc.has_origin {
                        return Err(SpecError::new(
                            "origin must be specified for mesh flexcomps if dim=3",
                        ));
                    }
                    if !loaded.face.len().is_multiple_of(3) {
                        return Err(SpecError::new("mesh face length must be a multiple of 3"));
                    }
                    // `D-FLEXCOMP-MESH-OOB`: validate every face vertex index against `npnt_mesh`
                    // BEFORE offsetting by +1 and indexing `point`.
                    for (fi, &v) in loaded.face.iter().enumerate() {
                        if v < 0 || (v as usize) >= npnt_mesh {
                            return Err(SpecError::new(format!(
                                "mesh face index {fi} vertex {v} out of range (npnt = {npnt_mesh})"
                            )));
                        }
                    }
                    let mut pts_with_origin = Vec::with_capacity(point.len() + 3);
                    pts_with_origin.extend_from_slice(&fc.origin);
                    pts_with_origin.extend_from_slice(&point);
                    point = pts_with_origin;
                    if has_tc {
                        let mut tc_with_origin = Vec::with_capacity(texcoord.len() + 2);
                        tc_with_origin.extend_from_slice(&[0.0, 0.0]);
                        tc_with_origin.extend_from_slice(&texcoord);
                        texcoord = tc_with_origin;
                        elemtexcoord.clear();
                    }
                    element.clear();
                    for i in (0..loaded.face.len()).step_by(3) {
                        let t0 = (loaded.face[i] as usize) + 1;
                        let t1 = (loaded.face[i + 1] as usize) + 1;
                        let t2 = (loaded.face[i + 2] as usize) + 1;
                        let e1 = [
                            point[3 * t0] - fc.origin[0],
                            point[3 * t0 + 1] - fc.origin[1],
                            point[3 * t0 + 2] - fc.origin[2],
                        ];
                        let e2 = [
                            point[3 * t1] - fc.origin[0],
                            point[3 * t1 + 1] - fc.origin[1],
                            point[3 * t1 + 2] - fc.origin[2],
                        ];
                        let e3 = [
                            point[3 * t2] - fc.origin[0],
                            point[3 * t2 + 1] - fc.origin[1],
                            point[3 * t2 + 2] - fc.origin[2],
                        ];
                        let nrm = cross3(e1, e2);
                        if dot3(nrm, e3) < minv {
                            continue;
                        }
                        element.push(0);
                        element.push(t0 as i32);
                        element.push(t1 as i32);
                        element.push(t2 as i32);
                        if has_tc && i + 2 < loaded.facetexcoord.len() {
                            elemtexcoord.push(0);
                            elemtexcoord.push(loaded.facetexcoord[i] + 1);
                            elemtexcoord.push(loaded.facetexcoord[i + 1] + 1);
                            elemtexcoord.push(loaded.facetexcoord[i + 2] + 1);
                        }
                    }
                }
            }
        }
        FlexcompType::Direct => {
            if flex.dim == 1
                && element.is_empty()
                && point.len() >= 6
                && point.len().is_multiple_of(3)
            {
                let n = point.len() / 3;
                for i in 0..n - 1 {
                    element.push(i as i32);
                    element.push((i + 1) as i32);
                }
            }
        }
    }

    // Default flatskin shading for box, cylinder, and 3D grid unless explicitly set.
    if !fc.has_flatskin
        && (matches!(fc.kind, FlexcompType::Box | FlexcompType::Cylinder)
            || (fc.kind == FlexcompType::Grid && flex.dim == 3))
    {
        flex.flatskin = true;
    }

    // Validate pin sizes.
    let dim_u = flex.dim as usize;
    if !fc.pinrange.len().is_multiple_of(2) {
        return Err(SpecError::new("Pin range number must be multiple of 2"));
    }
    if !fc.pingrid.len().is_multiple_of(dim_u) {
        return Err(SpecError::new("Pin grid number must be multiple of dim"));
    }
    if !fc.pingridrange.len().is_multiple_of(2 * dim_u) {
        return Err(SpecError::new(
            "Pin grid range number of must be multiple of 2*dim",
        ));
    }
    if fc.kind != FlexcompType::Grid
        && !(fc.pingrid.is_empty() && fc.pingridrange.is_empty())
        && !fc.doftype.is_interpolated()
    {
        return Err(SpecError::new(
            "Pin grid(range) can only be used with grid or interpolated",
        ));
    }
    if flex.dim == 1 && !(fc.pingrid.is_empty() && fc.pingridrange.is_empty()) {
        return Err(SpecError::new("Pin grid(range) cannot be used with dim=1"));
    }

    if point.is_empty() || element.is_empty() {
        return Err(SpecError::new("Point and element required"));
    }
    if !point.len().is_multiple_of(3) {
        return Err(SpecError::new("Point size must be a multiple of 3"));
    }
    if !element.len().is_multiple_of(dim_u + 1) {
        return Err(SpecError::new("Element size must be a multiple of dim+1"));
    }

    let mut npnt = point.len() / 3;
    for (i, &v) in element.iter().enumerate() {
        if v < 0 || (v as usize) >= npnt {
            return Err(SpecError::new(format!(
                "element {i} has point id {v}, number of points is {npnt}"
            )));
        }
    }
    if !texcoord.is_empty() && elemtexcoord.is_empty() && texcoord.len() != 2 * npnt {
        return Err(SpecError::new(
            "two texture coordinates per vertex expected",
        ));
    }

    // Apply scaling for direct/mesh/gmsh types.
    if direct && fc.scale != [1.0, 1.0, 1.0] {
        for i in 0..npnt {
            point[3 * i] *= fc.scale[0];
            point[3 * i + 1] *= fc.scale[1];
            point[3 * i + 2] *= fc.scale[2];
        }
    }

    // Apply pose transform to points.
    for i in 0..npnt {
        let p = rot_vec_quat([point[3 * i], point[3 * i + 1], point[3 * i + 2]], quat);
        point[3 * i] = p[0] + pos[0];
        point[3 * i + 1] = p[1] + pos[1];
        point[3 * i + 2] = p[2] + pos[2];
    }

    // Compute bounding box of points.
    let mut minmax = [maxv, maxv, maxv, -maxv, -maxv, -maxv];
    for i in 0..npnt {
        for j in 0..3 {
            minmax[j] = minmax[j].min(point[3 * i + j]);
            minmax[j + 3] = minmax[j + 3].max(point[3 * i + j]);
        }
    }

    // Interpolated node count & pin grid check dimensions.
    let mut nnode = 0_usize;
    let mut count_check = fc.count;
    if fc.doftype.is_interpolated() {
        let order = if fc.doftype == FlexcompDof::Trilinear {
            1
        } else {
            2
        };
        let (cx, cy, cz) = if fc.cellcount[0] >= 0 || fc.cellcount[1] >= 0 || fc.cellcount[2] >= 0 {
            (fc.cellcount[0], fc.cellcount[1], fc.cellcount[2])
        } else {
            (1, 1, 1)
        };
        if cx == 0 || cy == 0 || cz == 0 {
            return Err(SpecError::new("cellcount must be positive"));
        }
        let ncell = [cx, cy, cz];
        for k in 0..3 {
            if ncell[k] > 0 && ncell[k] <= (i32::MAX - 1) / order {
                count_check[k] = ncell[k] * order + 1;
            } else {
                count_check[k] = -1;
            }
        }
        nnode = grid_size(count_check).ok_or_else(|| {
            SpecError::new(
                "cellcount is negative or too large, the number of nodes must fit in an int",
            )
        })?;
    }

    let grid_id_2d = |ix: i32, iy: i32| -> usize {
        if fc.doftype.is_interpolated() {
            let order = if fc.doftype == FlexcompDof::Trilinear {
                1
            } else {
                2
            };
            let cy = if fc.cellcount[0] >= 0 {
                fc.cellcount[1]
            } else {
                1
            };
            (ix * (cy * order + 1) + iy) as usize
        } else {
            (ix * fc.count[1] + iy) as usize
        }
    };
    let grid_id_3d = |ix: i32, iy: i32, iz: i32| -> usize {
        if fc.doftype.is_interpolated() {
            let order = if fc.doftype == FlexcompDof::Trilinear {
                1
            } else {
                2
            };
            let cy = if fc.cellcount[0] >= 0 {
                fc.cellcount[1]
            } else {
                1
            };
            let cz = if fc.cellcount[0] >= 0 {
                fc.cellcount[2]
            } else {
                1
            };
            let ny = cy * order + 1;
            let nz = cz * order + 1;
            (ix * ny * nz + iy * nz + iz) as usize
        } else {
            (ix * fc.count[1] * fc.count[2] + iy * fc.count[2] + iz) as usize
        }
    };

    let npin = if nnode > 0 { nnode } else { npnt };
    let mut rigid = fc.rigid;
    let mut centered = false;
    let mut pinned = vec![rigid; npnt.max(nnode)];

    if !rigid {
        for &pid in &fc.pinid {
            if pid < 0 || (pid as usize) >= npin {
                return Err(SpecError::new("pinid out of range"));
            }
            pinned[pid as usize] = true;
        }
        for chunk in fc.pinrange.as_chunks::<2>().0 {
            let (lo, hi) = (chunk[0], chunk[1]);
            if lo < 0 || (lo as usize) >= npin || hi < 0 || (hi as usize) >= npin {
                return Err(SpecError::new("pinrange out of range"));
            }
            for k in lo..=hi {
                pinned[k as usize] = true;
            }
        }
        for chunk in fc.pingrid.chunks_exact(dim_u) {
            for k in 0..dim_u {
                if chunk[k] < 0 || chunk[k] >= count_check[k] {
                    return Err(SpecError::new("pingrid out of range"));
                }
            }
            if flex.dim == 2 {
                pinned[grid_id_2d(chunk[0], chunk[1])] = true;
            } else if flex.dim == 3 {
                pinned[grid_id_3d(chunk[0], chunk[1], chunk[2])] = true;
            }
        }
        for chunk in fc.pingridrange.chunks_exact(2 * dim_u) {
            for k in 0..2 * dim_u {
                if chunk[k] < 0 || chunk[k] >= count_check[k % dim_u] {
                    return Err(SpecError::new("pingridrange out of range"));
                }
            }
            if flex.dim == 2 {
                for ix in chunk[0]..=chunk[2] {
                    for iy in chunk[1]..=chunk[3] {
                        pinned[grid_id_2d(ix, iy)] = true;
                    }
                }
            } else if flex.dim == 3 {
                for ix in chunk[0]..=chunk[3] {
                    for iy in chunk[1]..=chunk[4] {
                        for iz in chunk[2]..=chunk[5] {
                            pinned[grid_id_3d(ix, iy, iz)] = true;
                        }
                    }
                }
            }
        }

        if fc.doftype == FlexcompDof::Radial {
            pinned[0] = true;
        }

        let allpin = (0..npin).all(|i| pinned[i]);
        let nopin = (0..npin).all(|i| !pinned[i]);
        if allpin {
            rigid = true;
        } else if nopin {
            centered = true;
        }
    }

    // Remove unreferenced vertices for Direct / Mesh / Gmsh.
    let mut used = vec![true; npnt];
    if direct {
        used.fill(false);
        for &v in &element {
            used[v as usize] = true;
        }
        let mut has_unused = false;
        let mut reindex = vec![0_i32; npnt];
        for i in 0..npnt {
            if !used[i] {
                has_unused = true;
                for k in (i + 1)..npnt {
                    reindex[k] -= 1;
                }
            }
        }
        if has_unused {
            for e in &mut element {
                *e += reindex[*e as usize];
            }
            let mut new_npnt = 0_usize;
            for i in 0..npnt {
                if used[i] {
                    point[3 * new_npnt] = point[3 * i];
                    point[3 * new_npnt + 1] = point[3 * i + 1];
                    point[3 * new_npnt + 2] = point[3 * i + 2];
                    if !texcoord.is_empty() && elemtexcoord.is_empty() {
                        texcoord[2 * new_npnt] = texcoord[2 * i];
                        texcoord[2 * new_npnt + 1] = texcoord[2 * i + 1];
                    }
                    if nnode == 0 {
                        pinned[new_npnt] = pinned[i];
                    }
                    new_npnt += 1;
                }
            }
            point.truncate(3 * new_npnt);
            if !texcoord.is_empty() && elemtexcoord.is_empty() {
                texcoord.truncate(2 * new_npnt);
            }
            if nnode == 0 {
                pinned.truncate(new_npnt);
            }
            used.clear();
            used.resize(new_npnt, true);
            npnt = new_npnt;
        }
    }

    // Populate base FlexSpec fields.
    let interp = fc.doftype.is_interpolated();
    if fc.yield_single && flex.elastic2d == 0 && (interp || (flex.dim != 1 && flex.dim != 2)) {
        flex.stressyield[1] = 0.0;
    }
    flex.name.clone_from(&fc.name);
    flex.elem.clone_from(&element);
    flex.texcoord = texcoord;
    flex.elemtexcoord = elemtexcoord;
    flex.vertbody.clear();
    flex.nodebody.clear();
    flex.vert.clear();
    flex.node.clear();
    if !centered {
        flex.vert.clone_from(&point);
    }

    // Rigid flexcomp: attach to parent body (plus plugin if active: `D-FLEXCOMP-RIGID-PLUGIN`).
    if rigid {
        flex.vertbody.push(parent_body.to_owned());
        if fc.plugin.active {
            let par = find_body_mut(&mut spec.world, parent_body).expect("parent exists");
            attach_plugin(par, &fc.plugin, &plugin_instance_name);
        }
        spec.flexes.push(flex);
        return Ok(());
    }

    // Validate 1D box-section requirement before mutating `spec`.
    if flex.dim == 1
        && flex.young > 0.0
        && flex.section == FlexSection::Box
        && fc.doftype != FlexcompDof::Full
    {
        return Err(SpecError::new(
            "1D flexcomp elasticity with box section requires dof='full' so per-edge twist joints can be created",
        ));
    }

    let bodymass = fc.mass / (npnt as f64);
    let bodyinertia = bodymass * (2.0 * fc.inertiabox * fc.inertiabox) / 3.0;

    let base_joint = spec.default_joint("main");

    // Generate vertex bodies (non-interpolated) or record parent vertbody (interpolated).
    let mut new_child_bodies: Vec<BodySpec> = Vec::new();
    let mut attach_plugin_to_parent = false;
    for i in 0..npnt {
        if !used[i] {
            continue;
        }
        if interp || pinned[i] {
            flex.vertbody.push(parent_body.to_owned());
            if fc.plugin.active {
                attach_plugin_to_parent = true;
            }
        } else {
            let mut pb = BodySpec::new(format!("{}_{i}", fc.name));
            pb.pos = [point[3 * i], point[3 * i + 1], point[3 * i + 2]];
            pb.ipos = [0.0; 3];
            pb.mass = bodymass;
            pb.inertia = [bodyinertia; 3];
            pb.explicitinertial = true;

            match fc.doftype {
                FlexcompDof::Radial => {
                    let mut axis = pb.pos;
                    norm_vec(&mut axis);
                    let mut jnt = base_joint.clone();
                    jnt.kind = JointType::Slide;
                    jnt.pos = [0.0; 3];
                    jnt.axis = axis;
                    pb.add_joint(jnt);
                }
                FlexcompDof::Full => add_slide_joints(&mut pb, 3, &base_joint),
                FlexcompDof::Dof2d => add_slide_joints(&mut pb, 2, &base_joint),
                FlexcompDof::Trilinear | FlexcompDof::Quadratic => {}
            }

            flex.vertbody.push(pb.name.clone());
            if !centered {
                point[3 * i] = 0.0;
                point[3 * i + 1] = 0.0;
                point[3 * i + 2] = 0.0;
            }
            if fc.plugin.active {
                attach_plugin(&mut pb, &fc.plugin, &plugin_instance_name);
            }
            new_child_bodies.push(pb);
        }
    }

    // Generate 1D elastic open-rod per-edge twist bodies on `world`.
    let mut twist_bodies: Vec<BodySpec> = Vec::new();
    if flex.dim == 1
        && fc.doftype == FlexcompDof::Full
        && flex.young > 0.0
        && let Some(chain_verts) = extract_open_rod_chain_elem(npnt, &element)
    {
        let nedge = chain_verts.len() - 1;
        let root_clamped = pinned[chain_verts[0] as usize] && pinned[chain_verts[1] as usize];
        let tail_clamped = nedge >= 3
            && pinned[chain_verts[nedge - 1] as usize]
            && pinned[chain_verts[nedge] as usize];
        let polar = if flex.section == FlexSection::Box {
            (flex.sectionsize[0] * flex.sectionsize[0] + flex.sectionsize[1] * flex.sectionsize[1])
                / 3.0
        } else {
            flex.radius * flex.radius / 2.0
        };
        let edgemass = fc.mass / (nedge as f64);
        let twistinertia = if edgemass * polar > minv {
            edgemass * polar
        } else {
            bodymass
        };
        let e_start = usize::from(root_clamped);
        let e_end = if tail_clamped { nedge - 1 } else { nedge };
        for e in e_start..e_end {
            let tname = if e < nedge - 1 {
                format!("{}_twist_{e}", fc.name)
            } else {
                format!("{}_twist", fc.name)
            };
            let mut tb = BodySpec::new(tname.clone());
            tb.pos = [0.0; 3];
            tb.ipos = [0.0; 3];
            tb.mass = 1e-9;
            let ti = twistinertia.max(1e-9);
            tb.inertia = [ti; 3];
            tb.explicitinertial = true;
            let mut tj = base_joint.clone();
            tj.name = tname;
            tj.kind = JointType::Hinge;
            tj.pos = [0.0; 3];
            tj.axis = [1.0, 0.0, 0.0];
            tb.add_joint(tj);
            twist_bodies.push(tb);
        }
    }

    // Create interpolated nodal lattice or shrink-wrapped shell cage.
    let mut cell_empty: Vec<bool> = Vec::new();
    if interp {
        flex.order = if fc.doftype == FlexcompDof::Trilinear {
            1
        } else {
            2
        };
        if fc.cellcount[0] >= 0 {
            flex.cellcount = fc.cellcount;
        }
        let nx = (flex.cellcount[0] * flex.order + 1) as usize;
        let ny = (flex.cellcount[1] * flex.order + 1) as usize;
        let nz = (flex.cellcount[2] * flex.order + 1) as usize;

        if flex.elastic2d != 0 {
            let surf_tris = extract_boundary_triangles(flex.dim, &element);
            let (cage_pos, cage_quads, grid_to_cage) =
                shrink_wrap_cage(nx, ny, nz, minmax, &point, &surf_tris);
            let nc = box_surface_node_count(nx as i32, ny as i32, nz as i32)
                .ok_or_else(|| SpecError::new("invalid shell cage dimensions"))?;

            let mut node_area = vec![0.0_f64; nc];
            for q in &cage_quads {
                let p0 = [
                    cage_pos[3 * q[0]],
                    cage_pos[3 * q[0] + 1],
                    cage_pos[3 * q[0] + 2],
                ];
                let p1 = [
                    cage_pos[3 * q[1]],
                    cage_pos[3 * q[1] + 1],
                    cage_pos[3 * q[1] + 2],
                ];
                let p2 = [
                    cage_pos[3 * q[2]],
                    cage_pos[3 * q[2] + 1],
                    cage_pos[3 * q[2] + 2],
                ];
                let p3 = [
                    cage_pos[3 * q[3]],
                    cage_pos[3 * q[3] + 1],
                    cage_pos[3 * q[3] + 2],
                ];
                let e1 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let e2 = [p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2]];
                let cr = cross3(e1, e2);
                let qa = 0.5 * dot3(cr, cr).sqrt();
                for &c in q {
                    node_area[c] += 0.25 * qa;
                }
            }

            if centered {
                'pin_scan: for gi in 0..nx {
                    for gj in 0..ny {
                        for gk in 0..nz {
                            let gidx = (gi * ny + gj) * nz + gk;
                            if grid_to_cage[gidx] >= 0 && pinned[gidx] {
                                centered = false;
                                break 'pin_scan;
                            }
                        }
                    }
                }
            }

            let mut node = vec![0.0_f64; 3 * nc];
            let mut node_bodies: Vec<BodySpec> = Vec::new();
            for gi in 0..nx {
                for gj in 0..ny {
                    for gk in 0..nz {
                        let gidx = (gi * ny + gj) * nz + gk;
                        let c = grid_to_cage[gidx];
                        if c < 0 {
                            continue;
                        }
                        let cu = c as usize;
                        let npos = [cage_pos[3 * cu], cage_pos[3 * cu + 1], cage_pos[3 * cu + 2]];
                        if pinned[gidx] {
                            node[3 * cu..3 * cu + 3].copy_from_slice(&npos);
                            flex.nodebody.push(parent_body.to_owned());
                            continue;
                        }
                        let nmass = if node_area[cu] > minv {
                            node_area[cu]
                        } else {
                            1.0
                        };
                        let nb = make_node_body(
                            &fc.name,
                            gi,
                            gj,
                            gk,
                            npos,
                            nmass,
                            fc.inertiabox,
                            &base_joint,
                        );
                        flex.nodebody.push(nb.name.clone());
                        node_bodies.push(nb);
                    }
                }
            }
            normalize_body_masses(&mut node_bodies, fc.mass);
            new_child_bodies.extend(node_bodies);
            if !centered {
                flex.node = node;
            }
        } else {
            let ngrid = nx * ny * nz;
            let nelem = element.len() / (dim_u + 1);
            let fcm = compute_cell_empty(
                flex.cellcount,
                flex.order,
                &point,
                &element,
                nelem,
                flex.dim,
                minmax,
            )?;
            cell_empty.clone_from(&fcm.cell_empty);

            for gi in 0..nx {
                for gj in 0..ny {
                    for gk in 0..nz {
                        if node_in_empty_cells(flex.cellcount, flex.order, &cell_empty, gi, gj, gk)
                        {
                            pinned[gi * ny * nz + gj * nz + gk] = true;
                        }
                    }
                }
            }

            if centered && pinned[..ngrid].iter().any(|&p| p) {
                centered = false;
            }

            let mut node = vec![0.0_f64; 3 * ngrid];
            let mut node_bodies: Vec<BodySpec> = Vec::new();
            let mut idx = 0_usize;
            for gi in 0..nx {
                for gj in 0..ny {
                    for gk in 0..nz {
                        let s = (gi as f64) / f64::from(flex.cellcount[0] * flex.order);
                        let t = (gj as f64) / f64::from(flex.cellcount[1] * flex.order);
                        let u = (gk as f64) / f64::from(flex.cellcount[2] * flex.order);
                        let npos = [
                            minmax[0] + s * (minmax[3] - minmax[0]),
                            minmax[1] + t * (minmax[4] - minmax[1]),
                            minmax[2] + u * (minmax[5] - minmax[2]),
                        ];
                        if pinned[idx] {
                            node[3 * idx..3 * idx + 3].copy_from_slice(&npos);
                            flex.nodebody.push(parent_body.to_owned());
                            idx += 1;
                            continue;
                        }
                        let nmass = node_mass_weight(flex.cellcount, flex.order, &fcm, gi, gj, gk)?;
                        let nb = make_node_body(
                            &fc.name,
                            gi,
                            gj,
                            gk,
                            npos,
                            nmass,
                            fc.inertiabox,
                            &base_joint,
                        );
                        flex.nodebody.push(nb.name.clone());
                        node_bodies.push(nb);
                        idx += 1;
                    }
                }
            }
            normalize_body_masses(&mut node_bodies, fc.mass);
            new_child_bodies.extend(node_bodies);
            if !centered {
                flex.node = node;
            }
        }
    }

    if !centered || interp {
        flex.vert = point;
    }

    // Commit generated bodies, flex, and equalities to `spec`.
    {
        let par = find_body_mut(&mut spec.world, parent_body).expect("parent exists");
        if attach_plugin_to_parent {
            attach_plugin(par, &fc.plugin, &plugin_instance_name);
        }
        for cb in new_child_bodies {
            par.add_body(cb);
        }
    }
    for tb in twist_bodies {
        spec.world.add_body(tb);
    }

    if fc.equality == 1 {
        spec.equalities.push(EqualitySpec {
            kind: EqualityType::Flex,
            active: true,
            name1: fc.name.clone(),
            solref: fc.eq_solref,
            solimp: fc.eq_solimp,
            ..EqualitySpec::default()
        });
    } else if fc.equality == 3 {
        let cx = flex.cellcount[0] as usize;
        let cy = flex.cellcount[1] as usize;
        let cz = flex.cellcount[2] as usize;
        for ci in 0..cx {
            for cj in 0..cy {
                for ck in 0..cz {
                    if !cell_empty.is_empty() && cell_empty[ci * cy * cz + cj * cz + ck] {
                        continue;
                    }
                    let mut eq = EqualitySpec {
                        kind: EqualityType::FlexStrain,
                        active: true,
                        name1: fc.name.clone(),
                        solref: fc.eq_solref,
                        solimp: fc.eq_solimp,
                        ..EqualitySpec::default()
                    };
                    eq.data[0] = ci as f64;
                    eq.data[1] = cj as f64;
                    eq.data[2] = ck as f64;
                    spec.equalities.push(eq);
                }
            }
        }
    }

    spec.flexes.push(flex);
    Ok(())
}
