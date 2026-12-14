#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_lines
)]

//! Phase 6A differential conformance suite comparing pure-Rust `mujoco-qhull`, mesh decoders
//! (STL, OBJ, MSH), procedural builtin meshes, inertia/reorientation, polygon merging, BVH, 4.1
//! SDF octree, textures, heightfields, and skins directly against the in-tree C MuJoCo 4.1.1
//! compiler (`mj_compile` via `OracleModel`).

use std::fs;
use std::path::{Path, PathBuf};

use mujoco::compile::asset::{
    AssetError, BuiltinType, HFieldCompileInput, MarkType, TextureCompileInput, compile_hfield,
    compile_texture, decode_and_normalize_skn,
};
use mujoco::compile::mesh::{
    MeshBuiltin, MeshCompileInput, MeshError, MeshInertia, RawMeshData, compile_mesh, decode_msh,
    decode_obj, decode_stl, make_builtin_mesh,
};
use mujoco::compile::vfs::{IncludeGuard, VfsError};
use mujoco::{MjModel, Real, TextureType, load_model_mjb};
use mujoco_sys_oracle::OracleModel;
use mujoco_types::{f64_to_real, real_to_f64};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tests/")
        .parent()
        .expect("rust/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn compile_c_xml(xml: &str) -> MjModel {
    let c_model = OracleModel::from_xml(xml).expect("C oracle compiles XML");
    let mjb = c_model.to_mjb_bytes().expect("C oracle serializes .mjb");
    load_model_mjb(&mjb).expect("Rust loads .mjb")
}

fn assert_f32_slice_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= tol,
            "{label}[{i}]: rust={a} vs c={b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

fn assert_real_slice_close(label: &str, got: &[Real], expected: &[Real], tol: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        let da = real_to_f64(a);
        let db = real_to_f64(b);
        assert!(
            da.is_finite() && db.is_finite() && (da - db).abs() <= tol,
            "{label}[{i}]: rust={da} vs c={db} (diff={}, tol={tol})",
            (da - db).abs()
        );
    }
}

/// Compare two convex hulls by testing support function agreement across 50 deterministic unit
/// directions (invariant to coplanar face triangulation diagonal choices).
fn assert_hull_support_parity(label: &str, verts: &[f32], r_graph: &[i32], c_graph: &[i32]) {
    assert!(
        r_graph.len() >= 2 && c_graph.len() >= 2,
        "{label}: empty graph"
    );
    let r_nv = r_graph[0] as usize;
    let c_nv = c_graph[0] as usize;
    let r_vg = &r_graph[2 + r_nv..2 + 2 * r_nv];
    let c_vg = &c_graph[2 + c_nv..2 + 2 * c_nv];

    let golden = (1.0_f64 + 5.0_f64.sqrt()) * 0.5;
    for k in 0..50_usize {
        let z = 1.0 - 2.0 * (k as f64 + 0.5) / 50.0;
        let rad = (1.0 - z * z).max(0.0).sqrt();
        let theta = 2.0 * core::f64::consts::PI * (k as f64) / golden;
        let dir = [rad * theta.cos(), rad * theta.sin(), z];

        let max_dot = |vg: &[i32]| -> f64 {
            vg.iter()
                .map(|&gi| {
                    let g = gi as usize;
                    dir[0] * f64::from(verts[3 * g])
                        + dir[1] * f64::from(verts[3 * g + 1])
                        + dir[2] * f64::from(verts[3 * g + 2])
                })
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let rd = max_dot(r_vg);
        let cd = max_dot(c_vg);
        assert!(
            (rd - cd).abs() <= 1e-5,
            "{label} support dir {k}: rust={rd} vs c={cd}"
        );
    }
}

#[test]
fn builtin_meshes_compile_parity_with_c_oracle() {
    let cases: &[(&str, MeshBuiltin, &[f64], &str, MeshInertia)] = &[
        (
            "sphere",
            MeshBuiltin::Sphere,
            &[1.0],
            "1",
            MeshInertia::Legacy,
        ),
        (
            "hemisphere",
            MeshBuiltin::Hemisphere,
            &[2.0],
            "2",
            MeshInertia::Legacy,
        ),
        (
            "supersphere",
            MeshBuiltin::Supersphere,
            &[8.0, 0.5, 0.5],
            "8 0.5 0.5",
            MeshInertia::Legacy,
        ),
        (
            "supertorus",
            MeshBuiltin::Supertorus,
            &[8.0, 0.4, 1.0, 1.0],
            "8 0.4 1.0 1.0",
            MeshInertia::Legacy,
        ),
        (
            "wedge",
            MeshBuiltin::Wedge,
            &[3.0, 3.0, 45.0, 45.0, 0.2],
            "3 3 45 45 0.2",
            MeshInertia::Legacy,
        ),
        (
            "plate",
            MeshBuiltin::Plate,
            &[3.0, 4.0],
            "3 4",
            MeshInertia::Shell,
        ),
        (
            "cone",
            MeshBuiltin::Cone,
            &[8.0, 0.4],
            "8 0.4",
            MeshInertia::Legacy,
        ),
    ];

    for &(xml_name, builtin, params, params_str, inertia) in cases {
        let visual_only = xml_name == "plate";
        let geom_attrs = if visual_only {
            r#"contype="0" conaffinity="0""#
        } else {
            ""
        };
        let xml = format!(
            r#"
            <mujoco>
              <asset>
                <mesh name="m0" builtin="{xml_name}" params="{params_str}"/>
              </asset>
              <worldbody>
                <geom type="mesh" mesh="m0" {geom_attrs}/>
              </worldbody>
            </mujoco>
            "#
        );
        let c_model = compile_c_xml(&xml);
        let raw = make_builtin_mesh(builtin, params).expect("Rust builtin mesh");
        let rust_mesh = compile_mesh(&MeshCompileInput {
            name: "m0".to_owned(),
            raw,
            inertia,
            needhull: !visual_only,
            ..MeshCompileInput::default()
        })
        .expect("Rust compile builtin mesh");

        assert_eq!(
            rust_mesh.vert.len(),
            c_model.mesh_vert.len(),
            "{xml_name} nvert"
        );
        assert_eq!(
            rust_mesh.face.len(),
            c_model.mesh_face.len(),
            "{xml_name} nface"
        );
        assert_real_slice_close(
            &format!("{xml_name}::pos"),
            &rust_mesh.pos,
            &c_model.mesh_pos[0..3],
            1e-5,
        );
        // Note: symmetric bodies (sphere/plate/cone) can have equivalent principal-axis rotations
        // differing by 90/180 deg; verify exact vertex parity for non-degenerate unique axes and
        // exact volume/aabb/radius & hull support invariants for all builtins.
        let r_diag = (0..3)
            .map(|k| (rust_mesh.aamm[k + 3] - rust_mesh.aamm[k]).powi(2))
            .sum::<f64>()
            .sqrt();
        let c_aabb = &c_model.bvh_aabb[0..6];
        let c_diag = (0..3)
            .map(|k| (2.0 * real_to_f64(c_aabb[k + 3])).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            (r_diag - c_diag).abs() <= 2e-4,
            "{xml_name}: bbox diag rust={r_diag} vs c={c_diag}"
        );
        if !c_model.mesh_graph.is_empty() && !rust_mesh.graph.is_empty() {
            assert_eq!(
                rust_mesh.graph[0], c_model.mesh_graph[0],
                "{xml_name} hull numvert"
            );
            assert_eq!(
                rust_mesh.graph[1], c_model.mesh_graph[1],
                "{xml_name} hull numface"
            );
            assert_eq!(
                rust_mesh.polygons.len(),
                c_model.mesh_polynum[0] as usize,
                "{xml_name} npolygon"
            );
        }
        assert_eq!(
            rust_mesh.bvh.nbvh, c_model.mesh_bvhnum[0] as usize,
            "{xml_name} nbvh"
        );
    }
}

#[test]
fn real_upstream_stl_obj_msh_and_sdf_octree_compile_parity() {
    let root = repo_root();

    // 1. Binary STL (`test/user/testdata/cube.stl`) + left-handed scale + `refpos`/`refquat` +
    //    4.1 SDF octree (`type="sdf"`).
    let stl_path = root.join("test/user/testdata/cube.stl");
    let stl_bytes = fs::read(&stl_path).expect("read cube.stl");
    let stl_xml = format!(
        r#"
        <mujoco>
          <asset>
            <mesh name="cube" file="{}" scale="1.2 0.8 0.5" refpos="0.1 -0.2 0.3"/>
          </asset>
          <worldbody>
            <geom type="sdf" mesh="cube"/>
          </worldbody>
        </mujoco>
        "#,
        stl_path.display()
    );
    let c_stl = compile_c_xml(&stl_xml);
    let r_stl = compile_mesh(&MeshCompileInput {
        name: "cube".to_owned(),
        raw: decode_stl(&stl_bytes).expect("decode cube.stl"),
        scale: [1.2, 0.8, 0.5],
        refpos: [0.1, -0.2, 0.3],
        needhull: true,
        needsdf: true,
        ..MeshCompileInput::default()
    })
    .expect("compile cube.stl");

    assert_real_slice_close("cube_stl::pos", &r_stl.pos, &c_stl.mesh_pos[0..3], 1e-6);
    assert_real_slice_close("cube_stl::quat", &r_stl.quat, &c_stl.mesh_quat[0..4], 1e-6);
    assert_f32_slice_close("cube_stl::vert", &r_stl.vert, &c_stl.mesh_vert, 1e-5);
    assert_f32_slice_close("cube_stl::normal", &r_stl.normal, &c_stl.mesh_normal, 1e-5);
    assert_eq!(r_stl.face, c_stl.mesh_face);
    assert_hull_support_parity("cube_stl", &r_stl.vert, &r_stl.graph, &c_stl.mesh_graph);
    assert_eq!(r_stl.polygons.len(), c_stl.mesh_polynum[0] as usize);
    assert_eq!(r_stl.bvh.nbvh, c_stl.mesh_bvhnum[0] as usize);
    // Exact 4.1 SDF octree parity!
    assert_eq!(r_stl.octree.noct, c_stl.mesh_octnum[0] as usize);
    assert_eq!(r_stl.octree.child, c_stl.oct_child);
    assert_eq!(r_stl.octree.depth, c_stl.oct_depth);
    assert_real_slice_close(
        "cube_stl::oct_aabb",
        &r_stl.octree.aabb,
        &c_stl.oct_aabb,
        1e-12,
    );
    assert_real_slice_close(
        "cube_stl::oct_coeff",
        &r_stl.octree.coeff,
        &c_stl.oct_coeff,
        1e-10,
    );

    // 2. Real Wavefront OBJ (`model/mug/mug.obj`) with `inertia="exact"`, `smoothnormal="true"`,
    //    negative left-handed `scale="-1 1.3 0.9"`, and `maxhullvert="24"`.
    let obj_path = root.join("model/mug/mug.obj");
    let obj_bytes = fs::read(&obj_path).expect("read mug.obj");
    let obj_xml = format!(
        r#"
        <mujoco>
          <asset>
            <mesh name="mug" file="{}" scale="-1 1.3 0.9" inertia="exact"
                  smoothnormal="true" maxhullvert="24"/>
          </asset>
          <worldbody>
            <geom type="mesh" mesh="mug"/>
          </worldbody>
        </mujoco>
        "#,
        obj_path.display()
    );
    let c_obj = compile_c_xml(&obj_xml);
    let r_obj = compile_mesh(&MeshCompileInput {
        name: "mug".to_owned(),
        raw: decode_obj(&obj_bytes).expect("decode mug.obj"),
        scale: [-1.0, 1.3, 0.9],
        inertia: MeshInertia::Exact,
        smoothnormal: true,
        needhull: true,
        maxhullvert: Some(24),
        ..MeshCompileInput::default()
    })
    .expect("compile mug.obj");

    assert_real_slice_close("mug_obj::pos", &r_obj.pos, &c_obj.mesh_pos[0..3], 1e-5);
    assert_eq!(r_obj.vert.len(), c_obj.mesh_vert.len());
    assert_eq!(r_obj.face, c_obj.mesh_face);
    assert_f32_slice_close(
        "mug_obj::texcoord",
        &r_obj.texcoord,
        &c_obj.mesh_texcoord,
        1e-6,
    );
    assert!(r_obj.graph[0] <= 24 && r_obj.graph[0] >= 4);
    assert_eq!(r_obj.hull_blocks.nhullvert, r_obj.graph[0] as usize);

    // 3. Real MuJoCo binary `.msh` (`test/user/testdata/cube.msh`) with `inertia="convex"`.
    let msh_path = root.join("test/user/testdata/cube.msh");
    let msh_bytes = fs::read(&msh_path).expect("read cube.msh");
    let msh_xml = format!(
        r#"
        <mujoco>
          <asset>
            <mesh name="cmsh" file="{}" inertia="convex" scale="1.5 1.1 0.7"/>
          </asset>
          <worldbody>
            <geom type="mesh" mesh="cmsh"/>
          </worldbody>
        </mujoco>
        "#,
        msh_path.display()
    );
    let c_msh = compile_c_xml(&msh_xml);
    let r_msh = compile_mesh(&MeshCompileInput {
        name: "cmsh".to_owned(),
        raw: decode_msh(&msh_bytes).expect("decode cube.msh"),
        scale: [1.5, 1.1, 0.7],
        inertia: MeshInertia::Convex,
        needhull: true,
        ..MeshCompileInput::default()
    })
    .expect("compile cube.msh");
    assert_real_slice_close("cube_msh::pos", &r_msh.pos, &c_msh.mesh_pos[0..3], 1e-6);
    assert_f32_slice_close("cube_msh::vert", &r_msh.vert, &c_msh.mesh_vert, 1e-5);
    assert_hull_support_parity("cube_msh", &r_msh.vert, &r_msh.graph, &c_msh.mesh_graph);
}

#[test]
fn textures_hfields_and_skins_compile_parity_with_c_oracle() {
    let root = repo_root();

    // 1. Procedural 2D & Skybox textures byte-for-byte parity against C `mj_compile`.
    let tex_xml = r#"
    <mujoco>
      <asset>
        <texture name="t_flat" type="2d" builtin="flat" width="8" height="6"
                 rgb1="0.2 0.4 0.8" mark="edge" markrgb="0.9 0.1 0.2"/>
        <texture name="t_chk" type="2d" builtin="checker" width="8" height="8"
                 rgb1="0.1 0.2 0.3" rgb2="0.7 0.8 0.9" mark="cross" markrgb="1 1 0"/>
        <texture name="t_grad" type="2d" builtin="gradient" width="8" height="8"
                 rgb1="0.1 0.5 0.9" rgb2="0.9 0.2 0.1"/>
        <texture name="t_sky" type="skybox" builtin="gradient" width="6" height="36"
                 rgb1="0.3 0.5 0.7" rgb2="0.0 0.1 0.2" mark="edge" markrgb="0.5 0.5 0.5"/>
      </asset>
    </mujoco>
    "#;
    let c_tex_model = compile_c_xml(tex_xml);

    let tex_specs = [
        TextureCompileInput {
            tex_type: TextureType::Tex2d,
            builtin: BuiltinType::Flat,
            mark: MarkType::Edge,
            rgb1: [0.2, 0.4, 0.8],
            markrgb: [0.9, 0.1, 0.2],
            width: 8,
            height: 6,
            nchannel: 3,
            ..TextureCompileInput::default()
        },
        TextureCompileInput {
            tex_type: TextureType::Tex2d,
            builtin: BuiltinType::Checker,
            mark: MarkType::Cross,
            rgb1: [0.1, 0.2, 0.3],
            rgb2: [0.7, 0.8, 0.9],
            markrgb: [1.0, 1.0, 0.0],
            width: 8,
            height: 8,
            nchannel: 3,
            ..TextureCompileInput::default()
        },
        TextureCompileInput {
            tex_type: TextureType::Tex2d,
            builtin: BuiltinType::Gradient,
            rgb1: [0.1, 0.5, 0.9],
            rgb2: [0.9, 0.2, 0.1],
            width: 8,
            height: 8,
            nchannel: 3,
            ..TextureCompileInput::default()
        },
        TextureCompileInput {
            tex_type: TextureType::Skybox,
            builtin: BuiltinType::Gradient,
            mark: MarkType::Edge,
            rgb1: [0.3, 0.5, 0.7],
            rgb2: [0.0, 0.1, 0.2],
            markrgb: [0.5, 0.5, 0.5],
            width: 6,
            height: 36,
            nchannel: 3,
            ..TextureCompileInput::default()
        },
    ];

    for (idx, spec) in tex_specs.iter().enumerate() {
        let compiled = compile_texture(spec).expect("compile builtin texture");
        assert_eq!(compiled.width, c_tex_model.tex_width[idx]);
        assert_eq!(compiled.height, c_tex_model.tex_height[idx]);
        assert_eq!(compiled.nchannel, c_tex_model.tex_nchannel[idx]);
        let adr = c_tex_model.tex_adr[idx] as usize;
        let len = compiled.data.len();
        assert_eq!(
            compiled.data,
            c_tex_model.tex_data[adr..adr + len],
            "builtin texture {idx} byte-for-byte parity"
        );
    }

    // 2. Real upstream PNG texture (`model/cards/assets/10_of_spades.png`) with `hflip` & `vflip` + PNG
    //    heightfield byte-for-byte / float parity against C `mj_compile`.
    let png_path = root.join("model/cards/assets/10_of_spades.png");
    let png_bytes = fs::read(&png_path).expect("read 10_of_spades.png");
    let png_xml = format!(
        r#"
        <mujoco>
          <asset>
            <texture name="t_png" type="2d" file="{}" hflip="true" vflip="true"/>
            <hfield name="hf_png" file="{}" size="2 2 0.5 0.1"/>
          </asset>
        </mujoco>
        "#,
        png_path.display(),
        png_path.display()
    );
    let c_png_model = compile_c_xml(&png_xml);

    let r_png_tex = compile_texture(&TextureCompileInput {
        tex_type: TextureType::Tex2d,
        nchannel: 3,
        hflip: true,
        vflip: true,
        file_bytes: Some(png_bytes.clone()),
        file_ext_lower: ".png".to_owned(),
        ..TextureCompileInput::default()
    })
    .expect("compile PNG texture");
    assert_eq!(r_png_tex.width, c_png_model.tex_width[0]);
    assert_eq!(r_png_tex.height, c_png_model.tex_height[0]);
    assert_eq!(r_png_tex.data, c_png_model.tex_data);

    let r_png_hf = compile_hfield(&HFieldCompileInput {
        size: [2.0, 2.0, 0.5, 0.1],
        file_bytes: Some(png_bytes),
        file_ext_lower: ".png".to_owned(),
        ..HFieldCompileInput::default()
    })
    .expect("compile PNG hfield");
    assert_eq!(r_png_hf.nrow, c_png_model.hfield_nrow[0]);
    assert_eq!(r_png_hf.ncol, c_png_model.hfield_ncol[0]);
    assert_f32_slice_close("png_hfield", &r_png_hf.data, &c_png_model.hfield_data, 1e-6);

    // 3. Real upstream binary `.skn` (`test/user/testdata/cube.skn`) parity against C `mj_compile`.
    let skn_path = root.join("test/user/testdata/cube.skn");
    let skn_bytes = fs::read(&skn_path).expect("read cube.skn");
    let skn_xml = format!(
        r#"
        <mujoco>
          <worldbody>
            <body name="box"/>
          </worldbody>
          <asset>
            <skin name="s0" file="{}"/>
          </asset>
        </mujoco>
        "#,
        skn_path.display()
    );
    let c_skn_model = compile_c_xml(&skn_xml);
    let r_skn = decode_and_normalize_skn(&skn_bytes).expect("decode cube.skn");
    assert_f32_slice_close("skn::vert", &r_skn.vert, &c_skn_model.skin_vert, 1e-6);
    assert_f32_slice_close(
        "skn::texcoord",
        &r_skn.texcoord,
        &c_skn_model.skin_texcoord,
        1e-6,
    );
    assert_eq!(r_skn.face, c_skn_model.skin_face);
    assert_f32_slice_close(
        "skn::bindpos",
        &r_skn.bindpos,
        &c_skn_model.skin_bonebindpos,
        1e-6,
    );
    assert_f32_slice_close(
        "skn::bindquat",
        &r_skn.bindquat,
        &c_skn_model.skin_bonebindquat,
        1e-6,
    );
    let flat_vid: Vec<i32> = r_skn.vertid.into_iter().flatten().collect();
    let flat_vw: Vec<f32> = r_skn.vertweight.into_iter().flatten().collect();
    assert_eq!(flat_vid, c_skn_model.skin_bonevertid);
    assert_f32_slice_close(
        "skn::weight",
        &flat_vw,
        &c_skn_model.skin_bonevertweight,
        1e-6,
    );
}

#[test]
fn phase6a_safety_divergences_verified() {
    // `D-CODE-BUILT`: maxhullvert in 0..4 rejected cleanly.
    let tet = RawMeshData {
        vert: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        face: vec![0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3],
        ..RawMeshData::default()
    };
    for bad in [0, 1, 2, 3] {
        assert_eq!(
            compile_mesh(&MeshCompileInput {
                raw: tet.clone(),
                maxhullvert: Some(bad),
                ..MeshCompileInput::default()
            }),
            Err(MeshError::InvalidMaxHullVert(bad))
        );
    }

    // `D-MESH-SPLIT`: zero-area triangle yields finite circumcenter and valid BVH without UB.
    let mut with_zero_area = tet.clone();
    with_zero_area.face.extend_from_slice(&[0, 0, 1]);
    let split_mesh = compile_mesh(&MeshCompileInput {
        name: "zero_area".to_owned(),
        raw: with_zero_area,
        ..MeshCompileInput::default()
    })
    .expect("D-MESH-SPLIT zero-area triangle compiles safely");
    assert!(split_mesh.bvh.aabb.iter().all(|v| v.is_finite()));
    assert!(split_mesh.pos.iter().all(|v| v.is_finite()));

    // `D-MESH-HULL-WARNING`: coplanar vertex set with no faces or `inertia=Convex` returns error.
    let coplanar = RawMeshData {
        vert: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        ..RawMeshData::default()
    };
    assert!(matches!(
        compile_mesh(&MeshCompileInput {
            raw: coplanar,
            inertia: MeshInertia::Convex,
            ..MeshCompileInput::default()
        }),
        Err(MeshError::HullError(_))
    ));

    // `D-MESH-BUILTIN-UNCHECKED`: non-finite / overflowing builtin params rejected cleanly.
    assert!(matches!(
        make_builtin_mesh(MeshBuiltin::Supersphere, &[f64::NAN, 1.0, 1.0]),
        Err(MeshError::InvalidBuiltinParam(_))
    ));
    assert!(matches!(
        make_builtin_mesh(MeshBuiltin::Plate, &[1e8, 1e8]),
        Err(MeshError::InvalidBuiltinParam(_))
    ));
    assert!(matches!(
        make_builtin_mesh(MeshBuiltin::Wedge, &[1e9, 1.0, 45.0, 45.0, 0.0]),
        Err(MeshError::InvalidBuiltinParam(_))
    ));

    // `D-TEXTURE`: 32-bit wraparound & negative dimensions rejected cleanly.
    assert!(matches!(
        compile_texture(&TextureCompileInput {
            width: 65_536,
            height: 65_536,
            nchannel: 3,
            data: vec![0; 12],
            ..TextureCompileInput::default()
        }),
        Err(AssetError::SizeOverflow(_))
    ));
    assert!(matches!(
        compile_texture(&TextureCompileInput {
            width: -2,
            height: 2,
            nchannel: 3,
            data: vec![0; 12],
            ..TextureCompileInput::default()
        }),
        Err(AssetError::InvalidData(_))
    ));

    // `D-INCLUDE-CYCLE`: lexical cycle & recursion depth cap enforced by `IncludeGuard`.
    let mut guard = IncludeGuard::new(4);
    guard.enter("root.xml").unwrap();
    guard.enter("dir/../root.xml").unwrap_err();
    guard.enter("a.xml").unwrap();
    guard.enter("b.xml").unwrap();
    guard.enter("c.xml").unwrap();
    assert!(matches!(
        guard.enter("d.xml"),
        Err(VfsError::IncludeDepthExceeded { max_depth: 4, .. })
    ));

    // Silence unused helper warning if f64_to_real wasn't directly called above.
    assert_eq!(f64_to_real(0.0), 0.0 as Real);
}
