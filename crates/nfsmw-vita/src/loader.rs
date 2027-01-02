//! Asset loading for NFS: Most Wanted on PS Vita.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use blackbox_gfx::{BlendMode, Instance, InstanceKey, RenderBackend, Shading, TextureHandle};
use game_install::GameDir;
use glam::{Mat4, Vec3};
use nfsmw_data::car::{self, CarModel, LightMaterial, LoadOptions, Placement};

/// LOD A, the career-start hero M3 GTR preset (silver body, dark-blue stripes).
/// The preset's parts live in the E46 file, so loads must name `BMWM3GTRE46`.
const HERO_PRESET: &str = "M3GTRCAREERSTART";

fn hero_load_options() -> LoadOptions {
    LoadOptions { lod: 'A', all_parts: false, preset: Some(HERO_PRESET.to_string()) }
}

pub struct LoadedModel {
    pub name: String,
    pub instances: Vec<Instance>,
    /// The wheel corner each instance belongs to (0 front left .. 3 rear left), `None` for the body.
    pub corners: Vec<Option<usize>>,
    /// Whether each instance is its corner's brake (rather than its wheel).
    pub brakes: Vec<bool>,
    /// The wheel and brake mounts, to pose steering and roll while driving.
    pub corner_rigs: Option<[car::Corner; 4]>,
    /// The assembled car's lift onto the floor (`floor_height`), applied before the car transform.
    pub lift: Mat4,
}

/// The install's root as a `GameDir` (case-insensitive VFS over `ux0:data/nfsmw`).
pub fn find_game_data() -> Option<GameDir> {
    let p = Path::new("ux0:data/nfsmw");
    if !p.exists() {
        return None;
    }
    GameDir::open(p).ok()
}

pub fn create_test_cube(backend: &mut dyn RenderBackend) -> (blackbox_gfx::MeshHandle, Instance) {
    use blackbox_gfx::{DrawRange, MeshDesc, MeshHandle, Vertex};
    #[rustfmt::skip]
    let vertices = [
        // Front
        Vertex { position: [-1.0, -1.0,  1.0], normal: [0.0, 0.0, 1.0], color_bgra: [0, 0, 255, 255], uv: [0.0, 0.0] },
        Vertex { position: [ 1.0, -1.0,  1.0], normal: [0.0, 0.0, 1.0], color_bgra: [0, 255, 0, 255], uv: [1.0, 0.0] },
        Vertex { position: [ 1.0,  1.0,  1.0], normal: [0.0, 0.0, 1.0], color_bgra: [255, 0, 0, 255], uv: [1.0, 1.0] },
        Vertex { position: [-1.0,  1.0,  1.0], normal: [0.0, 0.0, 1.0], color_bgra: [255, 255, 0, 255], uv: [0.0, 1.0] },
        // Back
        Vertex { position: [-1.0, -1.0, -1.0], normal: [0.0, 0.0, -1.0], color_bgra: [255, 0, 255, 255], uv: [1.0, 0.0] },
        Vertex { position: [-1.0,  1.0, -1.0], normal: [0.0, 0.0, -1.0], color_bgra: [0, 255, 255, 255], uv: [1.0, 1.0] },
        Vertex { position: [ 1.0,  1.0, -1.0], normal: [0.0, 0.0, -1.0], color_bgra: [255, 255, 255, 255], uv: [0.0, 1.0] },
        Vertex { position: [ 1.0, -1.0, -1.0], normal: [0.0, 0.0, -1.0], color_bgra: [128, 128, 128, 255], uv: [0.0, 0.0] },
        // Top
        Vertex { position: [-1.0,  1.0, -1.0], normal: [0.0, 1.0, 0.0], color_bgra: [255, 200, 50, 255], uv: [0.0, 1.0] },
        Vertex { position: [-1.0,  1.0,  1.0], normal: [0.0, 1.0, 0.0], color_bgra: [255, 200, 50, 255], uv: [0.0, 0.0] },
        Vertex { position: [ 1.0,  1.0,  1.0], normal: [0.0, 1.0, 0.0], color_bgra: [255, 200, 50, 255], uv: [1.0, 0.0] },
        Vertex { position: [ 1.0,  1.0, -1.0], normal: [0.0, 1.0, 0.0], color_bgra: [255, 200, 50, 255], uv: [1.0, 1.0] },
        // Bottom
        Vertex { position: [-1.0, -1.0, -1.0], normal: [0.0, -1.0, 0.0], color_bgra: [50, 50, 50, 255], uv: [1.0, 1.0] },
        Vertex { position: [ 1.0, -1.0, -1.0], normal: [0.0, -1.0, 0.0], color_bgra: [50, 50, 50, 255], uv: [0.0, 1.0] },
        Vertex { position: [ 1.0, -1.0,  1.0], normal: [0.0, -1.0, 0.0], color_bgra: [50, 50, 50, 255], uv: [0.0, 0.0] },
        Vertex { position: [-1.0, -1.0,  1.0], normal: [0.0, -1.0, 0.0], color_bgra: [50, 50, 50, 255], uv: [1.0, 0.0] },
        // Right
        Vertex { position: [ 1.0, -1.0, -1.0], normal: [1.0, 0.0, 0.0], color_bgra: [200, 100, 100, 255], uv: [1.0, 0.0] },
        Vertex { position: [ 1.0,  1.0, -1.0], normal: [1.0, 0.0, 0.0], color_bgra: [200, 100, 100, 255], uv: [1.0, 1.0] },
        Vertex { position: [ 1.0,  1.0,  1.0], normal: [1.0, 0.0, 0.0], color_bgra: [200, 100, 100, 255], uv: [0.0, 1.0] },
        Vertex { position: [ 1.0, -1.0,  1.0], normal: [1.0, 0.0, 0.0], color_bgra: [200, 100, 100, 255], uv: [0.0, 0.0] },
        // Left
        Vertex { position: [-1.0, -1.0, -1.0], normal: [-1.0, 0.0, 0.0], color_bgra: [100, 100, 200, 255], uv: [0.0, 0.0] },
        Vertex { position: [-1.0, -1.0,  1.0], normal: [-1.0, 0.0, 0.0], color_bgra: [100, 100, 200, 255], uv: [1.0, 0.0] },
        Vertex { position: [-1.0,  1.0,  1.0], normal: [-1.0, 0.0, 0.0], color_bgra: [100, 100, 200, 255], uv: [1.0, 1.0] },
        Vertex { position: [-1.0,  1.0, -1.0], normal: [-1.0, 0.0, 0.0], color_bgra: [100, 100, 200, 255], uv: [0.0, 1.0] },
    ];

    #[rustfmt::skip]
    let indices: [u16; 36] = [
        0, 1, 2,  2, 3, 0,
        4, 5, 6,  6, 7, 4,
        8, 9, 10, 10, 11, 8,
        12, 13, 14, 14, 15, 12,
        16, 17, 18, 18, 19, 16,
        20, 21, 22, 22, 23, 20,
    ];

    let draws = vec![DrawRange {
        first_index: 0,
        index_count: 36,
        base_vertex: 0,
        texture: None,
        blend: BlendMode::Opaque,
        shading: Shading::Lit,
        two_sided: true,
    }];

    let mesh = backend.create_mesh(&MeshDesc {
        label: "test_cube",
        vertices: &vertices,
        tangents: None,
        secondary_uvs: None,
        indices: &indices,
        draws,
    });

    let instance = Instance {
        mesh,
        transform: Mat4::IDENTITY,
        key: InstanceKey::TRANSIENT,
        shadow: Default::default(),
        emission: 0.0,
        environment_occlusion: 0.0,
        forward_speed: 0.0,
        owner_key: InstanceKey::TRANSIENT,
        flip_winding: false,
    };

    (mesh, instance)
}

pub fn load_car(backend: &mut dyn RenderBackend, dir: &GameDir, car_name: &str) -> anyhow::Result<LoadedModel> {
    // Full assembly pipeline: stock slots, wheels from the ecar record, brakes at their markers,
    // paint and the career-start hero livery (silver body, dark-blue stripes).
    let mut model = car::load(dir, car_name, &hero_load_options())?;
    // Headlights on (the front-end garage look): pick the lit-lamp variants out of the loaded
    // textures and mark them, so the lookup can draw their housings full-bright.
    let textures = std::mem::take(&mut model.textures);
    model.swaps = std::mem::take(&mut model.swaps).with_lamp_state(true, false, &textures);
    model.textures = textures;
    crate::log!(
        "[NFSMW-VITA] Assembled {}: {} placements, {} textures, paint {}, floor {}",
        model.name,
        model.placements.len(),
        model.textures.len(),
        model.paint.as_ref().map_or("none".into(), |p| format!("{} {:?}", p.name, p.rgb)),
        model.floor_height,
    );

    let textures = upload_textures(backend, &model);
    let mut instances = Vec::new();
    let mut corners = Vec::new();
    let mut brakes = Vec::new();
    // Car space puts the wheels' contact patch below the origin: lift it so the tyres rest on z = 0.
    let lift = Mat4::from_translation(Vec3::Z * model.floor_height);
    for placement in &model.placements {
        // Corner damage overlays stay hidden until the zone is damaged (docs/specs/car-assembly.md §5).
        if car::damage::is_corner_overlay(placement.slot) {
            continue;
        }
        let Some(solid) = model.solids.get_mut(&placement.solid) else { continue };
        // The game's light materials carry each group's real diffuse opacity (the
        // WINDSHIELD glass: 0.40). The FFP path has no glossy pass, so the alpha is
        // baked into the vertex colours before upload: GL_SRC_ALPHA then blends the
        // glass at its true opacity instead of the texture's near-opaque 253.
        bake_light_material_alpha(solid, &model.light_materials);
        // Texture lookup through the car's swap table (placeholders -> replacements, mirrored
        // caliper on left brakes), like scenes/car's `Lookup`. A lit lamp's housing draws
        // full-bright (the game's Emissive glossy) via the Prelit shading.
        let swaps = &model.swaps;
        let left_brake = placement.left_brake;
        let lookup = CarLookup { swaps, textures: &textures, left_brake };
        let Some(mesh) = blackbox_scene::upload_solid(backend, solid, &lookup, Shading::Lit) else {
            continue;
        };
        // Left wheels spin round rather than mirrored: swap the cull winding.
        let flip_winding = placement.corner.is_some_and(|c| c == 0 || c == 3);
        instances.push(Instance {
            mesh,
            transform: lift * placement.transform,
            key: InstanceKey::TRANSIENT,
            shadow: Default::default(),
            emission: 0.0,
            environment_occlusion: 0.0,
            forward_speed: 0.0,
            owner_key: InstanceKey::TRANSIENT,
            flip_winding,
        });
        corners.push(placement.corner);
        brakes.push(placement.is_brake());
    }
    crate::log!("[NFSMW-VITA] Uploaded {} placements as meshes", instances.len());

    Ok(LoadedModel { name: model.name, instances, corners, brakes, corner_rigs: model.corners, lift })
}

/// Upload every texture the assembled model uses, by name hash.
fn upload_textures(backend: &mut dyn RenderBackend, model: &CarModel) -> HashMap<u32, (TextureHandle, BlendMode)> {
    let mut out = HashMap::new();
    for tex in model.textures.values() {
        if let Some(handle) = crate::texfix::upload(backend, tex) {
            out.insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(tex))));
        } else {
            crate::log!("[NFSMW-VITA] car texture {} {:08X} upload FAILED", tex.name, tex.name_hash);
        }
    }
    out
}

/// Bakes each group's light-material diffuse alpha into the solid's vertex colours (the
/// game's glossy materials multiply the texture with it; FFP has no glossy pass). Groups
/// whose light material is fully opaque or unknown keep their colours untouched. A vertex
/// shared by several groups is scaled once: the first group's alpha wins. Glass groups
/// also get their RGB halved: at the game's 0.40 opacity the dark glass reads clearly
/// against a bright sky, where texture alpha alone washes the window out.
fn bake_light_material_alpha(solid: &mut blackbox_solid::Solid, light_materials: &HashMap<u32, LightMaterial>) {
    const GLASS_TINT: f32 = 0.55;
    let mut baked = vec![false; solid.vertices.len()];
    for g in &solid.groups {
        let alpha = match solid
            .light_material_hashes
            .get(usize::from(g.light_material))
            .and_then(|h| light_materials.get(h))
            .map(|m| m.diffuse_max_alpha)
        {
            Some(a) if a > 0.0 && a < 0.999 => a,
            _ => continue,
        };
        let base = g.base_vertex as usize;
        let first = g.first_index as usize;
        let count = g.num_indices as usize;
        if first + count > solid.indices.len() {
            continue;
        }
        for &idx in &solid.indices[first..first + count] {
            let vi = base + idx as usize;
            if vi >= solid.vertices.len() || baked[vi] {
                continue;
            }
            baked[vi] = true;
            let v = &mut solid.vertices[vi];
            let a = v.color_bgra[3] as f32 / 255.0 * alpha * 255.0;
            v.color_bgra[3] = a.round() as u8;
            for c in &mut v.color_bgra[..3] {
                *c = (*c as f32 * GLASS_TINT).round() as u8;
            }
        }
    }
}

/// The car's materials: textures through the swap table, lit lamps drawn full-bright.
struct CarLookup<'a> {
    swaps: &'a nfsmw_data::car::TextureSwaps,
    textures: &'a HashMap<u32, (TextureHandle, BlendMode)>,
    left_brake: bool,
}

impl blackbox_scene::MaterialLookup for CarLookup<'_> {
    fn material(&self, texture_hash: u32) -> Option<(TextureHandle, BlendMode)> {
        if self.swaps.hidden.contains(&texture_hash) {
            return None;
        }
        let swapped = self.swaps.resolve_for(texture_hash, self.left_brake);
        self.textures.get(&swapped).or_else(|| self.textures.get(&texture_hash)).copied()
    }

    fn texture_shading(&self, texture_hash: u32, _light_material: Option<u32>) -> Option<Shading> {
        // A lit lamp's housing draws unlit (the game's Emissive glossy material).
        self.swaps.lamp_is_on(texture_hash).then_some(Shading::Prelit)
    }
}
