//! The driving scene: the assembled car on the streamed world, the toy sim driving it.

use std::collections::HashMap;
use std::io::{Read, Seek};

use blackbox_gfx::{BlendMode, Instance, InstanceKey, MeshHandle, RenderBackend, Shading, TextureHandle};
use blackbox_vehicle::{GroundHit, SurfaceGrip, Vehicle};
use glam::{Mat3, Mat4, Quat, Vec3};
use game_install::GameDir;
use nfsmw_data::world::{SectionData, WorldIndex, load_section};
use nfsmw_sim::InputState;

use crate::loader::LoadedModel;


/// The scene keeps the world instances grouped by tile: the stream reports each tile's
/// block, so unloading is a `drain` of the block and a shift of the later bases.

/// Uploads one tile's textures and solids, then places its scenery instances. The tile's
/// own solid meshes go into `meshes` (their handles, for the stream's unload).
fn upload_section(
    backend: &mut dyn RenderBackend,
    data: &SectionData,
    materials: &HashMap<u32, (TextureHandle, BlendMode)>,
    library: &HashMap<u32, MeshHandle>,
    instances: &mut Vec<Instance>,
    meshes: &mut Vec<MeshHandle>,
) {
    let lookup = |hash: u32| materials.get(&hash).copied();
    // Road and terrain pieces are authored in world space (their vertices already carry the
    // global coordinates, transform identity); scenery instances bring their own matrices.
    // Upload each solid once: it may serve both as a placed piece and as a scenery mesh.
    let mut own: HashMap<u32, MeshHandle> = HashMap::new();
    for solid in &data.solids {
        if let Some(mesh) = blackbox_scene::upload_solid(backend, solid, &lookup, Shading::Lit) {
            instances.push(Instance {
                mesh,
                transform: Mat4::IDENTITY,
                key: InstanceKey::TRANSIENT,
                shadow: Default::default(),
                emission: 0.0,
                environment_occlusion: 0.0,
                forward_speed: 0.0,
                owner_key: InstanceKey::TRANSIENT,
                flip_winding: false,
            });
            own.insert(solid.name_hash, mesh);
            meshes.push(mesh);
        }
    }
    // Every scenery instance the player view draws: its highest-detail solid with its
    // authored matrix. The exclude bits hide the variant copies stacked on one spot
    // (three minivans share a position; the bits pick the one this view shows).
    let rules = &blackbox_scenery::layout::MOST_WANTED.visibility;
    let mut placed = 0usize;
    let mut hidden = 0usize;
    for scenery in &data.scenery {
        for inst in &scenery.instances {
            if !inst.visible_in(rules.player_view, rules) {
                hidden += 1;
                continue;
            }
            let Some(info) = scenery.info_of(inst) else { continue };
            let Some(&key) = info.solid_keys.first() else { continue };
            let Some(&mesh) = own.get(&key).or_else(|| library.get(&key)) else { continue };
            instances.push(Instance {
                mesh,
                transform: Mat4::from_cols_array_2d(&inst.matrix_columns()),
                key: InstanceKey::TRANSIENT,
                shadow: Default::default(),
                emission: 0.0,
                environment_occlusion: 0.0,
                forward_speed: 0.0,
                owner_key: InstanceKey::TRANSIENT,
                flip_winding: false,
            });
            placed += 1;
        }
    }
    let total = data.scenery.iter().map(|s| s.instances.len()).sum::<usize>();
    println!("[NFSMW-VITA] section: {} solids, {placed}/{total} placed, {hidden} view-hidden", data.solids.len());
}

/// The scene-side alias the tile stream calls: one tile's upload (textures it owns,
/// solids, scenery through the shared library).
pub fn upload_tile(
    backend: &mut dyn RenderBackend,
    data: &SectionData,
    materials: &HashMap<u32, (TextureHandle, BlendMode)>,
    library: &HashMap<u32, MeshHandle>,
    instances: &mut Vec<Instance>,
    meshes: &mut Vec<MeshHandle>,
) {
    upload_section(backend, data, materials, library, instances, meshes)
}

impl LoadedModel {
    /// A copy of the car's instances (the drive scene re-transforms them each frame).
    pub fn clone_instances(&self) -> Vec<Instance> {
        self.instances.clone()
    }
}

