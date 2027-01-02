//! The driving scene: the assembled car on the streamed world, the toy sim driving it.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek};

use blackbox_gfx::{BlendMode, Instance, InstanceKey, MeshHandle, RenderBackend, Shading, TextureHandle};
use blackbox_vehicle::{GroundHit, SurfaceGrip, Vehicle};
use game_install::GameDir;
use glam::{Mat3, Mat4, Quat, Vec3};
use nfsmw_data::world::{SectionData, WorldIndex, load_section};
use nfsmw_sim::InputState;

use crate::loader::LoadedModel;

/// The scene keeps the world instances grouped by tile: the stream reports each tile's
/// block, so unloading is a `drain` of the block and a shift of the later bases.
///
/// A solid far larger than anything a road scene owns is a stripped-down impostor or a
/// mis-sized card (the leaf wall): logged, so the offender can be named and skipped.
pub fn log_giant_solid(solid: &blackbox_solid::Solid) {
    let size = [
        solid.bounds_max[0] - solid.bounds_min[0],
        solid.bounds_max[1] - solid.bounds_min[1],
        solid.bounds_max[2] - solid.bounds_min[2],
    ];
    let biggest = size.iter().cloned().fold(0.0f32, f32::max);
    if biggest > 25.0 {
        crate::log!("[NFSMW-VITA] giant solid {}: {:.1} x {:.1} x {:.1}", solid.name, size[0], size[1], size[2]);
    }
}

/// `SHADOW_*` are flat decal geometry the original blends over the road; drawn opaque
/// they are dark slabs covering it. `PAN_*` panoramas draw too — they carry the ocean
/// plane and the distant city (the see-through-world void without them) — and need the
/// render's distance fog, which the backend now provides.
pub fn drawn(solid: &blackbox_solid::Solid) -> bool {
    // SKY_SPECULAR textures `SKY_REFSKYSPECULARB`, dark grey and opaque: drawn in the
    // player view it darkens the whole dome (the bevy renderer skips it too).
    if solid.name == "SKY_SPECULAR" {
        return false;
    }
    // `SHD_*` are the original's shadow-decal overlays: thin UV bands of a shadow
    // texture over big geometry. Drawn opaque they smear the band across the whole
    // wall (the stretched road); the shadow blend is not decoded yet.
    if solid.name.starts_with("SHD_") {
        return false;
    }
    !solid.name.starts_with("SHADOW_")
}

/// A scenery instance waiting for its library mesh: the tile loaded before the X0
/// library finished (it streams in over frames now), so the placement is stored and
/// inserted into the tile's block once [`poll_shared`](crate::stream::TileStream::poll_shared)
/// uploads the mesh.
pub struct PendingScenery {
    /// The library solid's name hash.
    pub key: u32,
    /// The instance's placement; the resolver drops sibling pendings of the same
    /// instance (it waits on every LOD key, and whichever lands first places it).
    pub transform: Mat4,
}

impl PendingScenery {
    /// The instance to splice into the scene's world list once `mesh` uploaded.
    pub fn to_instance(&self, mesh: MeshHandle) -> Instance {
        Instance {
            mesh,
            transform: self.transform,
            key: InstanceKey::TRANSIENT,
            shadow: Default::default(),
            emission: 1.0,
            environment_occlusion: 0.0,
            forward_speed: 0.0,
            owner_key: InstanceKey::TRANSIENT,
            flip_winding: false,
        }
    }
}

/// Places a section's scenery instances on the library (and the section's own) meshes:
/// the player-view instances only, each with its authored matrix. The exclude bits hide
/// the variant copies stacked on one spot (three minivans share a position; the bits
/// pick the one this view shows). An instance whose mesh is neither the section's own
/// nor an uploaded library mesh goes into `pendings` instead of being dropped — the
/// library streams in over frames, and [`PendingScenery`] places it later.
pub fn place_scenery(
    data: &SectionData,
    own: &HashMap<u32, MeshHandle>,
    library: &HashMap<u32, MeshHandle>,
    instances: &mut Vec<Instance>,
    pendings: &mut Vec<PendingScenery>,
    placed_keys: &mut HashSet<u32>,
) -> (usize, usize) {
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
            // The PC tries every solid key (its LODs, highest detail first) and places
            // the first that resolves; a mesh missing from one shared set lives in
            // another (or in a later LOD). Nothing resolves now: the instance waits on
            // every key — whichever shared set uploads first places it.
            let mut mesh = None;
            for &key in &info.solid_keys {
                if key == 0 {
                    continue;
                }
                if let Some(found) = own.get(&key).or_else(|| library.get(&key)) {
                    mesh = Some((key, *found));
                    break;
                }
            }
            let transform = Mat4::from_cols_array_2d(&inst.matrix_columns());
            if let Some((key, mesh)) = mesh {
                placed_keys.insert(key);
                instances.push(Instance {
                    mesh,
                    transform,
                    key: InstanceKey::TRANSIENT,
                    shadow: Default::default(),
                    emission: 1.0,
                    environment_occlusion: 0.0,
                    forward_speed: 0.0,
                    owner_key: InstanceKey::TRANSIENT,
                    flip_winding: false,
                });
                placed += 1;
                continue;
            }
            for &key in &info.solid_keys {
                if key == 0 {
                    continue;
                }
                pendings.push(PendingScenery { key, transform });
            }
        }
    }
    (placed, hidden)
}

/// Uploads one tile's textures and solids, then places its scenery instances. The tile's
/// own solid meshes go into `meshes` (their handles, for the stream's unload).
fn upload_section(
    backend: &mut dyn RenderBackend,
    data: &SectionData,
    materials: &HashMap<u32, (TextureHandle, BlendMode)>,
    library: &HashMap<u32, MeshHandle>,
    instances: &mut Vec<Instance>,
    meshes: &mut Vec<MeshHandle>,
    pendings: &mut Vec<PendingScenery>,
) {
    let lookup = |hash: u32| materials.get(&hash).copied();
    // The scenery-managed templates: solids that any info with an instance places. The
    // instances draw them at their authored matrices; a direct identity copy would sit
    // at the template's local coordinates instead — the pile of folded geometry at the
    // map origin (whole towers drawn around (0, 0), folded roads over the live ones).
    let mut managed: HashSet<u32> = HashSet::new();
    for scenery in &data.scenery {
        if scenery.instances.is_empty() {
            continue;
        }
        for info in &scenery.infos {
            managed.extend(info.solid_keys.iter().copied());
        }
    }
    // Road and terrain pieces are authored in world space (their vertices already carry the
    // global coordinates, transform identity); scenery instances bring their own matrices.
    // Upload each solid once: it may serve both as a placed piece and as a scenery mesh.
    let mut own: HashMap<u32, MeshHandle> = HashMap::new();
    for solid in &data.solids {
        if !drawn(solid) {
            continue;
        }
        let placed_by_scenery = managed.contains(&solid.name_hash);
        if !placed_by_scenery {
            // Reflection probe volumes are capture-only geometry in the original; the
            // drive view never draws them.
            if solid.name.starts_with("RFL_") {
                continue;
            }
            log_giant_solid(solid);
        }
        // A template keeps its local vertices (the instance matrix completes the
        // placement); a directly drawn solid bakes its pivot, so the mesh — and with it
        // the culling bounds — lands where the authors put it. Sky solids draw pre-lit:
        // the dome is 19 km across, the distance fog would paint it the clear colour.
        let sky = solid.name.starts_with("SKY");
        let shading = if sky { Shading::Sky } else { Shading::Lit };
        let backdrop = solid.name.starts_with("PAN_")
            || solid.name.starts_with("PANORAMA")
            || solid.name.starts_with("SKY")
            // The ocean plane is backdrop: drawn in the panorama pass so it depth-tests
            // against the city panoramas. In the world pass the depth clear put it in
            // front of them, and its fogged far half painted a flat blue band over the
            // harbor skyline (cranes read as standing in water).
            || solid.name.starts_with("TRN_OCEAN_");
        let upload = if placed_by_scenery {
            blackbox_scene::upload_solid(backend, solid, &lookup, shading)
        } else {
            blackbox_scene::upload_solid_placed(backend, solid, &lookup, shading)
        };
        if let Some(mesh) = upload.as_ref() {
            backend.set_backdrop(*mesh, backdrop);
        }
        if let Some(mesh) = upload {
            if !placed_by_scenery {
                instances.push(Instance {
                    mesh,
                    transform: Mat4::IDENTITY,
                    key: InstanceKey::TRANSIENT,
                    shadow: Default::default(),
                    emission: 1.0,
                    environment_occlusion: 0.0,
                    forward_speed: 0.0,
                    owner_key: InstanceKey::TRANSIENT,
                    flip_winding: false,
                });
            }
            own.insert(solid.name_hash, mesh);
            meshes.push(mesh);
        }
    }
    // Every scenery instance the player view draws: its highest-detail solid with its
    // authored matrix, on the section's own meshes or the shared library.
    let mut placed_keys = HashSet::new();
    let _ = place_scenery(data, &own, library, instances, pendings, &mut placed_keys);
}

/// The scene-side alias the tile stream calls: one tile's upload (textures it owns,
/// solids, scenery through the shared library, its prop boxes).
pub fn upload_tile(
    backend: &mut dyn RenderBackend,
    data: &SectionData,
    materials: &HashMap<u32, (TextureHandle, BlendMode)>,
    library: &HashMap<u32, MeshHandle>,
    instances: &mut Vec<Instance>,
    meshes: &mut Vec<MeshHandle>,
    pendings: &mut Vec<PendingScenery>,
) {
    upload_section(backend, data, materials, library, instances, meshes, pendings)
}

impl LoadedModel {
    /// A copy of the car's instances (the drive scene re-transforms them each frame).
    pub fn clone_instances(&self) -> Vec<Instance> {
        self.instances.clone()
    }
}
