//! The driving scene: the assembled car on the streamed world, the toy sim driving it.

use std::collections::HashMap;

use blackbox_gfx::{BlendMode, Instance, InstanceKey, RenderBackend, Shading, TextureHandle};
use game_install::GameDir;
use glam::{Mat4, Quat, Vec3};
use nfsmw_data::world::{SectionData, WorldIndex, load_section};
use nfsmw_sim::toy::{Car, Controls};
use nfsmw_sim::InputState;

use crate::loader::LoadedModel;

/// Everything drawn for the world around the player.
pub struct WorldResources {
    meshes: Vec<Instance>,
    /// Textures the shared and tile sections uploaded, by name hash.
    materials: HashMap<u32, (TextureHandle, BlendMode)>,
}

/// Load the streamed track's sections around the spawn point, onto the GPU.
pub fn load_track(
    backend: &mut dyn RenderBackend,
    dir: &GameDir,
    index: &WorldIndex,
    tiles: &[usize],
    materials: &mut HashMap<u32, (TextureHandle, BlendMode)>,
) -> Vec<Instance> {
    let mut file = match std::fs::File::open(dir.root().join(&index.stream_file)) {
        Ok(f) => f,
        Err(e) => {
            println!("[NFSMW-VITA] cannot open {}: {e}", index.stream_file);
            return Vec::new();
        }
    };
    let mut instances = Vec::new();
    for &t in tiles {
        let section = &index.sections[t];
        let data = match load_section(&mut file, t, section) {
            Ok(d) => d,
            Err(e) => {
                println!("[NFSMW-VITA] section {t} failed: {e:#}");
                continue;
            }
        };
        upload_section(backend, &data, materials, &mut instances, section.center);
    }
    instances
}

/// Upload one section's textures and solids as static instances at the section's centre.
fn upload_section(
    backend: &mut dyn RenderBackend,
    data: &SectionData,
    materials: &mut HashMap<u32, (TextureHandle, BlendMode)>,
    instances: &mut Vec<Instance>,
    center: [f32; 2],
) {
    for (i, tex) in data.textures.iter().enumerate() {
        if materials.contains_key(&tex.name_hash) {
            continue;
        }
        let pixels = data.decoded.get(i).and_then(Option::as_deref);
        if let Some(handle) = blackbox_scene::upload_texture_predecoded(backend, tex, pixels) {
            materials.insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(tex))));
        }
    }
    let lookup = |hash: u32| materials.get(&hash).copied();
    let place = Mat4::from_translation(Vec3::new(center[0], 0.0, center[1]));
    for solid in &data.solids {
        let Some(mesh) = blackbox_scene::upload_solid(backend, solid, &lookup, Shading::Lit) else {
            continue;
        };
        instances.push(Instance {
            mesh,
            transform: place,
            key: InstanceKey::TRANSIENT,
            shadow: Default::default(),
            emission: 0.0,
            environment_occlusion: 0.0,
            forward_speed: 0.0,
            owner_key: InstanceKey::TRANSIENT,
            flip_winding: false,
        });
    }
}

impl WorldResources {
    pub fn meshes(&self) -> &[Instance] {
        &self.meshes
    }
}

pub fn new_world(meshes: Vec<Instance>) -> WorldResources {
    WorldResources { meshes, materials: HashMap::new() }
}

/// The player's car driving on the ground plane.
pub struct DriveState {
    pub car: Car,
    /// The assembled car model's instances, re-based onto the sim's car.
    pub body: Vec<Instance>,
    /// Wheel placements from the car assembly, in car space (corners only).
    pub wheels: Vec<Mat4>,
}

impl DriveState {
    pub fn new(model: &LoadedModel, spawn: [f32; 2], heading: [f32; 2]) -> Self {
        Self {
            car: Car::new(spawn, heading, 1.0, 75.0),
            body: model.instances.clone(),
            wheels: Vec::new(),
        }
    }

    /// One 60 Hz sim step from the pad.
    pub fn step(&mut self, input: &InputState) {
        let c = Controls::from_input(input);
        self.car.step(c, 1.0e6);
    }

    /// The car's transform: sim plane (x, z) to the render space, heading about +y.
    pub fn transform(&self) -> Mat4 {
        let [x, z] = self.car.pos;
        let [dx, dz] = self.car.dir;
        // The sim's heading is on the xz plane; face along it.
        let yaw = dz.atan2(dx);
        Mat4::from_rotation_y(-yaw) * Mat4::from_translation(Vec3::new(x, 0.0, z))
    }
}

/// Chase camera: behind the car, looking at it.
pub fn chase_view(car: &Car, distance: f32, height: f32) -> (Vec3, Vec3) {
    let [x, z] = car.pos;
    let [dx, dz] = car.dir;
    let eye = Vec3::new(x - dx * distance, height, z - dz * distance);
    let at = Vec3::new(x, 1.0, z);
    (eye, at)
}
