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

/// Load the streamed track's sections around the spawn point, onto the GPU. Each scenery
/// instance draws its highest-detail solid with its authored world matrix. A section with
/// `textures_only` contributes textures but draws none of its (empty) scenery.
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
    // Which texture hashes the scenery of the spatial tiles names, so a huge shared
    // texture pool can be filtered down to what is referenced.
    let mut wanted_textures: HashMap<u32, ()> = HashMap::new();
    for &t in tiles {
        if !index.sections[t].is_spatial() {
            continue;
        }
        let data = match load_section(&mut file, t, &index.sections[t]) {
            Ok(d) => d,
            Err(_) => continue,
        };
        for solid in &data.solids {
            for group in &solid.groups {
                if let Some(hash) = group.diffuse_texture(solid) {
                    wanted_textures.insert(hash, ());
                }
            }
        }
    }
    println!("[NFSMW-VITA] {} textures referenced by the tiles", wanted_textures.len());

    // A shared texture pool can hold a hundred megabytes: read it straight from the stream
    // with a keep-filter instead of parsing and discarding the whole section.
    if !wanted_textures.is_empty() {
        for &t in tiles {
            let section = &index.sections[t];
            if section.is_spatial() || section.size == 0 {
                continue;
            }
            if !section.name.eq_ignore_ascii_case("Y0") {
                continue;
            }
            if file
                .seek(std::io::SeekFrom::Start(u64::from(section.file_offset)))
                .is_err()
            {
                continue;
            }
            let mut scoped = (&mut file).take(u64::from(section.size));
            match blackbox_tpk::read_texture_packs_ranged(&mut scoped, |h| wanted_textures.contains_key(&h)) {
                Ok(packs) => {
                    let mut n = 0;
                    for tex in packs.into_iter().flat_map(|p| p.textures) {
                        if let Some(handle) = blackbox_scene::upload_texture(backend, &tex) {
                            materials.insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(&tex))));
                            n += 1;
                        }
                    }
                    println!("[NFSMW-VITA] pool {} uploaded {n} textures", section.name);
                }
                Err(e) => println!("[NFSMW-VITA] pool {} read failed: {e:#}", section.name),
            }
        }
    }

    let mut instances = Vec::new();
    for &t in tiles {
        let section = &index.sections[t];
        // Y0 was already read selectively above; parsing it whole would blow the heap.
        if !section.is_spatial() {
            continue;
        }
        let data = match load_section(&mut file, t, section) {
            Ok(d) => d,
            Err(e) => {
                println!("[NFSMW-VITA] section {t} failed: {e:#}");
                continue;
            }
        };
        upload_section(backend, &data, &wanted_textures, materials, &mut instances);
    }
    instances
}

/// Upload one section's textures and solids, then place its scenery instances. `wanted`
/// filters the textures of huge shared pools down to the ones the tiles reference.
fn upload_section(
    backend: &mut dyn RenderBackend,
    data: &SectionData,
    wanted: &HashMap<u32, ()>,
    materials: &mut HashMap<u32, (TextureHandle, BlendMode)>,
    instances: &mut Vec<Instance>,
) {
    for (i, tex) in data.textures.iter().enumerate() {
        if !wanted.is_empty() && !wanted.contains_key(&tex.name_hash) {
            continue;
        }
        if materials.contains_key(&tex.name_hash) {
            continue;
        }
        let pixels = data.decoded.get(i).and_then(Option::as_deref);
        if let Some(handle) = blackbox_scene::upload_texture_predecoded(backend, tex, pixels) {
            materials.insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(tex))));
        }
    }
    let lookup = |hash: u32| materials.get(&hash).copied();
    // Road and terrain pieces are authored in world space (their vertices already carry the
    // global coordinates, transform identity); scenery instances bring their own matrices.
    // Upload each solid once: it may serve both as a placed piece and as a scenery mesh.
    let mut meshes: HashMap<u32, MeshHandle> = HashMap::new();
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
            meshes.insert(solid.name_hash, mesh);
        }
    }
    // Every scenery instance draws its highest-detail solid with its authored matrix.
    let mut placed = 0usize;
    for scenery in &data.scenery {
        for inst in &scenery.instances {
            let Some(info) = scenery.info_of(inst) else { continue };
            let Some(&key) = info.solid_keys.first() else { continue };
            let Some(&mesh) = meshes.get(&key) else { continue };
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
    println!("[NFSMW-VITA] section: {} solids, {placed}/{total} scenery instances placed", data.solids.len());
}

impl LoadedModel {
    /// A copy of the car's instances (the drive scene re-transforms them each frame).
    pub fn clone_instances(&self) -> Vec<Instance> {
        self.instances.clone()
    }
}

/// The road surface's z near the map centre: the mid-height of the nearest tile's road solids,
/// which are authored in world space.
pub fn road_height(dir: &GameDir, index: &WorldIndex, tiles: &[usize]) -> Option<f32> {
    let mut zs: Vec<f32> = Vec::new();
    let mut file = std::fs::File::open(dir.root().join(&index.stream_file)).ok()?;
    for &t in tiles {
        let section = &index.sections[t];
        let data = load_section(&mut file, t, section).ok()?;
        for solid in &data.solids {
            if solid.name.contains("ROAD") || solid.name.contains("TERRAIN") {
                zs.push((solid.bounds_min[2] + solid.bounds_max[2]) * 0.5);
            }
        }
    }
    if zs.is_empty() {
        return None;
    }
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(zs[zs.len() / 2])
}

/// The drive scene's ground: a heightfield built from the road solids' triangles, queried
/// under the car each tick.
pub struct Ground {
    /// (x, y, z) world-space triangle vertices of the road pieces.
    tris: Vec<[f32; 3]>,
}

impl Ground {
    /// A ground with no triangles: the car never leaves its spawn height.
    pub fn empty() -> Self {
        Self { tris: Vec::new() }
    }

    /// Collect the road solids' triangles from `tiles`. Only names with ROAD/TERRAIN are
    /// taken, so props do not push the ground up.
    pub fn build(dir: &GameDir, index: &WorldIndex, tiles: &[usize]) -> Self {
        let mut tris = Vec::new();
        let Ok(mut file) = std::fs::File::open(dir.root().join(&index.stream_file)) else {
            return Self { tris };
        };
        for &t in tiles {
            if !index.sections[t].is_spatial() {
                continue;
            }
            let Ok(data) = load_section(&mut file, t, &index.sections[t]) else { continue };
            for solid in &data.solids {
                if !(solid.name.contains("ROAD") || solid.name.contains("TERRAIN")) {
                    continue;
                }
                for i in 0..solid.indices.len() / 3 {
                    let (a, b, c) = (solid.indices[i * 3], solid.indices[i * 3 + 1], solid.indices[i * 3 + 2]);
                    if let (Some(&a), Some(&b), Some(&c)) =
                        (solid.vertices.get(a as usize), solid.vertices.get(b as usize), solid.vertices.get(c as usize))
                    {
                        tris.push([a.position[0], a.position[1], a.position[2]]);
                        tris.push([b.position[0], b.position[1], b.position[2]]);
                        tris.push([c.position[0], c.position[1], c.position[2]]);
                    }
                }
            }
        }
        println!("[NFSMW-VITA] ground: {} triangles", tris.len() / 3);
        Self { tris }
    }

    /// The road z under (x, y), or `None` when no triangle covers it. Only triangles within
    /// a step's reach are scanned, so this stays cheap.
    pub fn height_at(&self, x: f32, y: f32, radius: f32) -> Option<f32> {
        let mut best: Option<f32> = None;
        for tri in self.tris.chunks_exact(3) {
            let [ax, ay, az] = tri[0];
            let [bx, by, bz] = tri[1];
            let [cx, cy, cz] = tri[2];
            // Reject by the triangle's coarse box first.
            let min_x = ax.min(bx).min(cx) - radius;
            let max_x = ax.max(bx).max(cx) + radius;
            let min_y = ay.min(by).min(cy) - radius;
            let max_y = ay.max(by).max(cy) + radius;
            if x < min_x || x > max_x || y < min_y || y > max_y {
                continue;
            }
            // Barycentric test in the xy plane.
            let det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
            if det.abs() < 1e-7 {
                continue;
            }
            let l1 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / det;
            let l2 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / det;
            let l3 = 1.0 - l1 - l2;
            if l1 < -0.1 || l2 < -0.1 || l3 < -0.1 {
                continue;
            }
            let z = l1 * az + l2 * bz + l3 * cz;
            // Keep the highest surface under the point: the road, not a tunnel beneath it.
            best = Some(best.map_or(z, |prev: f32| prev.max(z)));
        }
        best
    }
}

/// The vehicle world's view of the heightfield: ray casts straight down, y-up
/// (`blackbox_vehicle`'s convention), backed by the road triangles in xz-up world space.
pub struct SimGround {
    /// (x, y, z) road triangles in world space (z up).
    pub field: Ground,
}

impl SimGround {
    /// A hit against the heightfield for a ray `origin + t*dir` (y-up space, t 0..max).
    fn cast(&self, origin: Vec3, dir: Vec3, max_distance: f32) -> Option<GroundHit> {
        // Step along the ray and follow the height, refining the crossing.
        let step = 1.0_f32.min(max_distance / 4.0);
        let mut t = 0.0_f32;
        let mut prev_gap = self.gap(origin, dir, 0.0);
        while t < max_distance {
            t += step;
            let gap = self.gap(origin, dir, t);
            if prev_gap > 0.0 && gap <= 0.0 {
                // Crossing inside this step: binary search, then interpolate the normal.
                let (mut lo, mut hi) = (t - step, t);
                for _ in 0..6 {
                    let mid = (lo + hi) * 0.5;
                    if self.gap(origin, dir, mid) > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let t_hit = (lo + hi) * 0.5;
                if t_hit > max_distance {
                    return None;
                }
                let p = origin + dir * t_hit;
                let normal = self.normal_at(p.x, p.y);
                return Some(GroundHit {
                    distance: t_hit,
                    normal,
                    surface: SurfaceGrip::DEFAULT,
                });
            }
            prev_gap = gap;
        }
        None
    }

    /// Height above the ground of the point `origin + t*dir`: positive in the air, negative under.
    fn gap(&self, origin: Vec3, dir: Vec3, t: f32) -> f32 {
        let p = origin + dir * t;
        match self.field.height_at(p.x, p.y, 0.5) {
            Some(z) => p.z - z,
            None => f32::INFINITY,
        }
    }

    /// The heightfield's world-z normal at a point, from the nearest triangle plane.
    fn normal_at(&self, x: f32, y: f32) -> Vec3 {
        for tri in self.field.tris.chunks_exact(3) {
            let [ax, ay, az] = tri[0];
            let [bx, by, bz] = tri[1];
            let [cx, cy, cz] = tri[2];
            let min_x = ax.min(bx).min(cx) - 0.5;
            let max_x = ax.max(bx).max(cx) + 0.5;
            let min_y = ay.min(by).min(cy) - 0.5;
            let max_y = ay.max(by).max(cy) + 0.5;
            if x < min_x || x > max_x || y < min_y || y > max_y {
                continue;
            }
            let det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
            if det.abs() < 1e-7 {
                continue;
            }
            let l1 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / det;
            let l2 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / det;
            let l3 = 1.0 - l1 - l2;
            if l1 < -0.05 || l2 < -0.05 || l3 < -0.05 {
                continue;
            }
            // Normal from the cross product of two edges, pointed up.
            let (e1x, e1y, e1z) = (bx - ax, by - ay, bz - az);
            let (e2x, e2y, e2z) = (cx - ax, cy - ay, cz - az);
            let (nx, ny, nz) = (e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x);
            let n = Vec3::new(nx, ny, nz);
            let up = if n.z < 0.0 { -n } else { n };
            return up.normalize_or_zero();
        }
        Vec3::Z
    }
}

impl blackbox_vehicle::Ground for SimGround {
    fn hit(&self, origin: Vec3, dir: Vec3, max_distance: f32) -> Option<GroundHit> {
        self.cast(origin, dir, max_distance)
    }
}

/// The physically simulated player car (`blackbox_vehicle::Vehicle`) over the heightfield.
pub struct DriveState {
    pub car: Vehicle,
    /// The road height under the car when it spawned; the physics owns the height after that.
    spawn_z: f32,
    /// The assembled car model's instances, re-based onto the physics body each frame.
    pub body: Vec<Instance>,
}

impl DriveState {
    pub fn new(
        model: &LoadedModel,
        spec: blackbox_vehicle::VehicleSpec,
        spawn: [f32; 2],
        yaw: f32,
        ground: &SimGround,
        ground_z: f32,
    ) -> Self {
        let mut car = Vehicle::new(spec);
        // Car space (+x forward, +y left, +z up) is also the physics space (z forward, y up, x right
        // is the body convention; the body's z carries the forward speed). Place via the world ray cast.
        let placed = car.place_on_ground(ground, spawn[0], spawn[1], ground_z + 3.0, yaw);
        if !placed {
            println!("[NFSMW-VITA] ground placement failed, dropping onto the plane");
            car.place(Vec3::new(spawn[0], spawn[1], ground_z + 1.0), Quat::IDENTITY);
        }
        Self { car, spawn_z: ground_z, body: model.instances.clone() }
    }

    /// Fixed 60 Hz physics steps from the pad.
    pub fn step(&mut self, input: &InputState, ground: &SimGround) {
        for _ in 0..2 {
            self.car.step(blackbox_vehicle::FIXED_STEP, input, ground);
        }
    }

    /// The car body's transform in render space (z-up world, model faces +x, origin at the ground).
    pub fn transform(&self) -> Mat4 {
        let p = self.car.position();
        let rot = self.car.orientation();
        // Physics space: x right, y up, z forward. Render world: z up on the ground plane,
        // model +x forward. The body's axes map: forward -> +x, right -> -y, up -> +z.
        let forward = rot * Vec3::Z;
        let right = rot * Vec3::X;
        let up = rot * Vec3::Y;
        let world_forward = Vec3::new(forward.y, -forward.x, forward.z);
        let world_right = Vec3::new(right.y, -right.x, right.z);
        let world_up = Vec3::new(up.y, -up.x, up.z);
        let basis = Mat3::from_cols(world_forward, -world_right, world_up);
        Mat4::from_translation(Vec3::new(p.x, p.y, p.z - 0.09)) * Mat4::from_mat3(basis)
    }
}

/// Chase camera: behind the car, looking at it.
pub fn chase_view(car: &Vehicle, distance: f32, height: f32) -> (Vec3, Vec3) {
    let p = car.position();
    let rot = car.orientation();
    let forward = rot * Vec3::Z;
    let world_forward = Vec3::new(forward.y, -forward.x, forward.z);
    let eye = Vec3::new(p.x - world_forward.x * distance, p.y - world_forward.y * distance, p.z + height);
    (eye, Vec3::new(p.x, p.y, p.z + 1.0))
}
