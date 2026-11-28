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
    let mut wanted_meshes: HashMap<u32, ()> = HashMap::new();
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
        // The scenery's external meshes live in the shared X0 library; note which ones.
        for scenery in &data.scenery {
            for inst in &scenery.instances {
                if let Some(info) = scenery.info_of(inst) {
                    for &key in &info.solid_keys {
                        if key != 0 {
                            wanted_meshes.insert(key, ());
                        }
                    }
                }
            }
        }
    }
    println!(
        "[NFSMW-VITA] {} textures and {} library meshes referenced by the tiles",
        wanted_textures.len(),
        wanted_meshes.len()
    );

    // The X0 library solids bring their own textures; scan the wanted ones so the Y0 pool
    // filter keeps them too.
    for &t in tiles {
        let section = &index.sections[t];
        if section.is_spatial() || section.size == 0 || !section.name.eq_ignore_ascii_case("X0") {
            continue;
        }
        let Ok(data) = load_section(&mut file, t, section) else { continue };
        for solid in &data.solids {
            if !wanted_meshes.contains_key(&solid.name_hash) {
                continue;
            }
            for group in &solid.groups {
                if let Some(hash) = group.diffuse_texture(solid) {
                    wanted_textures.insert(hash, ());
                }
            }
        }
    }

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

    // The tiles carry some of the library's textures themselves: put them up before the
    // library meshes, whose draw ranges bake their material handles at upload time.
    for &t in tiles {
        let section = &index.sections[t];
        if !section.is_spatial() {
            continue;
        }
        let data = match load_section(&mut file, t, section) {
            Ok(d) => d,
            Err(_) => continue,
        };
        for (i, tex) in data.textures.iter().enumerate() {
            if !wanted_textures.contains_key(&tex.name_hash) || materials.contains_key(&tex.name_hash) {
                continue;
            }
            let pixels = data.decoded.get(i).and_then(Option::as_deref);
            if let Some(handle) = blackbox_scene::upload_texture_predecoded(backend, tex, pixels) {
                materials.insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(tex))));
            }
        }
    }

    // Some world hashes live in the global texture file, not the track stream (the traffic
    // cars' WINDOW_MASK is one): read GLOBALB.BUN for whatever is still missing.
    if let Ok(bytes) = std::fs::read(dir.root().join("GLOBAL/GLOBALB.BUN")) {
        let still: std::collections::HashSet<u32> = wanted_textures
            .keys()
            .filter(|h| !materials.contains_key(h))
            .copied()
            .collect();
        if let Ok(packs) = blackbox_tpk::read_texture_packs_filtered(&bytes, |h| still.contains(&h)) {
            let mut n = 0;
            for tex in packs.into_iter().flat_map(|p| p.textures) {
                if materials.contains_key(&tex.name_hash) {
                    continue;
                }
                if let Some(handle) = blackbox_scene::upload_texture(backend, &tex) {
                    materials.insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(&tex))));
                    n += 1;
                }
            }
            println!("[NFSMW-VITA] GLOBALB uploaded {n} textures");
        }
    }

    // Whatever is still missing (a hash can live in a file we do not read) draws neutral
    // grey instead of the white fallback, so the shape stays readable.
    for hash in wanted_textures.keys() {
        if materials.contains_key(hash) {
            continue;
        }
        let grey = [0x50u8; 4 * 4 * 4];
        let handle = backend.create_texture(&blackbox_gfx::TextureDesc {
            label: "texture fallback",
            width: 4,
            height: 4,
            format: blackbox_gfx::PixelFormat::Rgba8,
            mips: vec![&grey],
        });
        materials.insert(*hash, (handle, BlendMode::Opaque));
    }

    // The X0 library holds the track's shared solids (buildings, props); the tiles' scenery
    // references them by hash. Upload only the referenced ones: the whole library blows the
    // heap. Its meshes are drawn through the placing instances, never on their own.
    let mut library: HashMap<u32, MeshHandle> = HashMap::new();
    for &t in tiles {
        let section = &index.sections[t];
        if section.is_spatial() || section.size == 0 || !section.name.eq_ignore_ascii_case("X0") {
            continue;
        }
        let data = match load_section(&mut file, t, section) {
            Ok(d) => d,
            Err(e) => {
                println!("[NFSMW-VITA] library {t} failed: {e:#}");
                continue;
            }
        };
        let lookup = |hash: u32| materials.get(&hash).copied();
        for solid in &data.solids {
            if !wanted_meshes.contains_key(&solid.name_hash) {
                continue;
            }
            if let Some(mesh) = blackbox_scene::upload_solid(backend, solid, &lookup, Shading::Lit) {
                library.insert(solid.name_hash, mesh);
            }
        }
        println!("[NFSMW-VITA] library: {} of {} solids uploaded", library.len(), data.solids.len());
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
        upload_section(backend, &data, &wanted_textures, materials, &library, &mut instances);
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
    library: &HashMap<u32, MeshHandle>,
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
            let Some(&mesh) = meshes.get(&key).or_else(|| library.get(&key)) else { continue };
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
/// under the car each tick. A uniform grid over the xy plane keeps each lookup to the few
/// triangles of a cell instead of a sweep over all of them.
pub struct Ground {
    /// (x, y, z) world-space triangle vertices of the road pieces, three per triangle.
    tris: Vec<[f32; 3]>,
    /// `grid[cell] = triangle indices` whose coarse box touches the `CELL`-metre cell.
    grid: HashMap<[i32; 2], Vec<u32>>,
}

impl Ground {
    /// A ground with no triangles: the car never leaves its spawn height.
    pub fn empty() -> Self {
        Self { tris: Vec::new(), grid: HashMap::new() }
    }

    /// Collect the road solids' triangles from `tiles`. Only names with ROAD/TERRAIN are
    /// taken, so props do not push the ground up.
    pub fn build(dir: &GameDir, index: &WorldIndex, tiles: &[usize]) -> Self {
        let mut tris = Vec::new();
        let Ok(mut file) = std::fs::File::open(dir.root().join(&index.stream_file)) else {
            return Self { tris, grid: HashMap::new() };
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
        // Steep faces (cliff walls, cut slopes) act as invisible walls to a wheel's downward
        // ray when the car clips them from the side: a drive-on surface stays within ~50
        // degrees of vertical, so drop the rest.
        tris = tris
            .chunks_exact(3)
            .filter(|tri| {
                let [ax, ay, az] = tri[0];
                let [bx, by, bz] = tri[1];
                let [cx, cy, cz] = tri[2];
                let (e1x, e1y, e1z) = (bx - ax, by - ay, bz - az);
                let (e2x, e2y, e2z) = (cx - ax, cy - ay, cz - az);
                let (nx, ny, nz) = (e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x);
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                len > 1e-6 && (nz / len).abs() > 0.64
            })
            .flat_map(|t| t.to_vec())
            .collect();
        let mut grid: HashMap<[i32; 2], Vec<u32>> = HashMap::new();
        for (i, tri) in tris.chunks_exact(3).enumerate() {
            let min_x = tri[0][0].min(tri[1][0]).min(tri[2][0]);
            let max_x = tri[0][0].max(tri[1][0]).max(tri[2][0]);
            let min_y = tri[0][1].min(tri[1][1]).min(tri[2][1]);
            let max_y = tri[0][1].max(tri[1][1]).max(tri[2][1]);
            let (c0, c1) = (cell(min_x, min_y), cell(max_x, max_y));
            for cx in c0[0]..=c1[0] {
                for cy in c0[1]..=c1[1] {
                    grid.entry([cx, cy]).or_default().push(i as u32);
                }
            }
        }
        println!("[NFSMW-VITA] ground: {} triangles, {} cells", tris.len() / 3, grid.len());
        Self { tris, grid }
    }

    /// The road z under (x, y), or `None` when no triangle covers it. The grid narrows the
    /// sweep to the triangles of the point's cell (and its neighbours when `radius` spans one).
    pub fn height_at(&self, x: f32, y: f32, radius: f32) -> Option<f32> {
        let mut best: Option<f32> = None;
        let c0 = cell(x - radius, y - radius);
        let c1 = cell(x + radius, y + radius);
        for cx in c0[0]..=c1[0] {
            for cy in c0[1]..=c1[1] {
                let Some(indices) = self.grid.get(&[cx, cy]) else { continue };
                for &i in indices {
                    let tri = &self.tris[i as usize * 3..i as usize * 3 + 3];
                    let [ax, ay, az] = tri[0];
                    let [bx, by, bz] = tri[1];
                    let [cx2, cy2, cz2] = tri[2];
                    // Barycentric test in the xy plane.
                    let det = (by - cy2) * (ax - cx2) + (cx2 - bx) * (ay - cy2);
                    if det.abs() < 1e-7 {
                        continue;
                    }
                    let l1 = ((by - cy2) * (x - cx2) + (cx2 - bx) * (y - cy2)) / det;
                    let l2 = ((cy2 - ay) * (x - cx2) + (ax - cx2) * (y - cy2)) / det;
                    let l3 = 1.0 - l1 - l2;
                    if l1 < -0.1 || l2 < -0.1 || l3 < -0.1 {
                        continue;
                    }
                    let z = l1 * az + l2 * bz + l3 * cz2;
                    // Keep the highest surface under the point: the road, not a tunnel beneath it.
                    best = Some(best.map_or(z, |prev: f32| prev.max(z)));
                }
            }
        }
        best
    }
}

/// The ground grid's cell size, metres.
const CELL: f32 = 32.0;

/// The grid cell of a world plane point.
fn cell(x: f32, y: f32) -> [i32; 2] {
    [(x / CELL).floor() as i32, (y / CELL).floor() as i32]
}

/// The vehicle world's ground: the resident sections' collision packs (the game's own
/// road surfaces, barriers and steep faces), ray-cast through `CollisionWorld` — the same
/// path the full game drives on (scenes/world/drive/ground.rs).
pub struct SimGround {
    pub collision: blackbox_collision::CollisionWorld,
    pub surfaces: nfsmw_data::car::physics::SurfaceTable,
    /// The placed props' boxes in physics space (parked cars and other spawner-linked
    /// scenery): the collision packs do not carry them, the game resolves them as props
    /// (scenes/world/drive/props.rs). Each box is the instance transform with the OBB half
    /// extents; the wall probes ray-cast them like any other wall.
    pub prop_boxes: Vec<PropBox>,
}

/// One placed prop's oriented box in physics space.
pub struct PropBox {
    /// Centre in physics space.
    pub centre: Vec3,
    /// The box's world axes (columns of the render transform, mapped to physics).
    pub axes: [Vec3; 3],
    /// Half extents along those axes.
    pub half: Vec3,
}

impl PropBox {
    /// The nearest point of the box to `p`, or `None` if `p` is inside the box.
    fn surface_normal(&self, p: Vec3) -> Option<(Vec3, f32)> {
        let d = p - self.centre;
        let local = Vec3::new(d.dot(self.axes[0]), d.dot(self.axes[1]), d.dot(self.axes[2]));
        if local.x.abs() < self.half.x && local.y.abs() < self.half.y && local.z.abs() < self.half.z {
            return None;
        }
        // The box face each axis pushes out of, deepest axis wins.
        let over = Vec3::new(
            local.x.abs() - self.half.x,
            local.y.abs() - self.half.y,
            local.z.abs() - self.half.z,
        );
        let axis = if over.x >= over.y && over.x >= over.z { 0 } else if over.y >= over.z { 1 } else { 2 };
        let sign = if local[axis] >= 0.0 { 1.0 } else { -1.0 };
        let normal = self.axes[axis] * sign;
        Some((normal, -over[axis].max(0.0)))
    }
}

impl SimGround {
    /// A ground with no collision: the car falls to its spawn height and stays.
    pub fn empty() -> Self {
        Self {
            collision: blackbox_collision::CollisionWorld::new(None),
            surfaces: nfsmw_data::car::physics::SurfaceTable::default(),
            prop_boxes: Vec::new(),
        }
    }
}

impl SimGround {
    /// The first wall (a barrier or a steep face, never the floor) between two physics-space
    /// points: the body's wall probe (scenes/world/drive/walls.rs's world_cast_with_mask).
    fn wall_probe(&self, from: Vec3, to: Vec3) -> Option<(Vec3, Vec3)> {
        let options = blackbox_collision::RayOptions {
            exclude: 0,
            skip_groups: true,
            ..blackbox_collision::RayOptions::default()
        };
        let hit = self.collision.ray_cast(from.to_array(), to.to_array(), &options);
        // Rear-facing one-way barriers pass.
        let pack_hit = hit.filter(|h| {
            !(h.kind == blackbox_collision::HitKind::Barrier
                && h.surface_flags & blackbox_collision::BARRIER_TWO_SIDED == 0
                && !h.front_facing)
        });
        // The placed props: a point inside a box is pushed to its surface (the boxes are
        // small, so the probe's own point catches them; a ray that clips an edge is found
        // by sampling along it).
        let mut best: Option<(Vec3, Vec3)> = pack_hit.map(|h| (Vec3::from(h.point), Vec3::from(h.normal)));
        let mut best_t = pack_hit.as_ref().map(|h| h.t).unwrap_or(1.0);
        for steps in 0..4 {
            let p = from.lerp(to, steps as f32 / 3.0);
            for (i, box_) in self.prop_boxes.iter().enumerate() {
                if i >= self.prop_boxes.len() {
                    break;
                }
                let Some((normal, depth)) = box_.surface_normal(p) else { continue };
                // Depth < 0 means the sample is inside: push the sample out along the normal.
                let point = if depth < 0.0 { p + normal * (-depth) } else { p };
                let t = (point - from).length() / (to - from).length().max(1e-4);
                if t < best_t {
                    best_t = t;
                    best = Some((point, normal));
                }
            }
        }
        best
    }
}

/// A centre that crossed a wall since the last step: the segment from `previous` to `position`
/// hits a wall whose face opposes the motion.
fn sweep_contact(ground: &SimGround, previous: Vec3, position: Vec3) -> Option<(Vec3, Vec3)> {
    let dir = position - previous;
    let len = dir.length();
    if len < 1e-4 {
        return None;
    }
    let options = blackbox_collision::RayOptions {
        exclude: 0,
        skip_groups: true,
        ..blackbox_collision::RayOptions::default()
    };
    let hit = ground.collision.ray_cast(previous.to_array(), position.to_array(), &options)?;
    let normal = Vec3::from(hit.normal);
    // Only a face opposing the motion is a wall the centre crossed.
    (normal.dot(-dir) / len > 0.3).then(|| (Vec3::from(hit.point), normal))
}

impl blackbox_vehicle::Ground for SimGround {
    fn surface_grip(&self, tag: u32) -> SurfaceGrip {
        self.surfaces.grip(tag)
    }

    fn body_friction(&self, surface: u32) -> f32 {
        self.surfaces.body_friction(surface)
    }

    fn world_friction(&self, surface: u32) -> f32 {
        self.surfaces.world_friction(surface)
    }

    fn hit(&self, origin: Vec3, dir: Vec3, max_distance: f32) -> Option<GroundHit> {
        let end = origin + dir * max_distance;
        let options = blackbox_collision::RayOptions {
            barriers: false,
            skip_groups: true,
            exclude: u32::from(blackbox_collision::SURFACE_NO_GROUND)
                | u32::from(blackbox_collision::GROUP_EXCLUSION),
            ..blackbox_collision::RayOptions::default()
        };
        let hit = self.collision.ray_cast(origin.to_array(), end.to_array(), &options)?;
        Some(GroundHit {
            distance: hit.t * max_distance,
            normal: Vec3::from(hit.normal),
            surface: self.surfaces.grip(hit.surface_hash),
        })
    }
}

/// The physically simulated player car (`blackbox_vehicle::Vehicle`) over the heightfield.
pub struct DriveState {
    pub car: Vehicle,
    /// How the body reacts to walls (the pvehicle's walls record).
    wall_spec: nfsmw_data::car::physics::WallSpec,
    /// Real time not yet simulated, so the fixed step tracks the frame rate.
    pending_time: f32,
    /// The road height under the car when it spawned; the physics owns the height after that.
    spawn_z: f32,
    /// The assembled car model's instances, re-based onto the physics body each frame.
    pub body: Vec<Instance>,
    /// Body-frame indices of the front wheel instances (corners 0 and 1), for steering.
    front_wheels: [usize; 2],
    /// Body-frame indices of the rear wheel instances (corners 2 and 3), which roll only.
    rear_wheels: [usize; 2],
}

impl DriveState {
    pub fn new(
        model: &LoadedModel,
        spec: blackbox_vehicle::VehicleSpec,
        walls: nfsmw_data::car::physics::WallSpec,
        spawn: [f32; 3],
        yaw: f32,
        ground: &SimGround,
        ground_z: f32,
    ) -> Self {
        let mut car = Vehicle::new(spec);
        // Place via the world ray cast: (x, z) on the physics ground plane, the ray from
        // above the road down.
        let placed = car.place_on_ground(ground, spawn[0], spawn[2], spawn[1] + 3.0, yaw);
        if !placed {
            println!("[NFSMW-VITA] ground placement failed, dropping onto the plane");
            car.place(Vec3::new(spawn[0], spawn[1] + 1.0, spawn[2]), Quat::IDENTITY);
        }
        // Which instances are the wheels: the assembly labels them by corner.
        let mut front = [usize::MAX; 2];
        let mut rear = [usize::MAX; 2];
        let mut f = 0;
        let mut r = 0;
        for (i, corner) in model.corners.iter().enumerate() {
            let Some(corner) = corner else { continue };
            if *corner < 2 && f < 2 {
                front[f] = i;
                f += 1;
            } else if *corner >= 2 && r < 2 {
                rear[r] = i;
                r += 1;
            }
        }
        Self {
            car,
            wall_spec: walls,
            pending_time: 0.0,
            spawn_z: ground_z,
            body: model.instances.clone(),
            front_wheels: front,
            rear_wheels: rear,
        }
    }

    /// Fixed 60 Hz physics steps from the pad, then the body's wall probes against the
    /// collision packs (scenes/world/drive/walls.rs's resolve, minus props and telemetry).
    /// `frame_seconds` accumulates: one physics step per 1/60 s of real time, whatever the
    /// frame rate (a 30 FPS frame runs two).
    pub fn step(&mut self, input: &InputState, ground: &SimGround, frame_seconds: f32) {
        self.pending_time += frame_seconds;
        while self.pending_time >= blackbox_vehicle::FIXED_STEP {
            self.pending_time -= blackbox_vehicle::FIXED_STEP;
            let previous = self.car.body().position;
            self.car.step(blackbox_vehicle::FIXED_STEP, input, ground);
            self.resolve_walls(previous, ground);
        }
    }

    /// The body's mid-height probes against the packs: every one that sticks into a wall is
    /// pushed out and reacts through the rigid body's impulse routine.
    fn resolve_walls(&mut self, previous: Vec3, ground: &SimGround) {
        const FLOOR_NORMAL: f32 = 0.7;
        const MAX_DEPTH: f32 = 1.5;
        let body = self.car.body();
        let half = body.dimension() + body.spec().collision_box_pad;
        let (position, rot) = (body.position, body.rotation());
        let walls = &self.wall_spec;
        // The probes of the body's mid-height outline, cast from the centre outwards.
        let probes = [
            Vec3::new(half.x, 0.0, half.z),
            Vec3::new(-half.x, 0.0, half.z),
            Vec3::new(half.x, 0.0, -half.z),
            Vec3::new(-half.x, 0.0, -half.z),
            Vec3::new(0.0, 0.0, half.z),
            Vec3::new(0.0, 0.0, -half.z),
            Vec3::new(half.x, 0.0, 0.0),
            Vec3::new(-half.x, 0.0, 0.0),
        ];
        // A centre that crossed a wall since the last step goes back before the probes run,
        // or they would push the car on through.
        if let Some(hit) = sweep_contact(ground, previous, position) {
            let depth = (hit.0 - position).dot(hit.1);
            if depth > 0.0 {
                let plane = blackbox_vehicle::rigid_body::PlaneContact {
                    point: hit.0,
                    normal: hit.1,
                    friction_static: walls.friction[0],
                    friction_kinetic: walls.friction[1].min(walls.friction[0]),
                };
                let params = blackbox_vehicle::rigid_body::ContactParams {
                    restitution: 0.0,
                    inertia_scale: walls.moment_scale,
                };
                let _ = self.car.body_mut().react_plane_at(&plane, &params, None);
                return;
            }
        }
        // Collect every probing hit, resolve only the deepest: reacting to several probes
        // at once sums their angular impulses and spins the car.
        let mut deepest: Option<(Vec3, Vec3, f32)> = None;
        for &local in &probes {
            let probe = position + rot * local;
            let Some(hit) = ground.wall_probe(position, probe) else { continue };
            // Floor faces belong to the wheel handling.
            if hit.1.y.abs() > FLOOR_NORMAL {
                continue;
            }
            let depth = (hit.0 - probe).dot(hit.1);
            if depth <= 1e-4 || depth >= MAX_DEPTH {
                continue;
            }
            deepest = match deepest {
                Some((_, _, d)) if d >= depth => deepest,
                _ => Some((hit.0, hit.1, depth)),
            };
        }
        let Some((point, normal, _depth)) = deepest else { return };
        // The game's wall reaction: the contact acts at the centre on the body's mid height,
        // and a head-on hit damps the yaw spin instead of feeding it.
        let cog = self.car.body().world_cog();
        let centre = Vec3::new(cog.x, position.y, cog.z);
        let nose = -normal.dot(rot.z_axis);
        let closing = (-normal.dot(self.car.body().linear_velocity) / 5.0).clamp(0.0, 1.0);
        let damp = ((nose + 1.0) / 2.0).clamp(0.0, 1.0);
        let e = Vec3::new(normal.dot(rot.x_axis), normal.dot(rot.y_axis), normal.dot(rot.z_axis))
            * walls.elasticity;
        let mut params = blackbox_vehicle::rigid_body::ContactParams {
            restitution: e.length(),
            inertia_scale: walls.moment_scale,
        };
        params.restitution = 0.0;
        params.inertia_scale.y *= 1.0 + closing * damp * 8.0;
        let plane = blackbox_vehicle::rigid_body::PlaneContact {
            point,
            normal,
            friction_static: walls.friction[0],
            friction_kinetic: walls.friction[1].min(walls.friction[0]),
        };
        let _ = self.car.body_mut().react_plane_at(&plane, &params, Some(centre));
    }

    /// The posed instances for a frame: the body in world space, the front wheels turned by
    /// the steering, all four spun by their roll (the physics tracks none of that, so the
    /// visual spin is the speed over the wheel radius).
    pub fn posed(&self) -> Vec<Instance> {
        let car_transform = self.transform();
        let angles = self.car.wheel_angles();
        let speed = self.car.forward_speed();
        // The wheel solid's radius is roughly half its height; the visual spin per frame.
        let spin = speed * blackbox_vehicle::FIXED_STEP / 0.32;
        let mut out = Vec::with_capacity(self.body.len());
        for (i, inst) in self.body.iter().enumerate() {
            let mut posed = inst.clone();
            posed.transform = car_transform * posed.transform;
            if self.front_wheels.contains(&i) {
                // Steering: rotate about the physics up axis through the wheel's own centre.
                // The angles are already radians (+ = right); about the vertical through the
                // wheel's own centre, negative because the render +z turn to the left.
                let angle = if i == self.front_wheels[0] { angles.left } else { angles.right };
                let pivot = posed.transform.w_axis.truncate();
                let turn = Mat4::from_translation(pivot)
                    * Mat4::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), -angle)
                    * Mat4::from_translation(-pivot);
                posed.transform = turn * posed.transform;
            } else if self.rear_wheels.contains(&i) {
                let roll = Mat4::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), 0.0);
                let _ = roll;
            }
            let _ = spin;
            out.push(posed);
        }
        out
    }

    /// The car body's transform in render space. The physics space is x right, y up, z forward;
    /// the render world swaps the last two: a physics vector (x, y, z) is (x, z, y) in the world.
    /// The car model faces +x, its +y is left and +z up.
    pub fn transform(&self) -> Mat4 {
        let p = self.car.position();
        let rot = self.car.orientation();
        // bConvertToBond: render (x, y, z) -> physics (-y, z, x); the inverse maps a physics
        // vector (px, py, pz) to render (pz, -px, py).
        let to_world = |v: Vec3| Vec3::new(v.z, -v.x, v.y);
        let world_forward = to_world(rot * Vec3::Z);
        let world_right = to_world(rot * Vec3::X);
        let world_up = to_world(rot * Vec3::Y);
        let basis = Mat3::from_cols(world_forward, -world_right, world_up);
        Mat4::from_translation(to_world(p) - Vec3::Z * 0.09) * Mat4::from_mat3(basis)
    }
}

/// Chase camera: behind the car, looking at it.
pub fn chase_view(car: &Vehicle, distance: f32, height: f32) -> (Vec3, Vec3) {
    let p = car.position();
    let rot = car.orientation();
    let to_world = |v: Vec3| Vec3::new(v.z, -v.x, v.y);
    let forward = to_world(rot * Vec3::Z);
    let eye = to_world(p) - forward * distance + Vec3::Z * height;
    (eye, to_world(p) + Vec3::Z)
}
