//! Tile streaming: the world loads and unloads around the car as it drives. The shared
//! sections (the X0 mesh library, the Y0 texture pool) stay resident once; the map tiles
//! come and go with the car, in small batches so a frame never hitches.

use std::collections::HashMap;
use std::io::{Read, Seek};

use blackbox_gfx::{BlendMode, Instance, MeshHandle, RenderBackend, Shading, TextureHandle};
use game_install::GameDir;
use nfsmw_data::world::{SectionData, WorldIndex, load_section};

use crate::drive::upload_tile;
use crate::physics::PropBox;

/// How far from the car a tile stays loaded, metres (a tile's own radius adds to it).
const RADIUS: f32 = 350.0;
/// Tiles loaded or unloaded per [`TileStream::update`], so one frame carries the cost of
/// only a few section parses and uploads.
const BATCH: usize = 3;

/// The streamed world: what is resident and what the tiles brought.
pub struct TileStream {
    pub index: WorldIndex,
    dir: GameDir,
    /// Every resident texture hash: GPU handle and blend mode.
    materials: HashMap<u32, (TextureHandle, BlendMode)>,
    /// The X0 library's meshes (shared by every tile's scenery; they outlive the tiles).
    library: HashMap<u32, MeshHandle>,
    /// The resident tiles, keyed by section index.
    resident: HashMap<usize, Tile>,
    /// Textures read out of the Y0 pool at least once: a later tile's missing hash is
    /// looked up here before falling back to grey (the pool is re-read filtered, cheap).
    pooled: HashMap<u32, ()>,
}

/// One resident tile: its own GPU meshes and texture hashes, its scene contributions.
struct Tile {
    /// The tile's own solid meshes to destroy on unload.
    meshes: Vec<MeshHandle>,
    /// Texture hashes first uploaded by this tile, to destroy on unload.
    textures: Vec<u32>,
    /// Where the tile's instance block sits in the scene's world list, and its length.
    scene_base: usize,
    scene_count: usize,
    /// The tile's collision pack section number, for `CollisionWorld::remove_from_grid`.
    collision_section: u32,
    /// Where the tile's prop boxes sit in `SimGround::prop_boxes`, and their count.
    prop_base: usize,
    prop_count: usize,
}

/// The scene-side result of loading one tile.
pub struct TileLoad {
    /// The streaming section index the tile came from (the `commit` key).
    pub tile: usize,
    pub instances: Vec<Instance>,
    pub prop_boxes: Vec<PropBox>,
    /// The collision pack's section number (0 when the tile has none).
    pub section: u32,
}

/// The scene-side effect of unloading one tile.
pub struct TileUnload {
    /// The collision pack's section number to drop (0 when there was none).
    pub section: u32,
    /// The instance block to drop from the scene's world list.
    pub scene_base: usize,
    pub scene_count: usize,
    /// The prop-box range to drop from `SimGround::prop_boxes`.
    pub prop_base: usize,
    pub prop_count: usize,
}

impl TileStream {
    /// Opens the track and reads its shared sections once.
    pub fn open(backend: &mut dyn RenderBackend, dir: &GameDir, track: &str) -> Option<Self> {
        let index = WorldIndex::open(dir, track).ok()?;
        let mut stream = Self {
            index,
            dir: dir.clone(),
            materials: HashMap::new(),
            library: HashMap::new(),
            resident: HashMap::new(),
            pooled: HashMap::new(),
        };
        stream.load_shared(backend);
        Some(stream)
    }

    /// Reads the X0 library (the tiles' external meshes) and seeds the Y0 pool's hash set.
    /// The library's own textures come from the pool or GLOBALB before its meshes upload,
    /// because a mesh's draw ranges bake material handles.
    fn load_shared(&mut self, backend: &mut dyn RenderBackend) {
        let Some(x0) = self.section_by_number(2400) else { return };
        let Ok(mut file) = std::fs::File::open(self.dir.root().join(&self.index.stream_file)) else {
            return;
        };
        // The Y0 pool's hash list: a later tile's missing hash checks this first.
        if let Some(y0) = self.section_by_number(2500) {
            let section = &self.index.sections[y0];
            if file.seek(std::io::SeekFrom::Start(u64::from(section.file_offset))).is_ok() {
                let mut scoped = (&mut file).take(u64::from(section.size));
                match blackbox_tpk::read_texture_packs_ranged(&mut scoped, |_| true) {
                    Ok(packs) => {
                        let n = packs.iter().map(|p| p.textures.len()).sum::<usize>();
                        for tex in packs.into_iter().flat_map(|p| p.textures) {
                            self.pooled.insert(tex.name_hash, ());
                        }
                        println!("[NFSMW-VITA] pool Y0: {n} hashes indexed");
                    }
                    Err(e) => println!("[NFSMW-VITA] pool Y0 read failed: {e:#}"),
                }
            }
        }
        let Ok(data) = load_section(&mut file, x0, &self.index.sections[x0]) else { return };
        let mut wanted = HashMap::new();
        for solid in &data.solids {
            for group in &solid.groups {
                if let Some(hash) = group.diffuse_texture(solid) {
                    wanted.insert(hash, ());
                }
            }
        }
        self.fill_missing(backend, &wanted);
        let lookup = |hash: u32| self.materials.get(&hash).copied();
        for solid in &data.solids {
            if let Some(mesh) = blackbox_scene::upload_solid(backend, solid, &lookup, Shading::Lit) {
                self.library.insert(solid.name_hash, mesh);
            }
        }
        println!("[NFSMW-VITA] library: {} of {} solids uploaded", self.library.len(), data.solids.len());
    }

    /// Uploads the wanted hashes still missing: the Y0 pool (filtered), GLOBALB.BUN, then
    /// a neutral grey fallback so shapes stay readable.
    fn fill_missing(&mut self, backend: &mut dyn RenderBackend, wanted: &HashMap<u32, ()>) {
        let missing: std::collections::HashSet<u32> = wanted
            .keys()
            .filter(|h| !self.materials.contains_key(h))
            .copied()
            .collect();
        if missing.is_empty() {
            return;
        }
        self.fill_from_pool(backend, &missing);
        self.fill_from_globalb(backend, &missing);
        let grey = [0x50u8; 4 * 4 * 4];
        for &hash in missing.iter() {
            if self.materials.contains_key(&hash) {
                continue;
            }
            let handle = backend.create_texture(&blackbox_gfx::TextureDesc {
                label: "texture fallback",
                width: 4,
                height: 4,
                format: blackbox_gfx::PixelFormat::Rgba8,
                mips: vec![&grey],
            });
            self.materials.insert(hash, (handle, BlendMode::Opaque));
        }
    }

    /// Pulls the missing hashes from the Y0 pool, filtered to them (a ranged read of just
    /// those images; the pool is hundreds of megabytes parsed whole).
    fn fill_from_pool(&mut self, backend: &mut dyn RenderBackend, missing: &std::collections::HashSet<u32>) {
        let Some(y0) = self.section_by_number(2500) else { return };
        let Ok(mut file) = std::fs::File::open(self.dir.root().join(&self.index.stream_file)) else {
            return;
        };
        let section = &self.index.sections[y0];
        if file.seek(std::io::SeekFrom::Start(u64::from(section.file_offset))).is_err() {
            return;
        }
        let mut scoped = (&mut file).take(u64::from(section.size));
        if let Ok(packs) =
            blackbox_tpk::read_texture_packs_ranged(&mut scoped, |h| missing.contains(&h))
        {
            let mut n = 0;
            for tex in packs.into_iter().flat_map(|p| p.textures) {
                self.pooled.insert(tex.name_hash, ());
                if self.materials.contains_key(&tex.name_hash) {
                    continue;
                }
                if let Some(handle) = crate::texfix::upload(backend, &tex) {
                    self.materials
                        .insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(&tex))));
                    n += 1;
                }
            }
            if n > 0 {
                println!("[NFSMW-VITA] pool Y0 uploaded {n} textures");
            }
        }
    }

    /// Uploads the missing hashes GLOBALB.BUN carries.
    fn fill_from_globalb(&mut self, backend: &mut dyn RenderBackend, missing: &std::collections::HashSet<u32>) {
        let still: std::collections::HashSet<u32> = missing
            .iter()
            .filter(|h| !self.materials.contains_key(h))
            .copied()
            .collect();
        if still.is_empty() {
            return;
        }
        let Ok(bytes) = std::fs::read(self.dir.root().join("GLOBAL/GLOBALB.BUN")) else {
            return;
        };
        if let Ok(packs) = blackbox_tpk::read_texture_packs_filtered(&bytes, |h| still.contains(&h)) {
            let mut n = 0;
            for tex in packs.into_iter().flat_map(|p| p.textures) {
                if self.materials.contains_key(&tex.name_hash) {
                    continue;
                }
                if let Some(handle) = crate::texfix::upload(backend, &tex) {
                    self.materials
                        .insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(&tex))));
                    n += 1;
                }
            }
            if n > 0 {
                println!("[NFSMW-VITA] GLOBALB uploaded {n} textures");
            }
        }
    }

    /// The shared section with this stream-file number (X0 is 2400, Y0 is 2500).
    fn section_by_number(&self, number: i16) -> Option<usize> {
        self.index.shared().find(|&t| self.index.sections[t].number == number)
    }

    /// The resident tile count.
    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// Loads up to `BATCH` not-yet-resident tiles within `RADIUS` of the render-space
    /// point (x, y), nearest first. Returns what each new tile contributes; record where
    /// the scene put the block with [`Self::commit`].
    pub fn update(&mut self, backend: &mut dyn RenderBackend, x: f32, y: f32) -> Vec<TileLoad> {
        let mut near: Vec<usize> = self
            .index
            .tiles()
            .filter(|&t| !self.resident.contains_key(&t))
            .filter(|&t| self.in_radius(t, x, y))
            .collect();
        near.sort_by(|&a, &b| {
            let da = self.distance_sq(a, x, y);
            let db = self.distance_sq(b, x, y);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut loads = Vec::new();
        for t in near.into_iter().take(BATCH) {
            if let Some(mut load) = self.load_tile(backend, t) {
                load.tile = t;
                loads.push(load);
            }
        }
        loads
    }

    /// Records where the scene stored tile `t`'s blocks (its instance range in the world
    /// list, its prop-box range), so [`Self::unload_far`] can tell the scene what to drop.
    pub fn commit(&mut self, t: usize, scene_base: usize, prop_base: usize) {
        let Some(tile) = self.resident.get_mut(&t) else { return };
        tile.scene_base = scene_base;
        tile.prop_base = prop_base;
    }

    /// After a tile's blocks were drained out of the scene's lists, every tile placed
    /// after it shifts down by the drained lengths. Each base compares against the
    /// drained block's own base in its own list.
    pub fn shift_bases_after(&mut self, scene_base: usize, scene: usize, prop_base: usize, props: usize) {
        for tile in self.resident.values_mut() {
            if tile.scene_base > scene_base {
                tile.scene_base -= scene;
            }
            if tile.prop_base > prop_base {
                tile.prop_base -= props;
            }
        }
    }

    /// Unloads the farthest resident tile beyond the radius, if there is one — one per
    /// call, so the scene's block bases stay consistent across a drain (they shift by the
    /// removed lengths). The scene drops the tile's collision pack, prop boxes and ground
    /// triangles; the GPU resources go here.
    pub fn unload_far(&mut self, backend: &mut dyn RenderBackend, x: f32, y: f32) -> Option<TileUnload> {
        let mut far: Vec<usize> = self
            .resident
            .keys()
            .copied()
            .filter(|&t| !self.in_radius(t, x, y))
            .collect();
        far.sort_by(|&a, &b| {
            let da = self.distance_sq(a, x, y);
            let db = self.distance_sq(b, x, y);
            db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
        });
        let t = *far.first()?;
        let tile = self.resident.remove(&t)?;
        for handle in &tile.meshes {
            backend.destroy_mesh(*handle);
        }
        for hash in &tile.textures {
            if let Some((handle, _)) = self.materials.remove(hash) {
                backend.destroy_texture(handle);
            }
        }
        Some(TileUnload {
            section: tile.collision_section,
            scene_base: tile.scene_base,
            scene_count: tile.scene_count,
            prop_base: tile.prop_base,
            prop_count: tile.prop_count,
        })
    }

    /// Whether the tile stays loaded for a car at (x, y).
    fn in_radius(&self, t: usize, x: f32, y: f32) -> bool {
        self.distance_sq(t, x, y).sqrt() <= RADIUS + self.index.sections[t].radius
    }

    /// Squared distance from the tile centre to (x, y).
    fn distance_sq(&self, t: usize, x: f32, y: f32) -> f32 {
        let c = self.index.sections[t].center;
        (c[0] - x).powi(2) + (c[1] - y).powi(2)
    }

    /// Loads one tile: its textures, solids, scenery, collision pack and props.
    fn load_tile(&mut self, backend: &mut dyn RenderBackend, t: usize) -> Option<TileLoad> {
        if !self.index.sections[t].is_spatial() {
            return None;
        }
        let mut file = std::fs::File::open(self.dir.root().join(&self.index.stream_file)).ok()?;
        let data = load_section(&mut file, t, &self.index.sections[t]).ok()?;
        // Which hashes the tile's solids name; its own textures upload first.
        let mut wanted = HashMap::new();
        for solid in &data.solids {
            for group in &solid.groups {
                if let Some(hash) = group.diffuse_texture(solid) {
                    wanted.insert(hash, ());
                }
            }
        }
        let mut owned_textures = Vec::new();
        for (i, tex) in data.textures.iter().enumerate() {
            if self.materials.contains_key(&tex.name_hash) {
                continue;
            }
            let pixels = data.decoded.get(i).and_then(Option::as_deref);
            if let Some(handle) = crate::texfix::upload_predecoded(backend, tex, pixels) {
                owned_textures.push(tex.name_hash);
                self.materials
                    .insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(tex))));
            }
        }
        self.fill_missing(backend, &wanted);
        // Upload the tile's own solids, place its scenery through the library.
        let mut instances = Vec::new();
        let mut meshes = Vec::new();
        upload_tile(
            backend,
            &data,
            &self.materials,
            &self.library,
            &mut instances,
            &mut meshes,
        );
        // The tile's collision pack and placed props, for the physics world.
        let mut collision_section = 0u32;
        let mut prop_boxes = Vec::new();
        for pack in &data.collision {
            collision_section = pack.section;
        }
        let rules = &blackbox_scenery::layout::MOST_WANTED.visibility;
        for scenery in &data.scenery {
            for (i, inst) in scenery.instances.iter().enumerate() {
                if scenery.info_of(inst).is_none() {
                    continue;
                }
                if !inst.visible_in(rules.player_view, rules) {
                    continue;
                }
                if !scenery.override_hooks.iter().any(|h| h.instance_index as usize == i) {
                    continue;
                }
                let m = inst.matrix_columns();
                let centre_r = glam::Vec3::new(m[3][0], m[3][1], m[3][2]);
                let half_r = glam::Vec3::new(
                    ((inst.bbox_max[0] - inst.bbox_min[0]) * 0.5).max(0.8),
                    ((inst.bbox_max[1] - inst.bbox_min[1]) * 0.5).max(0.6),
                    ((inst.bbox_max[2] - inst.bbox_min[2]) * 0.5).max(1.0),
                );
                prop_boxes.push(PropBox {
                    centre: glam::Vec3::new(-centre_r.y, centre_r.z, centre_r.x),
                    axes: [
                        glam::Vec3::new(-m[0][1], m[0][2], m[0][0]),
                        glam::Vec3::new(-m[1][1], m[1][2], m[1][0]),
                        glam::Vec3::new(-m[2][1], m[2][2], m[2][0]),
                    ],
                    half: half_r,
                });
            }
        }
        self.resident.insert(
            t,
            Tile {
                meshes,
                textures: owned_textures,
                scene_base: 0,
                scene_count: instances.len(),
                collision_section,
                prop_base: 0,
                prop_count: prop_boxes.len(),
            },
        );
        Some(TileLoad {
            tile: t,
            instances,
            prop_boxes,
            section: collision_section,
        })
    }
}
