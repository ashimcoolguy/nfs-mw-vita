//! Tile streaming: the world loads and unloads around the car as it drives. The shared
//! sections (the X0 mesh library, the Y0 texture pool) stay resident once; the map tiles
//! come and go with the car, in small batches so a frame never hitches.

use std::collections::HashMap;
use std::io::{Read, Seek};

use blackbox_gfx::{BlendMode, Instance, MeshHandle, RenderBackend, Shading, TextureHandle};
use game_install::GameDir;
use nfsmw_data::world::{SectionData, WorldIndex, load_section};

use crate::drive::upload_tile;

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
    /// Hashes resolved out of TRACKS/STREAML2RA.BUN. They stay resident for the whole
    /// drive: the grey stand-ins baked into the meshes redirect to them, so a tile's
    /// unload must not destroy them.
    bought: HashMap<u32, ()>,
    /// Hashes the stream bun walk has not covered yet.
    pending: HashMap<u32, ()>,
    /// The running background walk of the stream bun: the hash snapshot it searches
    /// for, and its handle. Walks take ~0.4 s and new misses pile up meanwhile — only
    /// the snapshot's hashes are resolved on collect, the rest keep waiting.
    bun_worker: Option<(std::collections::HashSet<u32>, std::thread::JoinHandle<Vec<blackbox_tpk::Texture>>)>,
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
    /// The collision packs' section numbers (a tile may carry several), for `remove`.
    collision_sections: Vec<u32>,
}

/// The scene-side result of loading one tile.
pub struct TileLoad {
    /// The streaming section index the tile came from (the `commit` key).
    pub tile: usize,
    pub instances: Vec<Instance>,
    /// The tile's collision packs, to insert into the physics world (already parsed —
    /// no second read of the section).
    pub packs: Vec<blackbox_collision::CollisionPack>,
    /// The packs' section numbers (deduped), for `remove` on unload.
    pub sections: Vec<u32>,
}

/// The scene-side effect of unloading one tile.
pub struct TileUnload {
    /// The collision packs' section numbers to drop.
    pub sections: Vec<u32>,
    /// The instance block to drop from the scene's world list.
    pub scene_base: usize,
    pub scene_count: usize,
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
            bought: HashMap::new(),
            pending: HashMap::new(),
            bun_worker: None,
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
            if !crate::drive::drawn(solid) {
                continue;
            }
            for group in &solid.groups {
                if let Some(hash) = group.diffuse_texture(solid) {
                    wanted.insert(hash, ());
                }
            }
        }
        self.fill_missing(backend, &wanted);
        let lookup = |hash: u32| self.materials.get(&hash).copied();
        for solid in &data.solids {
            if !crate::drive::drawn(solid) {
                continue;
            }
            crate::drive::log_giant_solid(solid);
            if let Some(mesh) = blackbox_scene::upload_solid(backend, solid, &lookup, Shading::Lit) {
                self.library.insert(solid.name_hash, mesh);
            }
        }
        println!("[NFSMW-VITA] library: {} of {} solids uploaded", self.library.len(), data.solids.len());
    }

    /// Uploads the wanted hashes still missing: the Y0 pool (filtered), GLOBALB.BUN, then
    /// a neutral grey fallback so shapes stay readable.
    fn fill_missing(&mut self, backend: &mut dyn RenderBackend, wanted: &HashMap<u32, ()>) {
        let missing: std::collections::HashSet<u32> =
            wanted.keys().filter(|h| !self.materials.contains_key(h)).copied().collect();
        if missing.is_empty() {
            return;
        }
        self.fill_from_pool(backend, &missing);
        self.fill_from_bun(backend, &missing, "GLOBAL/GLOBALB.BUN");
        // InGameA.bun carries five world hashes GLOBALB and the pool lack (the grey
        // objects on the map); the sixth is generated at runtime, no file has it.
        self.fill_from_bun(backend, &missing, "GLOBAL/InGameA.bun");
        // Everything else is looked for in TRACKS/STREAML2RA.BUN (the stream bun: half a
        // gigabyte, the walk costs ~0.4 s) in the background; meanwhile a grey stand-in
        // shows and `poll_bun` redirects it to the real texture once found.
        for &hash in missing.iter() {
            if !self.materials.contains_key(&hash) {
                self.pending.insert(hash, ());
            }
        }
        if self.bun_worker.is_none() && !self.pending.is_empty() {
            self.spawn_bun_walk();
        }
        let grey = [0x50u8; 4 * 4 * 4];
        let mut greyed = 0usize;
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
            greyed += 1;
            println!("[NFSMW-VITA]   grey fallback {hash:08X}");
        }
        if greyed > 0 {
            println!("[NFSMW-VITA] {greyed} textures fell back to grey (the grey block on the map)");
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
        if let Ok(packs) = blackbox_tpk::read_texture_packs_ranged(&mut scoped, |h| missing.contains(&h)) {
            let mut n = 0;
            for tex in packs.into_iter().flat_map(|p| p.textures) {
                self.pooled.insert(tex.name_hash, ());
                if self.materials.contains_key(&tex.name_hash) {
                    continue;
                }
                if let Some(handle) = crate::texfix::upload(backend, &tex) {
                    self.materials.insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(&tex))));
                    n += 1;
                }
            }
            if n > 0 {
                println!("[NFSMW-VITA] pool Y0 uploaded {n} textures");
            }
        }
    }

    /// Uploads the missing hashes a global bundle carries (GLOBALB.BUN, InGameA.bun).
    fn fill_from_bun(&mut self, backend: &mut dyn RenderBackend, missing: &std::collections::HashSet<u32>, rel: &str) {
        let still: std::collections::HashSet<u32> =
            missing.iter().filter(|h| !self.materials.contains_key(h)).copied().collect();
        if still.is_empty() {
            return;
        }
        let Ok(bytes) = std::fs::read(self.dir.root().join(rel)) else {
            return;
        };
        if let Ok(packs) = blackbox_tpk::read_texture_packs_filtered(&bytes, |h| still.contains(&h)) {
            let mut n = 0;
            for tex in packs.into_iter().flat_map(|p| p.textures) {
                if self.materials.contains_key(&tex.name_hash) {
                    continue;
                }
                if let Some(handle) = crate::texfix::upload(backend, &tex) {
                    self.materials.insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(&tex))));
                    n += 1;
                }
            }
            if n > 0 {
                println!("[NFSMW-VITA] {rel} uploaded {n} textures");
            }
        }
    }

    /// Starts the background walk of TRACKS/STREAML2RA.BUN for the pending hashes. The
    /// walk streams the file with seeks and reads only the wanted images' byte ranges,
    /// so it needs no slice of the half-gigabyte file in the Vita's budget.
    fn spawn_bun_walk(&mut self) {
        let wanted: std::collections::HashSet<u32> = self.pending.keys().copied().collect();
        let path = self.dir.root().join("TRACKS/STREAML2RA.BUN");
        let search = wanted.clone();
        let worker = std::thread::spawn(move || {
            let Ok(mut file) = std::fs::File::open(path) else {
                return Vec::new();
            };
            let Ok(packs) = blackbox_tpk::read_texture_packs_ranged(&mut file, |h| search.contains(&h)) else {
                return Vec::new();
            };
            packs.into_iter().flat_map(|p| p.textures).collect()
        });
        self.bun_worker = Some((wanted, worker));
    }

    /// Collects a finished stream-bun walk: uploads what it found and redirects the grey
    /// stand-ins to the real textures (the meshes keep their baked handles, the backend
    /// draws through [`RenderBackend::redirect_texture`]). Re-arms itself while pending
    /// hashes remain, so a drive never waits on a tile load for its textures. Called
    /// once per frame.
    pub fn poll_bun(&mut self, backend: &mut dyn RenderBackend) {
        if self.bun_worker.is_none() && !self.pending.is_empty() {
            self.spawn_bun_walk();
        }
        if !self.bun_worker.as_ref().is_some_and(|(_, w)| w.is_finished()) {
            return;
        }
        let Some((wanted, worker)) = self.bun_worker.take() else {
            return;
        };
        let Ok(found) = worker.join() else {
            self.pending.retain(|h, ()| !wanted.contains(h));
            return;
        };
        let mut uploaded = 0usize;
        for tex in found {
            // The tile that owned the grey stand-in may have unloaded it meanwhile; a
            // texture nothing references is not worth uploading.
            let Some((old, _)) = self.materials.get(&tex.name_hash).copied() else {
                continue;
            };
            let Some(handle) = crate::texfix::upload(backend, &tex) else {
                continue;
            };
            backend.redirect_texture(old, Some(handle));
            self.materials.insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(&tex))));
            self.bought.insert(tex.name_hash, ());
            uploaded += 1;
        }
        // Only the walked snapshot resolves: misses are final (the bun has no such
        // hash), hashes queued during the walk keep waiting for the next one.
        self.pending.retain(|h, ()| !wanted.contains(h));
        if uploaded > 0 {
            println!("[NFSMW-VITA] stream bun redirected {uploaded} textures");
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

    /// Records where the scene stored tile `t`'s block (its instance range in the world
    /// list), so [`Self::unload_far`] can tell the scene what to drop.
    pub fn commit(&mut self, t: usize, scene_base: usize) {
        let Some(tile) = self.resident.get_mut(&t) else { return };
        tile.scene_base = scene_base;
    }

    /// After a tile's blocks were drained out of the scene's lists, every tile placed
    /// after it shifts down by the drained lengths (each base compares against the
    /// drained block's own base in its own list).
    pub fn shift_bases_after(&mut self, scene_base: usize, scene: usize) {
        for tile in self.resident.values_mut() {
            if tile.scene_base > scene_base {
                tile.scene_base -= scene;
            }
        }
    }

    /// Unloads the farthest resident tile beyond the radius, if there is one — one per
    /// call, so the scene's block bases stay consistent across a drain (they shift by the
    /// removed lengths). The scene drops the tile's collision packs and ground
    /// triangles; the GPU resources go here.
    pub fn unload_far(&mut self, backend: &mut dyn RenderBackend, x: f32, y: f32) -> Option<TileUnload> {
        let mut far: Vec<usize> = self.resident.keys().copied().filter(|&t| !self.in_radius(t, x, y)).collect();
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
            // A stream-bun texture stays: other tiles' meshes redirect their grey
            // stand-ins to it, destroying it would leave them on a dead handle.
            if self.bought.contains_key(hash) {
                continue;
            }
            if let Some((handle, _)) = self.materials.remove(hash) {
                backend.destroy_texture(handle);
            }
        }
        Some(TileUnload {
            sections: tile.collision_sections,
            scene_base: tile.scene_base,
            scene_count: tile.scene_count,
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

    /// Loads one tile: its textures, solids, scenery, collision packs and props.
    fn load_tile(&mut self, backend: &mut dyn RenderBackend, t: usize) -> Option<TileLoad> {
        if !self.index.sections[t].is_spatial() {
            return None;
        }
        let mut file = std::fs::File::open(self.dir.root().join(&self.index.stream_file)).ok()?;
        let mut data = load_section(&mut file, t, &self.index.sections[t]).ok()?;
        // Which hashes the tile's solids name; its own textures upload first.
        let mut wanted = HashMap::new();
        for solid in &data.solids {
            if !crate::drive::drawn(solid) {
                continue;
            }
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
                self.materials.insert(tex.name_hash, (handle, blackbox_scene::blend_mode(Some(tex))));
            }
        }
        self.fill_missing(backend, &wanted);
        // The tile's collision packs go straight to the physics world; a tile may carry
        // several packs, each with its own section number to remove on unload.
        let packs = std::mem::take(&mut data.collision);
        let mut sections: Vec<u32> = packs.iter().map(|p| p.section).collect();
        sections.sort_unstable();
        sections.dedup();
        // Upload the tile's own solids, place its scenery through the library.
        let mut instances = Vec::new();
        let mut meshes = Vec::new();
        upload_tile(backend, &data, &self.materials, &self.library, &mut instances, &mut meshes);
        self.resident.insert(
            t,
            Tile {
                meshes,
                textures: owned_textures,
                scene_base: 0,
                scene_count: instances.len(),
                collision_sections: sections.clone(),
            },
        );
        Some(TileLoad { tile: t, instances, packs, sections })
    }
}
