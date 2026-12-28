//! Tile streaming: the world loads and unloads around the car as it drives. The shared
//! sections (the X0 mesh library, the Y0 texture pool) stay resident once; the map tiles
//! come and go with the car, in small batches so a frame never hitches.

use std::collections::HashMap;
use std::io::{Read, Seek};

use blackbox_gfx::{BlendMode, Instance, MeshHandle, RenderBackend, Shading, TextureHandle};
use game_install::GameDir;
use nfsmw_data::world::{SectionData, WorldIndex, load_section};

use crate::drive::upload_tile;
use grey::drop_grey_groups;

/// Free VRAM below which an unreferenced stream-bun texture is unloaded with its tile
/// instead of staying for the drive. The pool is 96 MiB; the spawn's textures fill
/// most of it, and the first tile batch after that needs room for its meshes.
const VRAM_LOW: usize = 8 * 1024 * 1024;

/// Tiles one streaming frame of [`TileStream::update`] loads or unloads, so a frame
/// carries the cost of only a few section parses and uploads (the spawn passes more).
/// Per-frame cap on tile loads — the time budget inside `update` is the real limiter;
/// this only guards against a pathological zone list loading dozens of quick tiles.
pub(crate) const BATCH: usize = 6;

mod fill;
mod grey;

/// The streamed world: what is resident and what the tiles brought.
pub struct TileStream {
    pub index: WorldIndex,
    dir: GameDir,
    /// Every resident texture hash: GPU handle and blend mode.
    materials: HashMap<u32, (TextureHandle, BlendMode)>,
    /// Hashes drawing the 4x4 grey stand-in (never found in any source so far).
    grey: std::collections::HashSet<u32>,
    /// The X0 library's meshes (shared by every tile's scenery; they outlive the tiles).
    library: HashMap<u32, MeshHandle>,
    /// The Z0 scenery's instances (the sky domes and the airliner): placed once on the
    /// library meshes, they outlive the tiles like the library itself.
    pub shared_instances: Vec<Instance>,
    /// The resident tiles, keyed by section index.
    resident: HashMap<usize, Tile>,
    /// The global bundles' bytes (GLOBALB.BUN, InGameA.bun), read once. Re-reading them
    /// off the memory card on every tile load was a multi-second hitch on hardware.
    bundle_cache: HashMap<String, std::sync::Arc<Vec<u8>>>,
    /// Hashes resolved out of TRACKS/STREAML2RA.BUN. They stay resident for the whole
    /// drive: the grey stand-ins baked into the meshes redirect to them, so a tile's
    /// unload must not destroy them.
    bought: HashMap<u32, ()>,
    /// Hashes wanted from the stream bun and not yet handed to its reader.
    pending: HashMap<u32, ()>,
    /// Failed upload attempts per stream-bun hash (out of VRAM): see `fill::MAX_RETRIES`.
    retries: HashMap<u32, usize>,
    /// Hashes the bundle's index has no entry for: absent from the stream bun for good.
    /// Without this a permanently missing hash would be ordered again by every tile
    /// that wants it.
    dead: std::collections::HashSet<u32>,
    /// Reference counts: how many resident meshes (the library and the tiles) bake a
    /// hash's handle. A texture dies when the last counter drops — destroying it while
    /// any mesh still points at it leaves that mesh sampling a reused GL id.
    refs: HashMap<u32, usize>,
    /// This frame's streaming work, attributed to a frame-time spike by `take_work`.
    work: (usize, usize, usize),
    /// The background reader of the stream bun, started on the first miss. It indexes
    /// the bundle once, then serves every ordered hash with a direct read; its packs
    /// are drained every frame, so the world colours in while it works.
    bun_worker: Option<BunReader>,
}

/// The background reader of TRACKS/STREAML2RA.BUN: see [`TileStream::bun_worker`].
struct BunReader {
    orders: std::sync::mpsc::Sender<u32>,
    packs: std::sync::mpsc::Receiver<blackbox_tpk::TexturePack>,
    /// Hashes sent to the reader and not yet answered (found or missed).
    outstanding: std::collections::HashSet<u32>,
    /// The hashes the reader answered with a pack, noted before the pack is sent.
    found: std::sync::Arc<std::sync::Mutex<std::collections::HashSet<u32>>>,
    /// The hashes the reader looked up and missed: absent from the bundle.
    missed: std::sync::Arc<std::sync::Mutex<std::collections::HashSet<u32>>>,
    handle: std::thread::JoinHandle<()>,
}

/// One resident tile: its own GPU meshes and texture hashes, its scene contributions.
struct Tile {
    /// The tile's own solid meshes to destroy on unload.
    meshes: Vec<MeshHandle>,
    /// Every texture hash the tile's meshes bake (its own uploads and the shared
    /// ones): one reference each, dropped on unload.
    used: Vec<u32>,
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

/// A dropped stream joins its reader thread: a detached one keeps reading the memory
/// card into a channel nobody drains.
impl Drop for TileStream {
    fn drop(&mut self) {
        if let Some(reader) = self.bun_worker.take() {
            // Dropping both ends ends the reader's loop: `recv` errs on a closed channel.
            drop(reader.orders);
            drop(reader.packs);
            let _ = reader.handle.join();
        }
    }
}

impl TileStream {
    /// Opens the track and reads its shared sections once.
    pub fn open(backend: &mut dyn RenderBackend, dir: &GameDir, track: &str) -> Option<Self> {
        let index = WorldIndex::open(dir, track).ok()?;
        let mut stream = Self {
            index,
            dir: dir.clone(),
            materials: HashMap::new(),
            grey: std::collections::HashSet::new(),
            library: HashMap::new(),
            shared_instances: Vec::new(),
            resident: HashMap::new(),
            bundle_cache: HashMap::new(),
            refs: HashMap::new(),
            bought: HashMap::new(),
            pending: HashMap::new(),
            retries: HashMap::new(),
            dead: std::collections::HashSet::new(),
            work: (0, 0, 0),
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
        // The Y0 pool needs no synchronous index: the background stream-bun walk covers
        // the whole file, the pool section included, so every pool texture arrives the
        // same way as any other one. Walking the 103 MB pool section here only stalled
        // the loader.
        let Ok(mut data) = load_section(&mut file, x0, &self.index.sections[x0]) else { return };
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
        // The library outlives every tile: its hashes carry a permanent reference, so
        // a tile unload never destroys a texture a library mesh draws.
        for &hash in wanted.keys() {
            *self.refs.entry(hash).or_insert(0) += 1;
        }
        for solid in &mut data.solids {
            blackbox_scene::repair_world_uvs(solid, 16.0);
        }
        // A group whose texture only exists as the grey stand-in draws as the grey
        // slab (the dark plates over roads: shadow overlays with no texture file).
        // Dropping the group beats showing the plate — unless the texture is still
        // on its way (the stream bun walk): dropping then would leave a permanent
        // hole, because the later redirect fixes the material but not the meshes.
        for solid in &mut data.solids {
            drop_grey_groups(solid, &self.grey, &self.pending);
        }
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
        crate::log!("[NFSMW-VITA] library: {} of {} solids uploaded", self.library.len(), data.solids.len());

        // Z0 (the sky domes and the airliner): scenery only, always loaded by the
        // original outside the zone lists. Its instances place on the X0 library's
        // meshes (SKYDOME_XENON lives there); without it the sky is the clear colour.
        let Some(z0) = self.section_by_number(2600) else { return };
        let Ok(mut file) = std::fs::File::open(self.dir.root().join(&self.index.stream_file)) else { return };
        let Ok(data) = load_section(&mut file, z0, &self.index.sections[z0]) else { return };
        let empty = HashMap::new();
        let (placed, hidden) = crate::drive::place_scenery(&data, &empty, &self.library, &mut self.shared_instances);
        crate::log!(
            "[NFSMW-VITA] sky: {placed} placed, {hidden} view-hidden of {}",
            data.scenery.iter().map(|s| s.instances.len()).sum::<usize>()
        );
    }

    /// The shared section with this stream-file number (X0 is 2400, Y0 is 2500).
    fn section_by_number(&self, number: i16) -> Option<usize> {
        self.index.shared().find(|&t| self.index.sections[t].number == number)
    }

    /// The resident tile count.
    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// The frame's streaming work (tiles loaded, textures uploaded, bun finds), read
    /// and reset once per frame; a hitch log names its cause.
    pub fn take_work(&mut self) -> (usize, usize, usize) {
        std::mem::take(&mut self.work)
    }

    /// The total texture reference count (a leak shows as endless growth).
    pub fn ref_count(&self) -> usize {
        self.refs.values().sum()
    }

    /// Loads up to `batch` not-yet-resident tiles of the player's zone set, nearest
    /// first. Returns what each new tile contributes; record where the scene put the
    /// block with [`Self::commit`].
    ///
    /// The set is the original's zone rule, not a radius: the drivable section at
    /// (x, y), then its loading section's union of visible lists — the near tiles AND
    /// the far (low-detail) twins that carry the distant city. A radius streams the
    /// near detail only and leaves the vista void (the black map holes).
    ///
    /// Loads the not-yet-resident tiles nearest to (x, y): at most `batch` of them,
    /// and never loading past `deadline` (checked between tiles; the first wanted
    /// tile always loads, so the deadline bounds the frame's hitch, not the work).
    /// On hardware a tile is a card read plus parse and upload on this thread —
    /// several hundred milliseconds — so a fixed tile count either froze the frame
    /// (many tiles) or let the world fall behind a fast drive (one tile). The
    /// deadline fills the frame's spare time instead: quick tiles batch up, slow
    /// ones stand alone.
    pub fn update(
        &mut self,
        backend: &mut dyn RenderBackend,
        x: f32,
        y: f32,
        batch: usize,
        deadline: Option<std::time::Instant>,
    ) -> Vec<TileLoad> {
        let mut near: Vec<usize> =
            self.zone_sections(x, y).into_iter().filter(|&t| !self.resident.contains_key(&t)).collect();
        near.sort_by(|&a, &b| {
            let da = self.distance_sq(a, x, y);
            let db = self.distance_sq(b, x, y);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut loads = Vec::new();
        for t in near.into_iter().take(batch) {
            if let Some(mut load) = self.load_tile(backend, t) {
                load.tile = t;
                loads.push(load);
            }
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                break;
            }
        }
        loads
    }

    /// The zone's spatial sections to keep loaded: the drivable section at (x, y) and
    /// its loading section's union of visible lists, mapped to streaming indices (a
    /// listed number with no index entry skips). With no zone under the point the
    /// resident set stands — nothing to load and nothing to unload.
    fn zone_sections(&self, x: f32, y: f32) -> Vec<usize> {
        let Some(zone) = self.index.visible.drivable_at([x, y]) else {
            return self.resident.keys().copied().collect();
        };
        self.index
            .visible
            .sections_to_load(zone.section)
            .iter()
            .filter_map(|&number| self.index.by_number(number))
            .filter(|&t| self.index.sections[t].is_spatial())
            .collect()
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

    /// Unloads the farthest resident tile the current zone no longer wants, one per
    /// call, so the scene's block bases stay consistent across a drain (they shift by
    /// the removed lengths). A tile just outside the wanted list is usually still on
    /// just outside the wanted list is usually still on screen — the draw cull
    /// reaches well past the streaming radius — so with `pressure` unset a tile only
    /// becomes unloadable once it sits a fixed 250 m past the wanted radius (a
    /// proportional margin never fired: the lists already reach two kilometres, and
    /// the resident set grew until the GL pool gave out). Memory pressure — or a
    /// resident set over the hard cap — unloads anything stale.
    pub fn unload_stale(
        &mut self,
        backend: &mut dyn RenderBackend,
        x: f32,
        y: f32,
        pressure: bool,
    ) -> Option<TileUnload> {
        /// Resident tiles beyond which the hysteresis margin drops: each tile holds
        /// meshes and textures in the GL pool, and the pool has no headroom for an
        /// unbounded drive.
        const MAX_RESIDENT: usize = 90;
        let wanted_list = self.zone_sections(x, y);
        let wanted: std::collections::HashSet<usize> = wanted_list.iter().copied().collect();
        let max_wanted = wanted_list.iter().map(|&t| self.distance_sq(t, x, y)).fold(0.0f32, f32::max).sqrt();
        let pressure = pressure || self.resident.len() > MAX_RESIDENT;
        let keep_sq = if pressure { 0.0 } else { (max_wanted + 250.0) * (max_wanted + 250.0) };
        let mut stale: Vec<usize> = self
            .resident
            .keys()
            .copied()
            .filter(|&t| !wanted.contains(&t) && self.distance_sq(t, x, y) > keep_sq)
            .collect();
        stale.sort_by(|&a, &b| {
            let da = self.distance_sq(a, x, y);
            let db = self.distance_sq(b, x, y);
            db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
        });
        let t = *stale.first()?;
        let tile = self.resident.remove(&t)?;
        for handle in &tile.meshes {
            backend.destroy_mesh(*handle);
        }
        // Stream-bun textures normally stay for the whole drive (the grey stand-ins
        // baked into the meshes redirect to them). Once the VRAM pool runs low, one
        // nothing references goes too: the index re-reads it in a frame when a tile
        // wants it back, against a missing object while the pool is empty.
        let vram_low = unsafe { crate::sys::vglMemFree(0) } < VRAM_LOW;
        for hash in &tile.used {
            let Some(count) = self.refs.get_mut(hash) else {
                continue;
            };
            *count -= 1;
            // Above the line a stream-bun texture stays even unreferenced: a tile
            // coming back would otherwise re-read it off the card.
            if *count > 0 || (self.bought.contains_key(hash) && !vram_low) {
                continue;
            }
            self.refs.remove(hash);
            self.bought.remove(hash);
            // Sanity: a hash a still-resident tile bakes must never die — drawing it
            // after the destroy samples a deleted GL texture (the dark slabs).
            if self.resident.values().any(|t| t.used.contains(hash)) {
                crate::log!("[NFSMW-VITA] BUG destroy {hash:08X} still used by a resident tile");
            }
            if let Some((handle, _)) = self.materials.remove(hash) {
                // Clear any redirect keyed by the dying handle, then free it.
                backend.redirect_texture(handle, None);
                backend.destroy_texture(handle);
            }
        }
        Some(TileUnload {
            sections: tile.collision_sections,
            scene_base: tile.scene_base,
            scene_count: tile.scene_count,
        })
    }

    /// Squared distance from the tile centre to (x, y), for the nearest-first order.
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
        for solid in &mut data.solids {
            blackbox_scene::repair_world_uvs(solid, 16.0);
        }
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
                self.work.1 += 1;
            }
        }
        self.work.0 += 1;
        self.fill_missing(backend, &wanted);
        // Every hash this tile's meshes bake takes a reference; on unload the count
        // drops and the texture dies only with the last one.
        let mut used: Vec<u32> = wanted.keys().copied().collect();
        used.extend(owned_textures.iter().copied());
        used.sort_unstable();
        used.dedup();
        for &hash in &used {
            *self.refs.entry(hash).or_insert(0) += 1;
        }
        // The tile's collision packs go straight to the physics world; a tile may carry
        // several packs, each with its own section number to remove on unload.
        let packs = std::mem::take(&mut data.collision);
        let mut sections: Vec<u32> = packs.iter().map(|p| p.section).collect();
        sections.sort_unstable();
        sections.dedup();
        // Upload the tile's own solids, place its scenery through the library.
        let mut instances = Vec::new();
        let mut meshes = Vec::new();
        for solid in &mut data.solids {
            drop_grey_groups(solid, &self.grey, &self.pending);
        }
        upload_tile(backend, &data, &self.materials, &self.library, &mut instances, &mut meshes);
        self.resident.insert(
            t,
            Tile { meshes, used, scene_base: 0, scene_count: instances.len(), collision_sections: sections.clone() },
        );
        Some(TileLoad { tile: t, instances, packs, sections })
    }
}
