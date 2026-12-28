//! Tile streaming: the world loads and unloads around the car as it drives. The shared
//! sections (the X0 mesh library, the Y0 texture pool) stay resident once; the map tiles
//! come and go with the car, in small batches so a frame never hitches.

use std::collections::HashMap;
use std::io::{Read, Seek};

use blackbox_gfx::{BlendMode, Instance, MeshHandle, RenderBackend, Shading, TextureHandle};
use game_install::GameDir;
use nfsmw_data::world::{SectionData, WorldIndex, load_section, parse_section};

use crate::drive::{PendingScenery, upload_tile};
use bun::BundleSource;
use grey::drop_grey_groups;

/// Free VRAM below which an unreferenced stream-bun texture is unloaded with its tile
/// instead of staying for the drive. The pool is 96 MiB; the spawn's textures fill
/// most of it, and the first tile batch after that needs room for its meshes.
const VRAM_LOW: usize = 8 * 1024 * 1024;

/// VRAM below which streaming shrinks the resident radius: the GL pool ran to
/// 5 MiB free once — the driver thrashes, and the pool's low-water destruction
/// starts killing textures meshes still sample (the white buildings).
const VRAM_PRESSURE: usize = 16 * 1024 * 1024;

/// The resident radius under VRAM pressure, metres: tiles beyond it unload even
/// though the zone list wants them — the pool cannot hold the whole two-kilometre
/// radius on top of the library. Unload beyond the larger radius, load within the
/// smaller: hysteresis so a boundary tile cannot churn (unload one frame, reload
/// the next).
const UNLOAD_RADIUS: f32 = 950.0;
const LOAD_RADIUS: f32 = 900.0;

/// Time one frame gives to reading the X0 library's bytes off the card. The section is
/// 18.7 MB; sliced reads keep every frame under the budget instead of one 40 s stall.
const LIB_READ_BUDGET: std::time::Duration = std::time::Duration::from_millis(25);
/// Time one frame gives to uploading library solids (one `upload_solid` is ~10 ms of
/// driver time on hardware; 2330 of them were the spawn's 39 s hitch).
const LIB_BUDGET: std::time::Duration = std::time::Duration::from_millis(20);
/// The library read slices per frame step: 64 KiB keeps one card read a short frame
/// even at the slowest card speeds; the budget loop just stops early on fast cards.
const LIB_SLICE: u64 = 64 * 1024;

/// The X0 library's progressive load: read its bytes in slices, parse once, then upload
/// its solids a few per frame with [`LIB_BUDGET`], finishing with Z0's sky. The tiles
/// stream in meanwhile and register [`PendingScenery`] for library meshes not uploaded
/// yet; [`TileStream::poll_shared`] splices those in as their meshes arrive.
enum SharedLoad {
    Read {
        section: usize,
        file: std::fs::File,
        buf: Vec<u8>,
    },
    Parse {
        section: usize,
        buf: Vec<u8>,
    },
    Upload {
        data: Box<SectionData>,
        next: usize,
        uploaded_ms: u128,
        count: usize,
    },
    /// Z0 (the sky domes and the airliner): read, parse and place in one frame — a
    /// section a fraction of the library's size.
    Sky,
    Done,
}

/// Tiles one streaming frame of [`TileStream::update`] loads or unloads, so a frame
/// carries the cost of only a few section parses and uploads (the spawn passes more).
/// Per-frame cap on tile loads — the time budget inside `update` is the real limiter;
/// this only guards against a pathological zone list loading dozens of quick tiles.
pub(crate) const BATCH: usize = 6;

mod bun;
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
    work: (usize, usize, usize, usize),
    /// Stream-bun textures uploaded since the spawn, for the Frame log's pacing.
    bun_uploaded: usize,
    /// The bundles' texture sources, read-priority order (the global bundles first,
    /// the stream bun last): each index is built or restored a few chunks per frame,
    /// then every wanted hash is read with one seek. See [`BundleSource`].
    sources: Vec<BundleSource>,
    /// The X0 library's progressive load, advanced once per frame by
    /// [`TileStream::poll_shared`].
    shared: SharedLoad,
    /// Library solids uploaded so far, for the Frame log's pacing.
    lib_uploaded: usize,
}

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
    /// Scenery instances waiting for a library mesh the progressive X0 load has not
    /// uploaded yet: spliced into this tile's block when the mesh arrives, removed
    /// with the tile if it unloads first.
    pending: Vec<PendingScenery>,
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
    pub fn open(dir: &GameDir, track: &str) -> Option<Self> {
        let index = WorldIndex::open(dir, track).ok()?;
        let mut stream = Self {
            index,
            dir: dir.clone(),
            materials: HashMap::new(),
            grey: std::collections::HashSet::new(),
            library: HashMap::new(),
            shared_instances: Vec::new(),
            resident: HashMap::new(),
            refs: HashMap::new(),
            bought: HashMap::new(),
            pending: HashMap::new(),
            retries: HashMap::new(),
            dead: std::collections::HashSet::new(),
            work: (0, 0, 0, 0),
            bun_uploaded: 0,
            sources: Vec::new(),
            shared: SharedLoad::Done,
            lib_uploaded: 0,
        };
        stream.start_shared();
        Some(stream)
    }

    /// Starts the shared sections' progressive load: X0 first (the tiles' external
    /// meshes), Z0's sky last. Nothing reads off the card here — the first frame after
    /// the spawn must not stall.
    fn start_shared(&mut self) {
        self.shared = match self.section_by_number(2400) {
            Some(section) => {
                let sect = &self.index.sections[section];
                let Ok(file) = std::fs::File::open(self.dir.root().join(&self.index.stream_file)) else {
                    return;
                };
                SharedLoad::Read { section, file, buf: Vec::with_capacity(sect.size as usize) }
            }
            None => SharedLoad::Done,
        };
    }

    /// Advances the X0 library's progressive load by one frame's budget: sliced reads
    /// off the card, one parse, then a few solids uploaded per frame, ending with Z0's
    /// sky. Tiles that streamed in earlier registered [`PendingScenery`] for meshes not
    /// uploaded yet; every freshly uploaded mesh splices its waiters into the tile's
    /// block in the scene's world list (later blocks shift, as an unload's drain does).
    /// Called once per frame; a no-op once [`SharedLoad::Done`].
    pub fn poll_shared(&mut self, backend: &mut dyn RenderBackend, world: &mut Vec<Instance>) {
        let state = std::mem::replace(&mut self.shared, SharedLoad::Done);
        match state {
            SharedLoad::Done => {}
            SharedLoad::Read { section, mut file, mut buf } => {
                let sect = &self.index.sections[section];
                let size = u64::from(sect.size);
                if buf.is_empty() {
                    let _ = file.seek(std::io::SeekFrom::Start(u64::from(sect.file_offset)));
                }
                let before = buf.len() as u64;
                let started = std::time::Instant::now();
                while std::time::Instant::now().duration_since(started) < LIB_READ_BUDGET {
                    let want = size - buf.len() as u64;
                    if want == 0 {
                        break;
                    }
                    if (&mut file).take(want.min(LIB_SLICE)).read_to_end(&mut buf).unwrap_or(0) == 0 {
                        crate::log!("[NFSMW-VITA] library read short at {} of {} bytes", buf.len(), sect.size);
                        self.shared = SharedLoad::Sky;
                        return;
                    }
                }
                if buf.len() as u64 >= size {
                    crate::log!(
                        "[NFSMW-VITA] library read: {} KiB in {} ms",
                        buf.len() >> 10,
                        started.elapsed().as_millis()
                    );
                    self.shared = SharedLoad::Parse { section, buf };
                } else {
                    // The read's pace in the log: one line per 2 MiB boundary crossed.
                    if before >> 21 != buf.len() as u64 >> 21 {
                        crate::log!(
                            "[NFSMW-VITA] library read {}/{} KiB, frame took {} ms",
                            buf.len() >> 10,
                            sect.size >> 10,
                            started.elapsed().as_millis()
                        );
                    }
                    self.shared = SharedLoad::Read { section, file, buf };
                }
            }
            SharedLoad::Parse { section, buf } => {
                let started = std::time::Instant::now();
                let data = match parse_section(section, &buf) {
                    Ok(data) => data,
                    Err(why) => {
                        crate::log!("[NFSMW-VITA] library parse failed: {why}");
                        self.shared = SharedLoad::Sky;
                        return;
                    }
                };
                crate::log!("[NFSMW-VITA] library parse: {} ms", started.elapsed().as_millis());
                self.shared = SharedLoad::Upload { data: Box::new(data), next: 0, uploaded_ms: 0, count: 0 };
            }
            SharedLoad::Upload { .. } => {
                self.shared = state;
                self.prepare_and_upload_shared(backend, world);
            }
            SharedLoad::Sky => {
                let started = std::time::Instant::now();
                let Some(z0) = self.section_by_number(2600) else {
                    self.shared = SharedLoad::Done;
                    return;
                };
                let Ok(mut file) = std::fs::File::open(self.dir.root().join(&self.index.stream_file)) else {
                    self.shared = SharedLoad::Done;
                    return;
                };
                let Ok(data) = load_section(&mut file, z0, &self.index.sections[z0]) else {
                    self.shared = SharedLoad::Done;
                    return;
                };
                let empty = HashMap::new();
                let mut dropped = Vec::new();
                let (placed, hidden) =
                    crate::drive::place_scenery(&data, &empty, &self.library, &mut self.shared_instances, &mut dropped);
                crate::log!(
                    "[NFSMW-VITA] sky: {placed} placed, {hidden} view-hidden of {} in {} ms",
                    data.scenery.iter().map(|s| s.instances.len()).sum::<usize>(),
                    started.elapsed().as_millis()
                );
                // The sky sits at the head of the world list like the old synchronous
                // load placed it; every tile block shifts up to keep its base true.
                let n = self.shared_instances.len();
                if n > 0 {
                    let shared = std::mem::take(&mut self.shared_instances);
                    world.splice(0..0, shared);
                    for tile in self.resident.values_mut() {
                        tile.scene_base += n;
                    }
                }
                self.shared = SharedLoad::Done;
            }
        }
    }

    /// The upload state's body, split out so `self` is not borrowed by the `match`.
    /// Prepares the parsed library (the wanted textures, the UV repair, the grey-group
    /// drop) on its first frame, then uploads solids within [`LIB_BUDGET`], resolving
    /// pending scenery as each mesh lands.
    fn prepare_and_upload_shared(&mut self, backend: &mut dyn RenderBackend, world: &mut Vec<Instance>) {
        let SharedLoad::Upload { mut data, mut next, mut uploaded_ms, mut count } =
            std::mem::replace(&mut self.shared, SharedLoad::Done)
        else {
            return;
        };
        if next == 0 {
            let started = std::time::Instant::now();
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
            // The library outlives every tile: its hashes carry a permanent reference,
            // so a tile unload never destroys a texture a library mesh draws.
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
            crate::log!(
                "[NFSMW-VITA] library prepared: {} solids, {} wanted textures, {} ms",
                data.solids.len(),
                wanted.len(),
                started.elapsed().as_millis()
            );
        }
        let deadline = std::time::Instant::now() + LIB_BUDGET;
        let started = std::time::Instant::now();
        let mut landed: Vec<(u32, MeshHandle)> = Vec::new();
        while next < data.solids.len() && std::time::Instant::now() < deadline {
            let solid = &mut data.solids[next];
            next += 1;
            if !crate::drive::drawn(solid) {
                continue;
            }
            let lookup = |hash: u32| self.materials.get(&hash).copied();
            // Sky solids draw pre-lit: the dome is 19 km across, the distance fog
            // would paint it the clear colour (the black sky). Panoramas are the
            // background layer: they never write depth (the tunnel blob).
            let sky = solid.name.starts_with("SKY");
            let backdrop =
                solid.name.starts_with("PAN_") || solid.name.starts_with("PANORAMA") || solid.name.starts_with("SKY");
            if let Some(mesh) =
                blackbox_scene::upload_solid(backend, solid, &lookup, if sky { Shading::Sky } else { Shading::Lit })
            {
                if sky {
                    static SKY_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !SKY_UP.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        let draws = blackbox_scene::solid_mesh(solid, &lookup, Shading::Sky);
                        crate::log!(
                            "[NFSMW-VITA] sky upload {}: draws={} shadings={:?} tex={:?}",
                            solid.name,
                            draws.len(),
                            draws.iter().map(|d| format!("{:?}", d.shading)).collect::<Vec<_>>(),
                            draws.iter().map(|d| d.texture.map(|t| t.raw())).collect::<Vec<_>>()
                        );
                    }
                }
                backend.set_backdrop(mesh, backdrop);
                self.library.insert(solid.name_hash, mesh);
                landed.push((solid.name_hash, mesh));
            }
        }
        uploaded_ms += started.elapsed().as_millis();
        count += landed.len();
        self.lib_uploaded += landed.len();
        self.work.3 += landed.len();
        if next >= data.solids.len() {
            crate::log!(
                "[NFSMW-VITA] library: {} of {} solids uploaded ({} library meshes) in {} ms",
                self.library.len(),
                data.solids.len(),
                count,
                uploaded_ms
            );
            self.shared = SharedLoad::Sky;
        } else {
            self.shared = SharedLoad::Upload { data, next, uploaded_ms, count };
        }
        // The meshes this frame uploaded pick up their waiting scenery. Each tile's
        // block grows in place (a splice at its end); the later blocks' bases shift by
        // the growth, the same bookkeeping an unload's drain does.
        for (key, mesh) in landed {
            let mut splices: Vec<(usize, Vec<Instance>)> = Vec::new();
            for (t, tile) in self.resident.iter_mut() {
                let mut insts = Vec::new();
                let mut i = 0;
                while i < tile.pending.len() {
                    if tile.pending[i].key == key {
                        let p = tile.pending.remove(i);
                        insts.push(p.to_instance(mesh));
                    } else {
                        i += 1;
                    }
                }
                if !insts.is_empty() {
                    splices.push((*t, insts));
                }
            }
            for (t, insts) in splices {
                let Some(tile) = self.resident.get_mut(&t) else { continue };
                let pos = tile.scene_base + tile.scene_count;
                let n = insts.len();
                tile.scene_count += n;
                world.splice(pos..pos, insts);
                for (k, other) in self.resident.iter_mut() {
                    if *k != t && other.scene_base >= pos {
                        other.scene_base += n;
                    }
                }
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

    /// The frame's streaming work (tiles loaded, textures uploaded, bun finds, library
    /// meshes), read
    /// and reset once per frame; a hitch log names its cause.
    pub fn take_work(&mut self) -> (usize, usize, usize, usize) {
        std::mem::take(&mut self.work)
    }

    /// Library solids uploaded so far: the Frame log tracks the X0 load's pace with it.
    pub fn lib_uploaded(&self) -> usize {
        self.lib_uploaded
    }

    /// Stream-bun textures uploaded since the spawn: the Frame log tracks the world's
    /// colouring pace with it.
    pub fn bun_uploaded(&self) -> usize {
        self.bun_uploaded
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
        // Under VRAM pressure the resident radius shrinks: tiles beyond it were just
        // unloaded, and reloading them here would churn the pool to zero (the driver
        // thrashes, and the low-water destruction kills textures meshes still sample).
        let vram_free = unsafe { crate::sys::vglMemFree(0) };
        if vram_free < VRAM_PRESSURE {
            let load_sq = LOAD_RADIUS * LOAD_RADIUS;
            near.retain(|&t| self.distance_sq(t, x, y) <= load_sq);
        }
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
        let vram_free = unsafe { crate::sys::vglMemFree(0) };
        let pressure = pressure || self.resident.len() > MAX_RESIDENT || vram_free < VRAM_PRESSURE;
        let keep_sq =
            if pressure { UNLOAD_RADIUS * UNLOAD_RADIUS } else { (max_wanted + 250.0) * (max_wanted + 250.0) };
        let mut stale: Vec<usize> = self
            .resident
            .keys()
            .copied()
            .filter(|&t| (!wanted.contains(&t) || vram_free < VRAM_PRESSURE) && self.distance_sq(t, x, y) > keep_sq)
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
        let vram_low = vram_free < VRAM_LOW;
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

    /// Squared distance from (x, y) to the tile's bounding circle (0 inside it), for
    /// the nearest-first order and the pressure radii. Measured to the circle, not
    /// the centre: tile radii run from 38 m to 6.5 km, so the tile being driven on
    /// can have a centre kilometres away — a centre-based radius unloaded the road
    /// from under the car.
    fn distance_sq(&self, t: usize, x: f32, y: f32) -> f32 {
        let d = self.index.sections[t].distance_to(x, y);
        d * d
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
                let blend = blackbox_scene::blend_mode(Some(tex));
                // Meshes baked before this texture resolved carry the grey stand-in's
                // `Opaque`; the redirect repairs their texture but only a stored blend
                // override repairs their blend (a punch-through panorama drawn opaque
                // hangs its transparent holes over the sky as black slabs).
                backend.set_texture_blend(handle, blend);
                owned_textures.push(tex.name_hash);
                self.materials.insert(tex.name_hash, (handle, blend));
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
        let mut pendings = Vec::new();
        upload_tile(backend, &data, &self.materials, &self.library, &mut instances, &mut meshes, &mut pendings);
        self.resident.insert(
            t,
            Tile {
                meshes,
                used,
                scene_base: 0,
                scene_count: instances.len(),
                collision_sections: sections.clone(),
                pending: pendings,
            },
        );
        Some(TileLoad { tile: t, instances, packs, sections })
    }
}
