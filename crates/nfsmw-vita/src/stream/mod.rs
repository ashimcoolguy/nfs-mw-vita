//! Tile streaming: the world loads and unloads around the car as it drives. The shared
//! sections (the X0 mesh library, the Y0 texture pool) stay resident once; the map tiles
//! come and go with the car, in small batches so a frame never hitches.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek};

use blackbox_gfx::{BlendMode, Instance, MeshHandle, RenderBackend, Shading, TextureHandle};
use game_install::GameDir;
use nfsmw_data::world::{SectionData, Streamer, StreamerEvent, WorldIndex, load_section, parse_section};

use crate::drive::{PendingScenery, upload_tile};
use bun::BundleSource;
use grey::drop_grey_groups;

/// VRAM below which streaming stands down: `update` loads nothing and `unload_stale`
/// sheds refs-free bun textures until the pool recovers. Loading into a low pool
/// re-buys what an unload just freed (roads are shared by every zone), and the pair
/// chases its tail at the watermark forever (the 15 fps drive). The pool is 96 MiB;
/// the spawn's textures fill most of it, and the first tile batch after that needs
/// room for its meshes.
const VRAM_PRESSURE: usize = 16 * 1024 * 1024;

/// The load radius under VRAM pressure, metres: only tiles this close load while the
/// pool sheds — the road under the wheels stays, the horizon waits for recovery.
/// Unload beyond a larger radius than the load one: hysteresis so a boundary tile
/// cannot churn (unload one frame, reload the next).
const SHED_LOAD: f32 = 300.0;
/// The unload radius under VRAM pressure: sheds faster than the normal hysteresis so
/// the pool recovers in a few frames instead of a few zones.
const SHED_UNLOAD: f32 = 650.0;

/// The frame's single streaming budget, shared by the bun uploads, the library's
/// read/parse/upload steps and the tile loads: the per-stage budgets (12 + 25 + 20 +
/// 30 ms) used to stack into 70 ms frames — the whole frame was streaming, and the
/// drive sat at 12 fps however little was drawn.
pub const STREAM_BUDGET: std::time::Duration = std::time::Duration::from_millis(30);
/// The library read slices per frame step: 64 KiB keeps one card read a short frame
/// even at the slowest card speeds; the budget loop just stops early on fast cards.
const LIB_SLICE: u64 = 64 * 1024;

/// The X0 library's progressive load: read its bytes in slices, parse once, then upload
/// its solids a few per frame within the frame's [`STREAM_BUDGET`], finishing with Z0's sky. The tiles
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
    /// The stream bun held open across loads: every load seeks to its own section.
    /// Reopening per load churns an fd pair per tile — the pattern the Vita3K host
    /// SIGSEGVs on.
    bun: Option<std::fs::File>,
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
    /// The shared sets after the X0 library, Z0's sky first: the PC keeps every
    /// non-spatial section resident, and the tiles' scenery references meshes from
    /// the V sets (city buildings, props). Each loads through the same progressive
    /// read as the library.
    extra_shared: Vec<usize>,
    /// Library solids uploaded so far, for the Frame log's pacing.
    lib_uploaded: usize,
    /// The zone whose section list [`Self::zone_sections`] last built: the lists are
    /// long and the O(n^2) dedup made every rebuild milliseconds, while update and the
    /// four unload calls asked again and again every frame.
    zone_cache: Option<(i16, Vec<usize>)>,
    /// The last point the zone was looked up at: `drivable_at` walks the map's
    /// boundary polygons, so asking again for the same spot (a parked car asks five
    /// times a frame) is pure cost.
    zone_query: Option<(f32, f32, Option<i16>)>,
    /// Per-phase time inside `update`/`unload_stale` (µs): 0 mem, 1 zone(upd),
    /// 2 near, 3 load, 4 zone(unl), 5 scan(unl), 6 destroy(unl).
    pub prof: [u64; 8],
    /// The background section loader: card reads and parses run off the main thread
    /// so a slow tile never stalls a frame.
    loader: Option<Streamer>,
    /// Tiles requested from [`Self::loader`] and not answered yet.
    in_flight: HashSet<usize>,
    /// Parsed tiles delivered by the loader, waiting for their GL upload.
    ready: std::collections::VecDeque<Box<SectionData>>,
    /// Tiles whose `load_section` failed, by attempt count: a tile the card cannot
    /// deliver was retried every frame (up to the batch), burning card reads for
    /// nothing. Three failures mark it failed for good.
    load_retries: HashMap<usize, u8>,
    load_failed: std::collections::HashSet<usize>,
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
            bun: None,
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
            extra_shared: Vec::new(),
            lib_uploaded: 0,
            zone_cache: None,
            zone_query: None,
            prof: [0; 8],
            load_retries: HashMap::new(),
            load_failed: std::collections::HashSet::new(),
            loader: None,
            in_flight: HashSet::new(),
            ready: std::collections::VecDeque::new(),
        };
        // One worker: the card serves reads one at a time anyway, and a second
        // thread would only double the memory a tile in flight holds.
        let stream_path = stream.dir.root().join(&stream.index.stream_file);
        let sections = stream.index.sections.clone();
        let loader = Streamer::spawn(stream_path, sections, 1);
        // The UV repair runs on the worker, not in the frame's upload step.
        loader.set_prepare(Box::new(|data: &mut SectionData| {
            for solid in &mut data.solids {
                blackbox_scene::repair_world_uvs(solid, 16.0);
            }
        }));
        stream.loader = Some(loader);
        stream.start_shared();
        Some(stream)
    }

    /// Starts the shared sections' progressive load: X0 first (the tiles' external
    /// meshes), then every other shared set — Z0's sky leading the V sets (the city
    /// buildings and props the tiles' scenery references; the PC keeps every
    /// non-spatial section resident). Nothing reads off the card here — the first
    /// frame after the spawn must not stall.
    fn start_shared(&mut self) {
        let x0 = self.section_by_number(2400);
        let z0 = self.section_by_number(2600);
        // Every shared set that is neither the X0 library nor a texture pool (the Y
        // sets upload through the stream bun, not here). Z0's sky goes first.
        let mut rest: Vec<usize> = self
            .index
            .sections
            .iter()
            .enumerate()
            .filter(|&(i, s)| !s.is_spatial() && !s.name.starts_with('Y') && Some(i) != x0 && Some(i) != z0)
            .map(|(i, _)| i)
            .collect();
        if let Some(z0) = z0 {
            rest.insert(0, z0);
        }
        self.extra_shared = rest;
        self.shared = match x0 {
            Some(section) => {
                let size = self.index.sections[section].size as usize;
                let Some(file) = self.take_stream() else {
                    return;
                };
                SharedLoad::Read { section, file, buf: Vec::with_capacity(size) }
            }
            None => SharedLoad::Sky,
        };
    }

    /// The stream bun, opened on first use and kept for the streamer's lifetime:
    /// every load seeks to its own section, so one handle serves them all.
    fn stream_handle(&mut self) -> Option<&mut std::fs::File> {
        if self.bun.is_none() {
            self.bun = std::fs::File::open(self.dir.root().join(&self.index.stream_file)).ok();
        }
        self.bun.as_mut()
    }

    /// An owned stream bun handle, for callers that hold the file across frames
    /// (the shared sets' sliced reads); the next [`Self::stream_handle`] reopens.
    fn take_stream(&mut self) -> Option<std::fs::File> {
        self.stream_handle();
        self.bun.take()
    }
    /// Advances the X0 library's progressive load by one frame's budget: sliced reads
    /// off the card, one parse, then a few solids uploaded per frame, ending with Z0's
    /// sky. Tiles that streamed in earlier registered [`PendingScenery`] for meshes not
    /// uploaded yet; every freshly uploaded mesh splices its waiters into the tile's
    /// block in the scene's world list (later blocks shift, as an unload's drain does).
    /// Called once per frame; a no-op once [`SharedLoad::Done`].
    /// Advances the library/shared-set load one step, bounded by the frame's single
    /// streaming `deadline` (shared with the bun uploads and tile loads — the
    /// per-stage budgets stacked into 70 ms frames).
    pub fn poll_shared(
        &mut self,
        backend: &mut dyn RenderBackend,
        world: &mut Vec<Instance>,
        deadline: std::time::Instant,
    ) {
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
                while std::time::Instant::now() < deadline {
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
                        "[NFSMW-VITA] library read: {} KiB ({}) in {} ms",
                        buf.len() >> 10,
                        self.index.sections[section].name,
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
                // The parse is one unsplittable step: past the deadline it waits for
                // the next frame instead of stretching this one.
                if std::time::Instant::now() > deadline {
                    self.shared = SharedLoad::Parse { section, buf };
                    return;
                }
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
                // Past the deadline a skipped call leaves the state intact: running
                // `prepare_and_upload_shared` with no upload time re-prepared the
                // library every frame (126 ms of `next == 0` work, 929 refs re-added
                // per frame — refs ran to 88k and the frame to 5 fps).
                if std::time::Instant::now() > deadline {
                    self.shared = state;
                    return;
                }
                self.shared = state;
                self.prepare_and_upload_shared(backend, world, deadline);
            }
            SharedLoad::Sky => {
                // Z0's sky first, then every other shared set (the V city sets) through
                // the same progressive read as the library, one per Sky entry.
                let Some(&section) = self.extra_shared.first() else {
                    self.shared = SharedLoad::Done;
                    return;
                };
                self.extra_shared.remove(0);
                if Some(section) != self.section_by_number(2600) {
                    let sect = self.index.sections[section].clone();
                    let Some(file) = self.take_stream() else {
                        self.shared = SharedLoad::Sky;
                        return;
                    };
                    crate::log!("[NFSMW-VITA] shared set {} ({} KiB)", sect.name, sect.size >> 10);
                    self.shared = SharedLoad::Read { section, file, buf: Vec::with_capacity(sect.size as usize) };
                    return;
                }
                let started = std::time::Instant::now();
                let Some(mut file) = self.take_stream() else {
                    self.shared = SharedLoad::Sky;
                    return;
                };
                let Ok(data) = load_section(&mut file, section, &self.index.sections[section]) else {
                    self.shared = SharedLoad::Sky;
                    return;
                };
                let empty = HashMap::new();
                let mut dropped = Vec::new();
                let mut sky_placed_keys = HashSet::new();
                let (placed, hidden) = crate::drive::place_scenery(
                    &data,
                    &empty,
                    &self.library,
                    &mut self.shared_instances,
                    &mut dropped,
                    &mut sky_placed_keys,
                );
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
                self.shared = SharedLoad::Sky;
            }
        }
    }

    /// The upload state's body, split out so `self` is not borrowed by the `match`.
    /// Prepares the parsed library (the wanted textures, the UV repair, the grey-group
    /// drop) on its first frame, then uploads solids within the frame's streaming
    /// pending scenery as each mesh lands.
    fn prepare_and_upload_shared(
        &mut self,
        backend: &mut dyn RenderBackend,
        world: &mut Vec<Instance>,
        deadline: std::time::Instant,
    ) {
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
        let started = std::time::Instant::now();
        let mut landed: Vec<(u32, MeshHandle)> = Vec::new();
        // The first solid always attempts, deadline or not: `next` must move off zero,
        // or the next frame's `next == 0` branch re-prepares the whole library.
        let mut attempted = 0usize;
        while next < data.solids.len() && (attempted == 0 || std::time::Instant::now() < deadline) {
            attempted += 1;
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
            let backdrop = solid.name.starts_with("PAN_")
            || solid.name.starts_with("PANORAMA")
            || solid.name.starts_with("SKY")
            // The ocean plane is backdrop: drawn in the panorama pass so it depth-tests
            // against the city panoramas. In the world pass the depth clear put it in
            // front of them, and its fogged far half painted a flat blue band over the
            // harbor skyline (cranes read as standing in water).
            || solid.name.starts_with("TRN_OCEAN_");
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
                while let Some(pos) = tile.pending.iter().position(|p| p.key == key) {
                    let p = tile.pending.remove(pos);
                    insts.push(p.to_instance(mesh));
                    // The instance waited on every LOD key: whichever lands first
                    // places it, and its siblings (the same transform) go with it,
                    // or a later LOD would place it a second time.
                    let transform = p.transform;
                    tile.pending.retain(|q| q.transform != transform);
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
    /// The texture backlog for the Frame log: wanted-but-never-uploaded (pending),
    /// covered by a grey stand-in (grey), and known-absent (dead). A pending set that
    /// stops shrinking while the car stands still means hashes nothing will ever
    /// resolve — their meshes stay hidden, and that is the map's permanent holes.
    pub fn backlog(&self) -> (usize, usize, usize) {
        (self.pending.len(), self.grey.len(), self.dead.len())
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
        // Under a low watermark loads stand down and only unloads run: loading a tile
        // re-buys the bun textures an unload just freed (roads are shared by every
        // zone), and the pair chases its tail at the watermark forever — the 15 fps
        // drive. Below `VRAM_PRESSURE` the resident set sheds refs-free textures
        // until it recovers, then streaming resumes.
        let now_us = || unsafe { crate::sys::sceKernelGetSystemTimeWide() };
        let m0 = now_us();
        let vram_free = crate::sys::mem_free(0);
        let m1 = now_us();
        let zone = self.zone_sections(x, y);
        let mut near: Vec<usize> = zone
            .iter()
            .copied()
            .filter(|&t| !self.resident.contains_key(&t) && !self.load_failed.contains(&t))
            .collect();
        let m2 = now_us();
        // Under VRAM pressure only a short drive loads: the tile under the wheels must
        // always land (physics walks off an unloaded tile), the far ones wait for
        // `unload_stale` to shed refs-free textures and recover the pool. Loading far
        // tiles into a low pool re-buys what an unload just freed (roads are shared by
        // every zone), and the pair chases its tail at the watermark forever.
        if vram_free < VRAM_PRESSURE {
            let shed_sq = SHED_LOAD * SHED_LOAD;
            near.retain(|&t| self.distance_sq(t, x, y) <= shed_sq);
        }
        near.sort_by(|&a, &b| {
            let da = self.distance_sq(a, x, y);
            let db = self.distance_sq(b, x, y);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
        let m3 = now_us();
        // Hand the nearest missing tiles to the background loader: the card read and
        // parse run off this thread (on hardware a single tile read stalled the frame
        // for 50-900 ms while driving fast) while the frame keeps drawing. A small
        // window keeps the worker on the tiles the car is about to reach.
        const MAX_IN_FLIGHT: usize = 4;
        if let Some(loader) = self.loader.take() {
            for &t in &near {
                if self.in_flight.len() >= MAX_IN_FLIGHT {
                    break;
                }
                if self.in_flight.insert(t) {
                    loader.request(t);
                }
            }
            while let Some(event) = loader.poll() {
                match event {
                    StreamerEvent::Loaded(data) => {
                        let t = data.index;
                        self.in_flight.remove(&t);
                        self.ready.push_back(data);
                    }
                    StreamerEvent::Failed { index, error } => {
                        self.in_flight.remove(&index);
                        self.fail_tile(index, &error);
                    }
                    StreamerEvent::Collision { .. } => {}
                }
            }
            self.loader = Some(loader);
        }
        let mut loads = Vec::new();
        while loads.len() < batch {
            let Some(data) = self.ready.front() else {
                break;
            };
            let t = data.index;
            if self.resident.contains_key(&t) || self.load_failed.contains(&t) || !zone.contains(&t) {
                self.ready.pop_front();
                continue;
            }
            // Upload at least one finished tile per frame; more only while the
            // streaming deadline has room.
            if !loads.is_empty() && deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                break;
            }
            let data = *self.ready.pop_front().expect("front checked");
            if let Some(mut load) = self.finish_tile(backend, t, data) {
                load.tile = t;
                loads.push(load);
            }
        }
        let m4 = now_us();
        self.prof[0] += m1 - m0;
        self.prof[1] += m2 - m1;
        self.prof[2] += m3 - m2;
        self.prof[3] += m4 - m3;
        loads
    }

    /// The zone's spatial sections to keep loaded: the drivable section at (x, y) and
    /// its loading section's union of visible lists, mapped to streaming indices (a
    /// listed number with no index entry skips). With no zone under the point the
    /// resident set stands — nothing to load and nothing to unload.
    fn zone_sections(&mut self, x: f32, y: f32) -> Vec<usize> {
        let section = match self.zone_query {
            Some((px, py, section)) if (px - x) * (px - x) + (py - y) * (py - y) <= 0.04 => section,
            _ => {
                let section = self.index.visible.drivable_at([x, y]).map(|z| z.section);
                self.zone_query = Some((x, y, section));
                section
            }
        };
        let Some(section) = section else {
            return self.resident.keys().copied().collect();
        };
        if let Some((cached_zone, sections)) = &self.zone_cache {
            if *cached_zone == section {
                return sections.clone();
            }
        }
        let mut sections: Vec<usize> = self
            .index
            .visible
            .sections_to_load(section)
            .iter()
            .filter_map(|&number| self.index.by_number(number))
            .filter(|&t| self.index.sections[t].is_spatial())
            .collect();
        // The two ocean panoramas (`R89` `TRN_OCEAN_A`, `R88` `TRN_OCEAN_B`) are tiny
        // (21 KB + 9 KB) but the car's zone does not always list both: at the pier `D16`
        // lists only A, whose mesh has a hole over the harbor basin that B fills, so the
        // sea was clear colour there. The original draws B from camera zones that look
        // at it; we draw every resident tile, so keep both oceans loaded always.
        for ocean in [1888i16, 1889] {
            if let Some(t) = self.index.by_number(ocean) {
                if self.index.sections[t].is_spatial() && !sections.contains(&t) {
                    sections.push(t);
                }
            }
        }
        self.zone_cache = Some((section, sections.clone()));
        sections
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
        let now_us = || unsafe { crate::sys::sceKernelGetSystemTimeWide() };
        let a0 = now_us();
        let wanted_list = self.zone_sections(x, y);
        let a1 = now_us();
        let wanted: std::collections::HashSet<usize> = wanted_list.iter().copied().collect();
        let max_wanted = wanted_list.iter().map(|&t| self.distance_sq(t, x, y)).fold(0.0f32, f32::max).sqrt();
        let vram_free = crate::sys::mem_free(0);
        let pressure = pressure || self.resident.len() > MAX_RESIDENT || vram_free < VRAM_PRESSURE;
        let keep_sq = if pressure { SHED_UNLOAD * SHED_UNLOAD } else { (max_wanted + 250.0) * (max_wanted + 250.0) };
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
        let a2 = now_us();
        self.prof[4] += a1 - a0;
        self.prof[5] += a2 - a1;
        let Some(&t) = stale.first() else {
            return None;
        };
        let tile = self.resident.remove(&t)?;
        for handle in &tile.meshes {
            backend.destroy_mesh(*handle);
        }
        // Stream-bun textures normally stay for the whole drive (the grey stand-ins
        // baked into the meshes redirect to them). Once the VRAM pool runs low, one
        // nothing references goes too: the index re-reads it in a frame when a tile
        // wants it back, against a missing object while the pool is empty.
        let vram_low = vram_free < VRAM_PRESSURE;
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
        self.prof[6] += now_us() - a2;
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

    /// Records a failed tile load: three failures leave the tile out for good (a
    /// section the card cannot deliver must not be requested every frame).
    fn fail_tile(&mut self, t: usize, error: &str) {
        let tries = self.load_retries.entry(t).or_insert(0);
        *tries += 1;
        if *tries >= 3 && self.load_failed.insert(t) {
            crate::log!(
                "[NFSMW-VITA] tile {t} ({}) failed to load 3 times, left out: {error}",
                self.index.sections[t].name
            );
        }
    }

    /// Uploads a tile the background loader read and parsed: its textures, solids,
    /// scenery, collision packs and props.
    fn finish_tile(&mut self, backend: &mut dyn RenderBackend, t: usize, mut data: SectionData) -> Option<TileLoad> {
        if !self.index.sections[t].is_spatial() {
            return None;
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
