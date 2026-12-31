//! Resolving a wanted texture hash: a grey stand-in first, then the bundles' indexes
//! through the frame budget. Split out of `mod.rs` to keep both files small.

use std::collections::HashMap;

use blackbox_gfx::{BlendMode, RenderBackend};

use super::{BundleSource, TileStream};

/// The bundles a wanted hash is read from, read-priority order: the global bundles
/// (small, they hold the Y0 pool and the world hashes) before the stream bundle, which
/// covers everything the tiles ask for while driving.
const SOURCES: [&str; 5] = [
    "GLOBAL/GLOBALB.BUN",
    "GLOBAL/InGameA.bun",
    "TRACKS/STREAML2RA.BUN",
    // The extra pools go last: they only cover hashes the three above do not have.
    // Ahead of them they shadow the proper variants (the car glass went grey — a
    // different texture under the same hash won the priority race).
    "GLOBAL/GLOBALA.BUN",
    "GLOBAL/InGameB.bun",
];

/// Where the bundles' index caches live, beside the log.
const CACHE_DIR: &str = "ux0:data/nfsmw";

/// Time one frame gives to streaming: reading textures by hash, uploading them. The
/// spawn's ~1000 textures go through hundreds of frames this way instead of one 40 s
/// frame.
const UPLOAD_BUDGET: std::time::Duration = std::time::Duration::from_millis(12);

/// The budget while a large burst waits (the spawn's grey map): the car stands still
/// then, and colouring at the normal pace reads as broken. Doubled here, back to
/// normal once the burst is served.
const BURST_BUDGET: std::time::Duration = std::time::Duration::from_millis(24);

/// Pending hashes above which the burst budget applies.
const BURST: usize = 64;

/// Time one frame gives to the index walks, before the uploads take the rest.
const WALK_BUDGET: std::time::Duration = std::time::Duration::from_millis(5);

/// Upload attempts a texture gets before it is left grey. Each failed one costs a
/// card read, so the cap keeps a texture that does not fit from re-reading the bundle
/// every frame.
const MAX_RETRIES: usize = 8;

impl TileStream {
    /// Records the wanted hashes still missing and covers them with grey stand-ins:
    /// hidden textures the meshes bake, which [`poll_bun`](Self::poll_bun) redirects
    /// to the real thing once a bundle's index yields it. No bundle is read here — a
    /// whole-file card read in a tile frame was the spawn's 40 s hitch.
    pub(super) fn fill_missing(&mut self, backend: &mut dyn RenderBackend, wanted: &HashMap<u32, ()>) {
        let missing: std::collections::HashSet<u32> =
            wanted.keys().filter(|h| !self.materials.contains_key(h) && !self.dead.contains(h)).copied().collect();
        if missing.is_empty() {
            return;
        }
        for &hash in missing.iter() {
            self.pending.insert(hash, ());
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
            // Hidden, not dropped: the meshes bake the handle, draw nothing while it is
            // the stand-in, and pop in the moment the walk redirects it to the real
            // texture. A stand-in no source ever resolves stays invisible.
            backend.hide_texture(handle, true);
            self.materials.insert(hash, (handle, BlendMode::Opaque));
            self.work.1 += 1;
            self.grey.insert(hash);
            greyed += 1;
        }
        if greyed > 0 {
            crate::log!("[NFSMW-VITA] {greyed} textures fell back to grey (the grey block on the map)");
        }
    }

    /// Gives the frame's budget to streaming: first one index walk (the small global
    /// bundles finish before the stream bun's long one), then the pending textures —
    /// each read by hash with one seek and uploaded, its grey stand-in redirected to
    /// it (the meshes keep their baked handles, the backend draws through
    /// [`RenderBackend::redirect_texture`]). Hashes whose packs are indexed already
    /// upload while the walks continue, so the world colours in during them; a hash
    /// no complete index holds is retired for good. Called once per frame.
    pub fn poll_bun(&mut self, backend: &mut dyn RenderBackend) {
        if self.sources.len() < SOURCES.len() && !self.pending.is_empty() {
            self.open_sources();
        }
        if self.sources.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        for source in self.sources.iter_mut() {
            if source.index_ready() {
                continue;
            }
            let _ = source.advance_index(now + WALK_BUDGET);
            break;
        }
        let deadline = now + if self.pending.len() > BURST { BURST_BUDGET } else { UPLOAD_BUDGET };
        let mut uploaded = 0usize;
        while std::time::Instant::now() < deadline && self.upload_next(backend, &mut uploaded) {}
        // Hashes every finished index lacks: nothing will ever bring them.
        if self.sources.len() < SOURCES.len() || self.sources.iter().any(|s| !s.index_ready()) {
            return;
        }
        let missed: Vec<u32> =
            self.pending.keys().copied().filter(|h| self.sources.iter().all(|s| s.missed(*h))).collect();
        if missed.is_empty() {
            return;
        }
        for &hash in &missed {
            self.pending.remove(&hash);
            self.dead.insert(hash);
        }
        crate::log!("[NFSMW-VITA] bun: {} hashes not in any bundle, retired", missed.len());
    }

    /// Opens the bundles' sources: cached indexes restore at once, walks start here.
    /// Re-run every frame until all three exist, so a transient open failure retries.
    fn open_sources(&mut self) {
        for rel in SOURCES {
            if self.sources.iter().any(|s| s.is(rel)) {
                continue;
            }
            if let Some(source) = BundleSource::open(rel, self.dir.root(), std::path::Path::new(CACHE_DIR)) {
                self.sources.push(source);
            }
        }
    }

    /// Reads and uploads the next pending texture whose pack an index holds already: a
    /// hash whose pack is not indexed yet is skipped, not waited on, so a walk never
    /// blocks the queue. The sources go in read-priority order. `false` when none is
    /// left or a retry is due next frame.
    fn upload_next(&mut self, backend: &mut dyn RenderBackend, uploaded: &mut usize) -> bool {
        let mut pick: Option<(usize, u32)> = None;
        for (i, source) in self.sources.iter().enumerate() {
            if !source.index_ready() {
                continue;
            }
            if let Some(&hash) = self.pending.keys().find(|h| source.contains(**h)) {
                pick = Some((i, hash));
                break;
            }
        }
        let Some((i, hash)) = pick else {
            return false;
        };
        let Some(tex) = self.sources[i].read(hash) else {
            // The index holds the hash but the read failed (a card read error): retry
            // within the cap, then leave it grey for good.
            let tries = self.retries.entry(hash).or_insert(0);
            *tries += 1;
            if *tries >= MAX_RETRIES {
                crate::log!("[NFSMW-VITA] bun: {hash:08X} read failed {MAX_RETRIES} times, giving up");
                self.pending.remove(&hash);
                self.dead.insert(hash);
                return true;
            }
            return false;
        };
        self.pending.remove(&hash);
        // The tile that owned the grey stand-in may have unloaded it meanwhile; a
        // texture nothing references is not worth uploading.
        let Some((old, _)) = self.materials.get(&hash).copied() else { return true };
        let Some(handle) = crate::texfix::upload(backend, &tex) else {
            // Out of VRAM for now: the next frame tries again, until the retry cap
            // gives up on it.
            let tries = self.retries.entry(hash).or_default();
            *tries += 1;
            if *tries == 1 {
                let dec0 = blackbox_tpk::decode_mip_rgba8(&tex, 0).map_or(0, |d| d.len());
                crate::log!(
                    "[NFSMW-VITA] bun: {hash:08X} {} {}x{} {:?} alpha={:?} mips={} data={} dec0={} first upload failed",
                    tex.name, tex.width, tex.height, tex.format, tex.alpha_usage, tex.mip_levels, tex.data.len(), dec0
                );
            }
            if *tries >= MAX_RETRIES {
                crate::log!("[NFSMW-VITA] bun: {hash:08X} upload failed {MAX_RETRIES} times, giving up");
                self.dead.insert(hash);
                return false;
            }
            self.pending.insert(hash, ());
            return false;
        };
        self.retries.remove(&hash);
        let blend = blackbox_scene::blend_mode(Some(&tex));
        // The real texture's alpha behaviour drives the draw even for meshes baked
        // against the grey stand-in's `Opaque` (cut-out foliage).
        backend.set_texture_blend(handle, blend);
        backend.redirect_texture(old, Some(handle));
        self.materials.insert(hash, (handle, blend));
        self.bought.insert(hash, ());
        self.work.2 += 1;
        self.bun_uploaded += 1;
        self.grey.remove(&hash);
        *uploaded += 1;
        true
    }
}
