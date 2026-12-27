//! Resolving a wanted texture hash: the Y0 pool, the global bundles, then the stream
//! bun walked in the background. Split out of `mod.rs` to keep both files small.

use std::collections::HashMap;

use std::io::{Read, Seek};

use blackbox_gfx::{BlendMode, RenderBackend};

use super::{BunWalk, TileStream};

impl TileStream {
    /// Uploads the wanted hashes still missing: the global bundles (cached in memory —
    /// whole-file card reads per tile were the big hitches), then a grey fallback, then
    /// the background stream bun walk, which covers the Y0 pool section as well. Until
    /// the walk resolves a hash, its hidden grey stand-in draws nothing.
    pub(super) fn fill_missing(&mut self, backend: &mut dyn RenderBackend, wanted: &HashMap<u32, ()>) {
        let missing: std::collections::HashSet<u32> =
            wanted.keys().filter(|h| !self.materials.contains_key(h)).copied().collect();
        if missing.is_empty() {
            return;
        }
        self.fill_from_bun(backend, &missing, "GLOBAL/GLOBALB.BUN");
        // InGameA.bun carries five world hashes GLOBALB and the pool lack (the grey
        // objects on the map); the sixth is generated at runtime, no file has it.
        self.fill_from_bun(backend, &missing, "GLOBAL/InGameA.bun");
        // Everything else is looked for in TRACKS/STREAML2RA.BUN (the stream bun: half a
        // gigabyte, the walk costs ~0.4 s) in the background; meanwhile a grey stand-in
        // shows and `poll_bun` redirects it to the real texture once found. Hashes a
        // completed walk proved absent never re-arm it.
        for &hash in missing.iter() {
            if !self.materials.contains_key(&hash) && !self.dead.contains(&hash) {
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
            // Hidden, not dropped: the meshes bake the handle, draw nothing while it is
            // the stand-in, and pop in the moment the walk redirects it to the real
            // texture. A stand-in no source ever resolves stays invisible.
            backend.hide_texture(handle, true);
            self.materials.insert(hash, (handle, BlendMode::Opaque));
            self.work.1 += 1;
            self.grey.insert(hash);
            greyed += 1;
            crate::log!("[NFSMW-VITA]   grey fallback {hash:08X}");
        }
        if greyed > 0 {
            crate::log!("[NFSMW-VITA] {greyed} textures fell back to grey (the grey block on the map)");
        }
    }

    /// Uploads `tex` as the material for `hash`, redirecting any handle the meshes
    /// already baked (a grey stand-in from an earlier pass that found nothing) to the
    /// real texture — replacing the entry alone would strand those meshes on grey.
    fn insert_material(&mut self, backend: &mut dyn RenderBackend, hash: u32, tex: &blackbox_tpk::Texture) -> bool {
        let Some(handle) = crate::texfix::upload(backend, tex) else {
            return false;
        };
        let blend = blackbox_scene::blend_mode(Some(tex));
        // The real texture's alpha behaviour drives the draw even for meshes already
        // baked against the grey stand-in's `Opaque` (shadow decals, cut-out foliage).
        backend.set_texture_blend(handle, blend);
        if let Some((old, _)) = self.materials.get(&hash).copied().filter(|&(old, _)| old != handle) {
            backend.redirect_texture(old, Some(handle));
        }
        self.materials.insert(hash, (handle, blend));
        self.work.1 += 1;
        true
    }

    /// Uploads the missing hashes a global bundle carries (GLOBALB.BUN, InGameA.bun).
    /// The bundle bytes are cached after the first read: re-reading multi-megabyte files
    /// off the memory card on every tile load was a multi-second hitch on hardware.
    fn fill_from_bun(&mut self, backend: &mut dyn RenderBackend, missing: &std::collections::HashSet<u32>, rel: &str) {
        let still: std::collections::HashSet<u32> =
            missing.iter().filter(|h| !self.materials.contains_key(h)).copied().collect();
        if still.is_empty() {
            return;
        }
        let bytes = if let Some(cached) = self.bundle_cache.get(rel) {
            std::sync::Arc::clone(cached)
        } else {
            let Ok(bytes) = std::fs::read(self.dir.root().join(rel)) else {
                return;
            };
            let bytes = std::sync::Arc::new(bytes);
            self.bundle_cache.insert(rel.to_owned(), std::sync::Arc::clone(&bytes));
            bytes
        };
        if let Ok(packs) = blackbox_tpk::read_texture_packs_filtered(&bytes[..], |h| still.contains(&h)) {
            let mut n = 0;
            for tex in packs.into_iter().flat_map(|p| p.textures) {
                if self.insert_material(backend, tex.name_hash, &tex) {
                    n += 1;
                }
            }
            if n > 0 {
                crate::log!("[NFSMW-VITA] {rel} uploaded {n} textures");
            }
        }
    }

    /// Starts the background walk of TRACKS/STREAML2RA.BUN for the pending hashes. The
    /// walk streams the file with seeks and reads only the wanted images' byte ranges,
    /// so it needs no slice of the half-gigabyte file in the Vita's budget. Every pack
    /// it reads goes down the channel at once: on the memory card the walk takes
    /// seconds, and the world colours in as it goes instead of when it ends.
    fn spawn_bun_walk(&mut self) {
        let wanted: std::collections::HashSet<u32> = self.pending.keys().copied().collect();
        let path = self.dir.root().join("TRACKS/STREAML2RA.BUN");
        let search = wanted.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        // Filled by the worker as packs are read, not as they are uploaded: a texture
        // the walk found is not a miss even if its stand-in was unloaded meanwhile.
        let found = std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
        let found_worker = std::sync::Arc::clone(&found);
        let handle = std::thread::spawn(move || {
            crate::log!("[NFSMW-VITA] bun walk: scanning STREAML2RA.BUN for {} hashes", search.len());
            let started = std::time::Instant::now();
            let Ok(mut file) = std::fs::File::open(path) else {
                crate::log!("[NFSMW-VITA] bun walk: STREAML2RA.BUN failed to open");
                return;
            };
            // Top level only: every pack in the stream bun is a top-level chunk, and the
            // nested containers hold the world's geometry — 265 MiB the texture walk
            // would read off the memory card for nothing.
            let (tx_done, mut packs, mut textures) = (tx, 0usize, 0usize);
            // Set once the receiver is gone: the keep filter then rejects everything, so
            // the walk reads no more pixels and ends at the next pack.
            let stop = std::sync::Arc::new(std::sync::Mutex::new(false));
            let walked = blackbox_tpk::walk_texture_packs_ranged(
                &mut file,
                |h| !*stop.lock().unwrap() && search.contains(&h),
                false,
                |pack| {
                    textures += pack.textures.len();
                    packs += 1;
                    found_worker.lock().unwrap().extend(pack.textures.iter().map(|t| t.name_hash));
                    // The receiver is gone (the stream was dropped): stop reading the card.
                    if tx_done.send(pack).is_err() {
                        *stop.lock().unwrap() = true;
                    }
                },
            );
            if let Err(why) = walked {
                crate::log!("[NFSMW-VITA] bun walk failed after {} ms: {why}", started.elapsed().as_millis());
                return;
            }
            let ms = started.elapsed().as_millis();
            crate::log!("[NFSMW-VITA] bun walk: {textures} textures in {packs} packs in {ms} ms");
        });
        self.bun_worker = Some(BunWalk { wanted, rx, found, handle });
    }

    /// Drains the stream-bun walk's channel: uploads every pack found since the last
    /// frame and redirects the grey stand-ins to the real textures (the meshes keep
    /// their baked handles, the backend draws through [`RenderBackend::redirect_texture`]).
    /// Once the walk finishes, its misses are retired and a new walk starts while
    /// pending hashes remain, so a drive never waits on a tile load for its textures.
    /// Called once per frame.
    pub fn poll_bun(&mut self, backend: &mut dyn RenderBackend) {
        if self.bun_worker.is_none() && !self.pending.is_empty() {
            self.spawn_bun_walk();
        }
        let mut uploaded = 0usize;
        while self.upload_ready_packs(backend, &mut uploaded) {}
        let Some(walk) = self.bun_worker.as_ref() else {
            return;
        };
        // The walk still running: the rest of its packs arrive in later frames.
        if !walk.handle.is_finished() {
            return;
        }
        let Some(walk) = self.bun_worker.take() else {
            return;
        };
        let found = walk.found.lock().unwrap().clone();
        let wanted = walk.wanted;
        self.pending.retain(|h, ()| !wanted.contains(h));
        // A miss from a walk that read the whole file means the hash is nowhere in the
        // bun: retire it so later tiles drop the group instead of re-walking forever.
        for h in wanted.iter() {
            if !found.contains(h) {
                self.dead.insert(*h);
            }
        }
        crate::log!("[NFSMW-VITA] bun walk collected: {} found, {} retired", found.len(), wanted.len() - found.len());
    }

    /// Uploads at most one pack waiting in the walk's channel. `false` when none was.
    fn upload_ready_packs(&mut self, backend: &mut dyn RenderBackend, uploaded: &mut usize) -> bool {
        let Some(walk) = self.bun_worker.as_ref() else {
            return false;
        };
        let Ok(pack) = walk.rx.try_recv() else {
            return false;
        };
        for tex in pack.textures {
            // The tile that owned the grey stand-in may have unloaded it meanwhile; a
            // texture nothing references is not worth uploading.
            let Some((old, _)) = self.materials.get(&tex.name_hash).copied() else {
                continue;
            };
            let Some(handle) = crate::texfix::upload(backend, &tex) else {
                continue;
            };
            let blend = blackbox_scene::blend_mode(Some(&tex));
            // The real texture's alpha behaviour drives the draw even for meshes baked
            // against the grey stand-in's `Opaque` (cut-out foliage), as insert_material.
            backend.set_texture_blend(handle, blend);
            backend.redirect_texture(old, Some(handle));
            self.materials.insert(tex.name_hash, (handle, blend));
            self.bought.insert(tex.name_hash, ());
            self.work.2 += 1;
            self.grey.remove(&tex.name_hash);
            *uploaded += 1;
        }
        true
    }
}
