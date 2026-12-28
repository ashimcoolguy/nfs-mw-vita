//! Resolving a wanted texture hash: the Y0 pool, the global bundles, then the stream
//! bun walked in the background. Split out of `mod.rs` to keep both files small.

use std::collections::HashMap;

use std::io::{Read, Seek};

use blackbox_gfx::{BlendMode, RenderBackend};

use super::{BunReader, TileStream};

/// Time one frame gives to uploading the stream bun's packs. The spawn's 900 textures
/// upload in about 40 frames this way instead of one 53 s frame; the world colours in
/// within a second or two of driving.
const UPLOAD_BUDGET: std::time::Duration = std::time::Duration::from_millis(12);

/// Hashes the frame loop may have ordered from the reader at once: the pixels of each
/// wait in the heap until a frame uploads them.
const MAX_IN_FLIGHT: usize = 48;

/// Upload attempts a stream-bun texture gets before it is left grey. Each failed one
/// costs a card read, so the cap keeps a texture that does not fit from re-reading
/// the bundle every frame.
const MAX_RETRIES: usize = 8;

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
        // Everything else is ordered from TRACKS/STREAML2RA.BUN (the stream bun: half a
        // gigabyte, read by its index in the background); meanwhile a grey stand-in
        // shows and `poll_bun` redirects it to the real texture once found. Hashes the
        // index proved absent never re-order.
        for &hash in missing.iter() {
            if !self.materials.contains_key(&hash) && !self.dead.contains(&hash) {
                self.pending.insert(hash, ());
            }
        }
        if self.bun_worker.is_none() && !self.pending.is_empty() {
            self.spawn_bun_reader();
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

    /// Starts the background reader of TRACKS/STREAML2RA.BUN, which indexes the bundle
    /// once and then reads every ordered hash with a single seek. The walk-based reader
    /// re-scanned the whole file for each batch of new hashes — 10–20 s on the memory
    /// card per tile. The orders and the packs travel over channels; the frame loop
    /// only ever polls.
    fn spawn_bun_reader(&mut self) {
        let path = self.dir.root().join("TRACKS/STREAML2RA.BUN");
        let (order_tx, order_rx) = std::sync::mpsc::channel::<u32>();
        let (pack_tx, pack_rx) = std::sync::mpsc::channel::<blackbox_tpk::TexturePack>();
        let found = std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
        let found_reader = std::sync::Arc::clone(&found);
        let missed = std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
        let missed_reader = std::sync::Arc::clone(&missed);
        let handle = std::thread::spawn(move || {
            let Ok(mut file) = std::fs::File::open(&path) else {
                crate::log!("[NFSMW-VITA] bun index: STREAML2RA.BUN failed to open");
                return;
            };
            // Top level only: every pack in the stream bun is a top-level chunk, and the
            // nested containers hold the world's geometry — 265 MiB the index would read
            // off the memory card for nothing.
            let started = std::time::Instant::now();
            let index = match blackbox_tpk::TextureIndex::build(&mut file, false) {
                Ok(index) => index,
                Err(why) => {
                    crate::log!("[NFSMW-VITA] bun index failed after {} ms: {why}", started.elapsed().as_millis());
                    return;
                }
            };
            crate::log!(
                "[NFSMW-VITA] bun index: {} textures indexed in {} ms",
                index.hashes().count(),
                started.elapsed().as_millis()
            );
            loop {
                // The stream was dropped: the channel closed, nothing more to serve.
                let Ok(hash) = order_rx.recv() else {
                    return;
                };
                let pack = match index.read(&mut file, hash) {
                    Ok(Some(tex)) => blackbox_tpk::TexturePack {
                        name: String::new(),
                        filename: String::new(),
                        version: 0,
                        textures: vec![tex],
                        failed: Vec::new(),
                    },
                    Ok(None) => {
                        // The frame loop retires it; the index settles a miss for good.
                        missed_reader.lock().unwrap().insert(hash);
                        continue;
                    }
                    Err(why) => {
                        missed_reader.lock().unwrap().insert(hash);
                        crate::log!("[NFSMW-VITA] bun read: {hash:08X} failed: {why}");
                        continue;
                    }
                };
                found_reader.lock().unwrap().insert(hash);
                // The stream was dropped: the channel closed, stop reading the card.
                if pack_tx.send(pack).is_err() {
                    return;
                }
            }
        });
        self.bun_worker = Some(BunReader {
            orders: order_tx,
            packs: pack_rx,
            outstanding: std::collections::HashSet::new(),
            found,
            missed,
            handle,
        });
    }

    /// Orders the pending hashes from the stream bun's reader, then drains its
    /// packs: uploads every pack found since the last frame and redirects the grey
    /// stand-ins to the real textures (the meshes keep their baked handles, the backend
    /// draws through [`RenderBackend::redirect_texture`]). Once the index is up, a miss
    /// is final: the hash is retired. Called once per frame.
    pub fn poll_bun(&mut self, backend: &mut dyn RenderBackend) {
        if self.bun_worker.is_none() && !self.pending.is_empty() {
            self.spawn_bun_reader();
        }
        self.order_pending();
        // A time box, not a drain: the reader serves the card faster than the GL
        // uploads, and a frame that emptied the channel stretched to the whole walk's
        // length (53 s on hardware at spawn).
        let deadline = std::time::Instant::now() + UPLOAD_BUDGET;
        let mut uploaded = 0usize;
        while std::time::Instant::now() < deadline && self.upload_ready_packs(backend, &mut uploaded) {}
        // Hashes the index has no entry for: nothing will ever bring them.
        let missed = self.missed_hashes();
        if !missed.is_empty() {
            self.pending.retain(|h, ()| !missed.contains(h));
            for h in &missed {
                self.outstanding_remove(h);
                self.dead.insert(*h);
            }
            crate::log!("[NFSMW-VITA] bun: {} hashes not in bundle, retired", missed.len());
        }
    }

    /// Hands the reader every pending hash it does not already hold.
    fn order_pending(&mut self) {
        let Some(reader) = self.bun_worker.as_mut() else { return };
        // Backpressure: every ordered texture sits decoded in the heap until its frame
        // uploads it. Ordering the spawn's 900 at once put 50 MiB of pixels there and
        // the heap ran dry (a null malloc crashed Vita3K). A frame uploads ~20 packs
        // within its budget, so a window of twice that keeps the GL busy, no more.
        let room = MAX_IN_FLIGHT.saturating_sub(reader.outstanding.len());
        if room == 0 {
            return;
        }
        let mut fresh: Vec<u32> = self.pending.keys().copied().filter(|h| !reader.outstanding.contains(h)).collect();
        fresh.truncate(room);
        if fresh.is_empty() {
            return;
        }
        // A closed channel (the reader died on a failed index) ends the orders: the
        // hashes then wait for a reader that never comes, like any other dead hash.
        for &hash in &fresh {
            if reader.orders.send(hash).is_err() {
                self.dead.insert(hash);
                continue;
            }
            reader.outstanding.insert(hash);
        }
        if fresh.len() >= 8 {
            crate::log!("[NFSMW-VITA] bun: ordered {} hashes", fresh.len());
        }
    }

    /// The hashes the reader answered with a miss since the last frame.
    fn missed_hashes(&self) -> std::collections::HashSet<u32> {
        let Some(reader) = self.bun_worker.as_ref() else { return Default::default() };
        std::mem::take(&mut *reader.missed.lock().unwrap())
    }

    /// Forgets `hash` as an order in flight.
    fn outstanding_remove(&mut self, hash: &u32) {
        if let Some(reader) = self.bun_worker.as_mut() {
            reader.outstanding.remove(hash);
        }
    }

    /// Uploads at most one pack the reader has answered with. `false` when none was.
    fn upload_ready_packs(&mut self, backend: &mut dyn RenderBackend, uploaded: &mut usize) -> bool {
        let Some(pack) = self.bun_worker.as_ref().and_then(|r| r.packs.try_recv().ok()) else {
            return false;
        };
        for tex in pack.textures {
            if let Some(reader) = self.bun_worker.as_mut() {
                reader.outstanding.remove(&tex.name_hash);
            }
            // The tile that owned the grey stand-in may have unloaded it meanwhile; a
            // texture nothing references is not worth uploading.
            let Some((old, _)) = self.materials.get(&tex.name_hash).copied() else {
                continue;
            };
            let Some(handle) = crate::texfix::upload(backend, &tex) else {
                // Out of VRAM for now: re-order once a frame of streaming has freed
                // some, until the retry cap gives up on it.
                let tries = self.retries.entry(tex.name_hash).or_insert(0);
                *tries += 1;
                if *tries < MAX_RETRIES {
                    self.pending.insert(tex.name_hash, ());
                } else {
                    crate::log!(
                        "[NFSMW-VITA] bun: {:08X} upload failed {} times, giving up",
                        tex.name_hash,
                        MAX_RETRIES
                    );
                }
                continue;
            };
            self.retries.remove(&tex.name_hash);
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
