//! Resolving a wanted texture hash: the Y0 pool, the global bundles, then the stream
//! bun through its index. Split out of `mod.rs` to keep both files small.

use std::collections::HashMap;

use blackbox_gfx::{BlendMode, RenderBackend};

use super::{BunSource, TileStream};

/// Time one frame gives to the stream bun: advancing its index, reading a texture by
/// hash, uploading it. The spawn's 900 textures go through ~40 frames this way instead
/// of one 53 s frame; the world colours in within a second or two of driving.
const UPLOAD_BUDGET: std::time::Duration = std::time::Duration::from_millis(12);

/// Upload attempts a stream-bun texture gets before it is left grey. Each failed one
/// costs a card read, so the cap keeps a texture that does not fit from re-reading
/// the bundle every frame.
const MAX_RETRIES: usize = 8;

impl TileStream {
    /// Uploads the wanted hashes still missing: the global bundles (cached in memory —
    /// whole-file card reads per tile were the big hitches), then a grey fallback, then
    /// the stream bun, which covers the Y0 pool section as well. Until `poll_bun`
    /// resolves a hash, its hidden grey stand-in draws nothing.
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
        // Everything else is read from TRACKS/STREAML2RA.BUN (the stream bun: half a
        // gigabyte, read by its index in `poll_bun`); meanwhile a grey stand-in shows
        // and is redirected to the real texture once read. Hashes the index proved
        // absent never come back.
        for &hash in missing.iter() {
            if !self.materials.contains_key(&hash) && !self.dead.contains(&hash) {
                self.pending.insert(hash, ());
            }
        }
        if self.bun.is_none() && !self.pending.is_empty() {
            self.open_bun();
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

    /// Opens the stream bun as a texture source and starts indexing it (or restores
    /// the cached index); the work proceeds in [`poll_bun`](Self::poll_bun). Nothing
    /// is read here.
    fn open_bun(&mut self) {
        self.bun =
            BunSource::open(&self.dir.root().join("TRACKS/STREAML2RA.BUN"), std::path::Path::new("ux0:data/nfsmw"));
        if self.bun.is_some() {
            crate::log!("[NFSMW-VITA] bun index: walking STREAML2RA.BUN");
        }
    }

    /// Gives the frame's budget to the stream bun: first its index (a few chunk
    /// headers per frame), then the pending textures — each read by hash with one
    /// seek and uploaded, its grey stand-in redirected to it (the meshes keep their
    /// baked handles, the backend draws through [`RenderBackend::redirect_texture`]).
    /// Hashes whose packs are indexed already upload while the walk continues, so the
    /// world colours in during it; a hash the complete index does not hold is retired
    /// for good. Called once per frame.
    pub fn poll_bun(&mut self, backend: &mut dyn RenderBackend) {
        if self.bun.is_none() && !self.pending.is_empty() {
            self.open_bun();
        }
        if self.bun.is_none() {
            return;
        }
        // A time box, not a drain: the index walk and the uploads share it, so a frame
        // neither stalls on the walk nor uploads a thousand textures at once.
        let deadline = std::time::Instant::now() + UPLOAD_BUDGET;
        let _ = self.bun.as_mut().is_some_and(|bun| bun.advance_index(deadline));
        let mut uploaded = 0usize;
        while std::time::Instant::now() < deadline && self.upload_next(backend, &mut uploaded) {}
        // Hashes the finished index has no entry for: nothing will ever bring them.
        if !self.bun.as_ref().is_some_and(|bun| bun.index_ready()) {
            return;
        }
        let Some(bun) = self.bun.as_ref() else { return };
        let missed: Vec<u32> = self.pending.keys().copied().filter(|h| bun.missed(*h)).collect();
        if missed.is_empty() {
            return;
        }
        for &hash in &missed {
            self.pending.remove(&hash);
            self.dead.insert(hash);
        }
        crate::log!("[NFSMW-VITA] bun: {} hashes not in bundle, retired", missed.len());
    }

    /// Reads and uploads the next pending texture whose pack the index holds already:
    /// a hash whose pack is not indexed yet is skipped, not waited on, so the walk is
    /// never blocked by it. `false` when none is left or a retry is due next frame.
    fn upload_next(&mut self, backend: &mut dyn RenderBackend, uploaded: &mut usize) -> bool {
        let Some(&hash) = self.pending.keys().find(|h| self.bun.as_ref().is_some_and(|bun| bun.contains(**h))) else {
            return false;
        };
        let Some(tex) = self.bun.as_mut().and_then(|bun| bun.read(hash)) else {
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
            let tries = self.retries.entry(hash).or_insert(0);
            *tries += 1;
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
        // against the grey stand-in's `Opaque` (cut-out foliage), as insert_material.
        backend.set_texture_blend(handle, blend);
        backend.redirect_texture(old, Some(handle));
        self.materials.insert(hash, (handle, blend));
        self.bought.insert(hash, ());
        self.work.2 += 1;
        self.grey.remove(&hash);
        *uploaded += 1;
        true
    }
}
