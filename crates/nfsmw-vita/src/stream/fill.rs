//! Resolving a wanted texture hash: the Y0 pool, the global bundles, then the stream
//! bun walked in the background. Split out of `mod.rs` to keep both files small.

use std::collections::HashMap;

use std::io::{Read, Seek};

use blackbox_gfx::{BlendMode, RenderBackend};

use super::TileStream;

impl TileStream {
    /// Uploads the wanted hashes still missing: the Y0 pool (filtered), GLOBALB.BUN, then
    /// a neutral grey fallback so shapes stay readable.
    pub(super) fn fill_missing(&mut self, backend: &mut dyn RenderBackend, wanted: &HashMap<u32, ()>) {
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
        if let Some((old, _)) = self.materials.get(&hash).copied().filter(|&(old, _)| old != handle) {
            backend.redirect_texture(old, Some(handle));
        }
        self.materials.insert(hash, (handle, blackbox_scene::blend_mode(Some(tex))));
        self.work.1 += 1;
        true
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
                if self.insert_material(backend, tex.name_hash, &tex) {
                    n += 1;
                }
            }
            if n > 0 {
                crate::log!("[NFSMW-VITA] pool Y0 uploaded {n} textures");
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
            self.work.2 += 1;
            self.grey.remove(&tex.name_hash);
            uploaded += 1;
        }
        // Only the walked snapshot resolves: misses are final (the bun has no such
        // hash), hashes queued during the walk keep waiting for the next one.
        self.pending.retain(|h, ()| !wanted.contains(h));
        if uploaded > 0 {
            crate::log!("[NFSMW-VITA] stream bun redirected {uploaded} textures");
        }
    }
}
