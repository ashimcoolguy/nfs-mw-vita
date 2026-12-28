//! TRACKS/STREAML2RA.BUN as the stream's texture source: indexed a few chunks per
//! frame on the frame thread, then read by hash with one seek. Split out of
//! `mod.rs` to keep both files small.

use std::io::Seek;

/// TRACKS/STREAML2RA.BUN as a texture source: the bundle's [`TextureIndex`] and the
/// file it reads from. The index is built by [`Indexer::step`] a few chunks per frame
/// (the walk is ~12 000 header reads, some twenty seconds on a memory card) — once
/// per install, since it is cached beside the log; hashes whose packs are already
/// indexed read while the walk continues. Everything runs on the frame thread: with a
/// reader thread reading the bundle beside `load_tile`, Vita3K crashed in newlib's fd
/// table (`__vita_fd_grab`) within seconds of the spawn, and the hardware log showed
/// the same signature.
pub(super) struct BunSource {
    file: std::fs::File,
    indexer: Option<blackbox_tpk::Indexer<std::fs::File>>,
    index: blackbox_tpk::TextureIndex,
    indexed: bool,
    /// Where the finished index is cached, once: cleared after the save.
    cache_path: Option<std::path::PathBuf>,
}

impl BunSource {
    /// Opens the bundle as a texture source: a cached index when one exists for this
    /// bundle's length, otherwise the walk starts and its result is cached for the
    /// next runs. The cache is keyed by the bundle's length, the cheapest stable
    /// identity of a shipping file.
    pub(super) fn open(bun: &std::path::Path, cache_dir: &std::path::Path) -> Option<Self> {
        let file = std::fs::File::open(bun).ok()?;
        let len = file.metadata().ok()?.len();
        let cache_path = cache_dir.join(format!("{}-{len}.idx", bun.file_stem()?.to_str()?));
        if let Some(index) = restore_cache(&cache_path) {
            crate::log!("[NFSMW-VITA] bun index: restored from cache, {} textures", index.hashes().count());
            return Some(Self { file, indexer: None, index, indexed: true, cache_path: None });
        }
        crate::log!(
            "[NFSMW-VITA] bun index: walking {} ({len} bytes)",
            bun.file_name().and_then(|n| n.to_str()).unwrap_or("stream bundle")
        );
        let indexer = blackbox_tpk::Indexer::new(std::fs::File::open(bun).ok()?, false).ok()?;
        Some(Self {
            file,
            indexer: Some(indexer),
            index: blackbox_tpk::TextureIndex::empty(),
            indexed: false,
            cache_path: Some(cache_path),
        })
    }

    /// Gives the walk `deadline` to advance; `true` once the index is complete.
    pub(super) fn advance_index(&mut self, deadline: std::time::Instant) -> bool {
        let Some(mut indexer) = self.indexer.take() else {
            return self.indexed;
        };
        let mut failed = false;
        while std::time::Instant::now() < deadline {
            match indexer.step(&mut self.index) {
                Ok(true) => {}
                Ok(false) => break,
                Err(why) => {
                    crate::log!("[NFSMW-VITA] bun index failed: {why}");
                    failed = true;
                    break;
                }
            }
        }
        if indexer.is_done() || failed {
            // A failed step ends the walk with what it has: the hashes found so far
            // still read, the rest wait for good.
            self.indexed = true;
            crate::log!(
                "[NFSMW-VITA] bun index: {} textures indexed, {} KiB of heap",
                self.index.hashes().count(),
                self.index.heap_bytes() >> 10
            );
            self.save_cache();
            return true;
        }
        self.indexer = Some(indexer);
        false
    }

    /// Writes the finished index beside the log: the next run restores it instead of
    /// re-walking the card for half a minute. A failure only costs the next walk.
    fn save_cache(&mut self) {
        let Some(path) = self.cache_path.take() else { return };
        let mut bytes = Vec::with_capacity(self.index.heap_bytes() + 64);
        if let Err(why) = self.index.to_writer(&mut bytes) {
            crate::log!("[NFSMW-VITA] bun index cache failed: {why}");
            return;
        }
        if let Err(why) = std::fs::write(&path, &bytes) {
            crate::log!("[NFSMW-VITA] bun index cache failed: {why}");
        }
    }

    /// Reads one texture by hash: a seek and a read. `None` when the index has no
    /// such hash (final once the walk is done) or the read failed (logged).
    pub(super) fn read(&mut self, hash: u32) -> Option<blackbox_tpk::Texture> {
        match self.index.read(&mut self.file, hash) {
            Ok(tex) => tex,
            Err(why) => {
                crate::log!("[NFSMW-VITA] bun read: {hash:08X} failed: {why}");
                None
            }
        }
    }

    /// Whether the index holds `hash`: packs indexed so far answer already, so the
    /// world colours in during the walk instead of after it.
    pub(super) fn contains(&self, hash: u32) -> bool {
        self.index.contains(hash)
    }

    /// Whether the walk is complete.
    pub(super) fn index_ready(&self) -> bool {
        self.indexed
    }

    /// Whether the walk is complete and `hash` is absent from the bundle for good.
    pub(super) fn missed(&self, hash: u32) -> bool {
        self.indexed && !self.index.contains(hash)
    }
}

/// The cached index, if a valid one sits at `path`.
fn restore_cache(path: &std::path::Path) -> Option<blackbox_tpk::TextureIndex> {
    let bytes = std::fs::read(path).ok()?;
    match blackbox_tpk::TextureIndex::from_reader(&mut bytes.as_slice()) {
        Ok(index) => Some(index),
        // A stale or foreign cache is re-walked: remove it so it cannot shadow the
        // freshly written one.
        Err(_) => {
            let _ = std::fs::remove_file(path);
            None
        }
    }
}
