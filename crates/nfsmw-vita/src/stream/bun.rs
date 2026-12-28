//! The bundles' texture indexes: GLOBALB.BUN and InGameA.bun for the Y0 pool and the
//! world hashes, TRACKS/STREAML2RA.BUN for everything the tiles ask while driving.
//! Each index is built a few chunk headers per frame on the frame thread, then read by
//! hash with one seek. Split out of `mod.rs` to keep both files small.

use std::io::Seek;

/// One bundle as a texture source: its [`TextureIndex`] and the file the pixels are
/// read from. The index is built by [`Indexer::step`] a few chunks per frame (the walk
/// of the stream bundle is ~12 000 header reads, some twenty seconds on a memory
/// card) — once per install, since it is cached beside the log; hashes whose packs are
/// already indexed read while the walk continues. Everything runs on the frame thread:
/// with a reader thread reading a bundle beside `load_tile`, Vita3K crashed in newlib's
/// fd table (`__vita_fd_grab`) within seconds of the spawn, and the hardware log showed
/// the same signature.
pub(super) struct BundleSource {
    /// The bundle's path inside the install, for identity in logs.
    name: String,
    /// The same path as [`SOURCES`](super::SOURCES) names it, for identity checks.
    rel: &'static str,
    file: std::fs::File,
    indexer: Option<blackbox_tpk::Indexer<std::fs::File>>,
    index: blackbox_tpk::TextureIndex,
    indexed: bool,
    /// Where the finished index is cached, once: cleared after the save.
    cache_path: Option<std::path::PathBuf>,
}

impl BundleSource {
    /// Opens a bundle as a texture source: a cached index when one exists for this
    /// bundle's length, otherwise the walk starts and its result is cached for the
    /// next runs. The cache is keyed by the bundle's length, the cheapest stable
    /// identity of a shipping file.
    pub(super) fn open(rel: &'static str, install: &std::path::Path, cache_dir: &std::path::Path) -> Option<Self> {
        let bun = install.join(rel);
        let name = bun.file_stem()?.to_str()?.to_owned();
        let file = std::fs::File::open(&bun).ok()?;
        let len = file.metadata().ok()?.len();
        let cache_path = cache_dir.join(format!("{name}-{len}.idx"));
        if let Some(index) = restore_cache(&cache_path) {
            crate::log!("[NFSMW-VITA] index {name}: restored from cache, {} textures", index.hashes().count());
            return Some(Self { name, rel, file, indexer: None, index, indexed: true, cache_path: None });
        }
        crate::log!("[NFSMW-VITA] index {name}: walking ({len} bytes)");
        let indexer = blackbox_tpk::Indexer::new(std::fs::File::open(bun).ok()?, false).ok()?;
        Some(Self {
            name,
            rel,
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
                    crate::log!("[NFSMW-VITA] index {} failed: {why}", self.name);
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
                "[NFSMW-VITA] index {}: {} textures indexed, {} KiB of heap",
                self.name,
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
            crate::log!("[NFSMW-VITA] index {} cache failed: {why}", self.name);
            return;
        }
        if let Err(why) = std::fs::write(&path, &bytes) {
            crate::log!("[NFSMW-VITA] index {} cache failed: {why}", self.name);
        }
    }

    /// Reads one texture by hash: a seek and a read. `None` when the index has no
    /// such hash (final once the walk is done) or the read failed (logged).
    pub(super) fn read(&mut self, hash: u32) -> Option<blackbox_tpk::Texture> {
        match self.index.read(&mut self.file, hash) {
            Ok(tex) => tex,
            Err(why) => {
                crate::log!("[NFSMW-VITA] index {}: read {hash:08X} failed: {why}", self.name);
                None
            }
        }
    }

    /// Whether this source was opened for `rel`.
    pub(super) fn is(&self, rel: &str) -> bool {
        self.rel == rel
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
