//! TRACKS/STREAML2RA.BUN as the stream's texture source: indexed a few chunks per
//! frame on the frame thread, then read by hash with one seek. Split out of
//! `mod.rs` to keep both files small.

use std::io::Seek;

/// TRACKS/STREAML2RA.BUN as a texture source: the bundle's [`TextureIndex`] and the
/// file it reads from. The index is built by [`Indexer::step`] a few chunks per frame
/// (the walk is ~5 000 small reads, seconds on a memory card); until it is done, no
/// hash can be read and the wanted ones wait in `pending`. Everything runs on the
/// frame thread: with a reader thread reading the bundle beside `load_tile`, Vita3K
/// crashed in newlib's fd table (`__vita_fd_grab`) within seconds of the spawn, and
/// the hardware log showed the same signature.
pub(super) struct BunSource {
    file: std::fs::File,
    indexer: Option<blackbox_tpk::Indexer<std::fs::File>>,
    index: blackbox_tpk::TextureIndex,
    indexed: bool,
}

impl BunSource {
    /// Opens the bundle and starts its walk.
    pub(super) fn open(path: &std::path::Path) -> Option<Self> {
        let file = std::fs::File::open(path).ok()?;
        let indexer = blackbox_tpk::Indexer::new(std::fs::File::open(path).ok()?, false).ok()?;
        Some(Self { file, indexer: Some(indexer), index: blackbox_tpk::TextureIndex::empty(), indexed: false })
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
            return true;
        }
        self.indexer = Some(indexer);
        false
    }

    /// Reads one texture by hash: a seek and a read. `None` when the index has no
    /// such hash (final) or the read failed (logged).
    pub(super) fn read(&mut self, hash: u32) -> Option<blackbox_tpk::Texture> {
        if !self.indexed {
            return None;
        }
        match self.index.read(&mut self.file, hash) {
            Ok(tex) => tex,
            Err(why) => {
                crate::log!("[NFSMW-VITA] bun read: {hash:08X} failed: {why}");
                None
            }
        }
    }

    /// Whether the walk is complete and `hash` is absent from the bundle for good.
    pub(super) fn missed(&self, hash: u32) -> bool {
        self.indexed && !self.index.contains(hash)
    }
}
