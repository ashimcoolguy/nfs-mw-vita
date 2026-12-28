//! Packs read through a seekable source with a read-ahead window over the metadata: the
//! chunk headers and each pack's info chunk come from the window, and only the wanted
//! textures' byte ranges follow, read exactly. For big uncompressed files (a pack of
//! hundreds of megabytes of which a few textures are wanted); a wrapped or compressed
//! file must be inflated whole and read with
//! [`read_texture_packs_filtered`](crate::read_texture_packs_filtered).
//!
//! The window keeps the walk viable on slow storage: a seek-per-header walk of
//! STREAML2RA.BUN issues 262 000 eight-byte reads (over two minutes on the Vita's memory
//! card). Reading the headers in small clusters and each pack's info chunk whole cuts
//! that to a few thousand reads without pulling in pixel data.

use std::io::{Read, Seek, SeekFrom};

use blackbox_chunk::{BARE_JDLZ_ID, CONTAINER_BIT, Chunk, HEADER_LEN, chunks, ids};

use super::compressed::{entry_fields, inflate_texture, outside_error};
use super::parse_header;
use crate::info::InfoRecord;
use crate::layout::PackLayout;
use crate::{Error, Result, TexturePack};

const HEADER: u64 = HEADER_LEN as u64;

/// Refill size for chunk headers. Top-level headers come in small clusters (an
/// alignment pad or two, then the chunk) separated by the chunks' payloads, so a
/// larger window would mostly read payload bytes the walk is about to skip.
const HEADER_WINDOW: usize = 4 * 1024;

/// Refill size for a pack's info chunk. An info chunk is 12–16 KiB and is followed by
/// the data chunk's header, so one refill of this size covers both.
const WINDOW: usize = 16 * 1024;

/// Like [`read_texture_packs_filtered`](crate::read_texture_packs_filtered), but over a `Read + Seek` source holding an
/// unwrapped file from its first byte. Only the chunk headers, each pack's info chunk and the byte ranges of the
/// textures `keep` accepts are read; the rest of the file is skipped by seeking. The result equals the in-memory read of
/// the same bytes, except that an I/O error fails the whole read with [`Error::Io`].
///
/// A chunk that overruns its parent ends the walk of that level quietly, as the in-memory walk does.
pub fn read_texture_packs_ranged<R: Read + Seek>(src: &mut R, keep: impl Fn(u32) -> bool) -> Result<Vec<TexturePack>> {
    read_texture_packs_ranged_with(src, keep, true)
}

/// Like [`read_texture_packs_ranged`], with `descend` controlling whether the walk
/// descends into nested containers. Every texture pack in the shipping stream bundles
/// sits at depth 0, while the nested containers hold the world's geometry (265 MiB of
/// STREAML2RA.BUN a texture walk never uses); passing `false` skips those containers.
pub fn read_texture_packs_ranged_with<R: Read + Seek>(
    src: &mut R,
    keep: impl Fn(u32) -> bool,
    descend: bool,
) -> Result<Vec<TexturePack>> {
    let len = src.seek(SeekFrom::End(0))?;
    let mut src = Window::new(src, len);
    let mut packs = Vec::new();
    walk(&mut src, 0, len, len, &keep, descend, &mut |pack| packs.push(pack))?;
    Ok(packs)
}

/// Streams [`read_texture_packs_ranged_with`]: every pack is passed to `visit` as soon
/// as it is read, so the caller can show textures while the walk is still running.
/// Returns the number of packs visited.
pub fn walk_texture_packs_ranged<R: Read + Seek>(
    src: &mut R,
    keep: impl Fn(u32) -> bool,
    descend: bool,
    mut visit: impl FnMut(TexturePack),
) -> Result<usize> {
    let len = src.seek(SeekFrom::End(0))?;
    let mut src = Window::new(src, len);
    let mut n = 0;
    walk(&mut src, 0, len, len, &keep, descend, &mut |pack| {
        visit(pack);
        n += 1;
    })?;
    Ok(n)
}

fn too_big(at: u64, len: u64) -> Error {
    Error::Pack { offset: at as usize, detail: format!("a range of {len} bytes is too big to read") }
}

fn past_end(at: u64) -> Error {
    Error::Pack { offset: at as usize, detail: "a range past the end of the file".to_owned() }
}

/// A seekable source behind a read-ahead window over the file's metadata.
pub(super) struct Window<R> {
    src: R,
    file_len: u64,
    buf: Vec<u8>,
    /// File offset of `buf[0]`.
    start: u64,
}

impl<R: Read + Seek> Window<R> {
    pub(super) fn new(src: R, file_len: u64) -> Self {
        Self { src, file_len, buf: Vec::new(), start: 0 }
    }

    /// `len` bytes of pixel data at `at`, read exactly: the window is for metadata, and
    /// refilling it around a texture would drag in its neighbours' unwanted pixels.
    pub(super) fn read_data(&mut self, at: u64, len: u64) -> Result<Vec<u8>> {
        let len = usize::try_from(len).map_err(|_| too_big(at, len))?;
        self.src.seek(SeekFrom::Start(at))?;
        let mut buf = vec![0u8; len];
        self.src.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// `len` bytes of metadata at `at` (a pack's info chunk), served from the window
    /// when they fit in it, otherwise read exactly: what follows such a block is pixel
    /// data, so reading ahead past it would pull in bytes the walk must not touch.
    pub(super) fn read_meta(&mut self, at: u64, len: u64, limit: u64) -> Result<Vec<u8>> {
        let len = usize::try_from(len).map_err(|_| too_big(at, len))?;
        if len == 0 {
            return Ok(Vec::new());
        }
        if len > WINDOW {
            return self.read_data(at, len as u64);
        }
        self.ensure(at, len, limit)?;
        let from = (at - self.start) as usize;
        Ok(self.buf[from..from + len].to_vec())
    }

    /// Brings `at..at+len` into the window, refilling it when it is not there. A refill
    /// reads [`HEADER_WINDOW`] for a header — top-level headers come in small clusters
    /// (an alignment pad or two, then the chunk) separated by the chunks' payloads — and
    /// exactly `len` for anything larger, never past `limit`.
    fn ensure(&mut self, at: u64, len: usize, limit: u64) -> Result<()> {
        let end = at.saturating_add(len as u64);
        let have_end = self.start.saturating_add(self.buf.len() as u64);
        if at >= self.start && end <= have_end {
            return Ok(());
        }
        if end > limit.min(self.file_len) {
            return Err(past_end(at));
        }
        let want = if len <= HEADER_LEN {
            len.max(HEADER_WINDOW).min(limit.min(self.file_len) as usize - at as usize)
        } else {
            len
        };
        self.src.seek(SeekFrom::Start(at))?;
        self.buf.resize(want, 0);
        self.src.read_exact(&mut self.buf)?;
        self.start = at;
        Ok(())
    }

    /// The chunk header at `at`: `(id, size)`. `limit` caps any refill.
    /// The source, back: the window's read-ahead is dropped with it.
    pub(super) fn into_source(self) -> R {
        self.src
    }

    pub(super) fn header(&mut self, at: u64, limit: u64) -> Result<(u32, u64)> {
        self.ensure(at, HEADER_LEN, limit)?;
        let from = (at - self.start) as usize;
        let h = &self.buf[from..from + HEADER_LEN];
        let id = u32::from_le_bytes(h[0..4].try_into().unwrap());
        let size = u64::from(u32::from_le_bytes(h[4..8].try_into().unwrap()));
        Ok((id, size))
    }
}

/// Walks the sibling chunks in `at..end`, descending into containers when `descend` is
/// set and reading every texture pack.
pub(super) fn walk<R: Read + Seek>(
    src: &mut Window<R>,
    mut at: u64,
    end: u64,
    file_len: u64,
    keep: &impl Fn(u32) -> bool,
    descend: bool,
    sink: &mut dyn FnMut(TexturePack),
) -> Result<()> {
    while at + HEADER <= end {
        let (id, size) = src.header(at, end)?;
        if id == BARE_JDLZ_ID && at + 16 <= end {
            // A bare blob: its 16-byte header stands in for the chunk header, the compressed size sits at byte 12.
            let tail = src.read_meta(at + HEADER, HEADER, end)?;
            let blob = u64::from(u32::from_le_bytes(tail[4..8].try_into().unwrap()));
            if blob < 16 || blob > end - at {
                return Ok(());
            }
            at += blob;
            continue;
        }
        let payload = at + HEADER;
        if size > end - payload {
            return Ok(());
        }
        if id == ids::TEXTURE_PACK {
            read_pack(src, at, payload + size, file_len, keep, sink)?;
        } else if descend && id & CONTAINER_BIT != 0 {
            walk(src, payload, payload + size, file_len, keep, descend, sink)?;
        }
        at = payload + size;
    }
    Ok(())
}

/// The child of a chunk payload with `id`.
pub(super) fn child(payload: &[u8], id: u32) -> Option<Chunk<'_>> {
    chunks(payload).filter_map(|c| c.ok()).find(|c| c.id == id)
}

/// Reads the pack chunk at `at` (header) ending at `end`.
fn read_pack<R: Read + Seek>(
    src: &mut Window<R>,
    at: u64,
    end: u64,
    file_len: u64,
    keep: &impl Fn(u32) -> bool,
    sink: &mut dyn FnMut(TexturePack),
) -> Result<()> {
    let offset = at as usize;
    let err = |detail: &str| Error::Pack { offset, detail: detail.to_owned() };

    // The info chunk is read whole; the data array is only located (its absolute payload start and length).
    let mut info: Option<Vec<u8>> = None;
    let mut array: Option<(u64, u64)> = None;
    let mut data_seen = false;
    let mut pos = at + HEADER;
    while pos + HEADER <= end {
        let (id, size) = src.header(pos, end)?;
        let payload = pos + HEADER;
        if size > end - payload {
            break;
        }
        if id == ids::TEXTURE_PACK_INFO && info.is_none() {
            info = Some(src.read_meta(payload, size, end)?);
        }
        if id == ids::TEXTURE_PACK_DATA && !data_seen {
            data_seen = true;
            array = find_array(src, payload, payload + size)?;
        }
        pos = payload + size;
    }

    let info = info.ok_or_else(|| err("no TexturePackInfo"))?;
    let header = child(&info, ids::TEXTURE_PACK_INFO_HEADER).ok_or_else(|| err("no TexturePackInfoHeader"))?;
    let (mut pack, layout) = parse_header(offset, header.payload)?;
    match child(&info, ids::TEXTURE_PACK_INFO_ENTRIES) {
        Some(entries) => read_compressed(src, entries.payload, layout, file_len, keep, &mut pack)?,
        None => read_plain(src, offset, &info, array, layout, keep, &mut pack)?,
    }
    sink(pack);
    Ok(())
}

/// The `TexturePackDataArray` child of the data container in `start..end`: `(payload offset, payload length)`.
pub(super) fn find_array<R: Read + Seek>(src: &mut Window<R>, start: u64, end: u64) -> Result<Option<(u64, u64)>> {
    let mut pos = start;
    while pos + HEADER <= end {
        let (id, size) = src.header(pos, end)?;
        let payload = pos + HEADER;
        if size > end - payload {
            return Ok(None);
        }
        if id == ids::TEXTURE_PACK_DATA_ARRAY {
            return Ok(Some((payload, size)));
        }
        pos = payload + size;
    }
    Ok(None)
}

/// Plain pack: the records are in `info`, the pixels at their placements in the data array.
fn read_plain<R: Read + Seek>(
    src: &mut Window<R>,
    offset: usize,
    info: &[u8],
    array: Option<(u64, u64)>,
    layout: &'static PackLayout,
    keep: &impl Fn(u32) -> bool,
    out: &mut TexturePack,
) -> Result<()> {
    let err = |detail: &str| Error::Pack { offset, detail: detail.to_owned() };
    let infos = child(info, ids::TEXTURE_PACK_INFO_TEXTURES).ok_or_else(|| err("no TexturePackInfoTextures"))?;
    let plats = child(info, ids::TEXTURE_PACK_INFO_COMPS).ok_or_else(|| err("no TexturePackInfoComps"))?;
    let (payload, len) = array.ok_or_else(|| err("no TexturePackDataArray"))?;
    // The array's payload starts at its address rounded up to the alignment.
    let skip = (payload.next_multiple_of(layout.data_align as u64) - payload).min(len);
    let (base, len) = (payload + skip, len - skip);

    for (raw, plat) in infos.payload.chunks_exact(layout.info.len).zip(plats.payload.chunks_exact(layout.plat_len)) {
        let rec = InfoRecord { raw, layout };
        if !keep(rec.name_hash()) {
            continue;
        }
        let image = (rec.image_placement() as u64, rec.image_size() as u64);
        let palette = (rec.palette_placement() as u64, rec.palette_size() as u64);
        let image_fits = image.0 + image.1 <= len;
        let palette_fits = palette.1 == 0 || palette.0 + palette.1 <= len;
        if !image_fits || !palette_fits {
            out.failed.push((rec.name_hash(), "pixel data lies outside TexturePackDataArray".into()));
            continue;
        }
        let pixels = src.read_data(base + image.0, image.1)?;
        let colours = match palette.1 {
            0 => Vec::new(),
            n => src.read_data(base + palette.0, n)?,
        };
        out.textures.push(rec.build(plat, pixels, colours));
    }
    Ok(())
}

/// Compressed pack: one blob per wanted entry, read by its file offset and inflated.
fn read_compressed<R: Read + Seek>(
    src: &mut Window<R>,
    entries: &[u8],
    layout: &'static PackLayout,
    file_len: u64,
    keep: &impl Fn(u32) -> bool,
    out: &mut TexturePack,
) -> Result<()> {
    for e in entries.chunks_exact(layout.entry_len) {
        let (hash, offset, csize, usize_) = entry_fields(e);
        if !keep(hash) {
            continue;
        }
        if offset as u64 + csize as u64 > file_len {
            out.failed.push((hash, outside_error(hash, offset, csize).to_string()));
            continue;
        }
        let blob = src.read_data(offset as u64, csize as u64)?;
        match inflate_texture(hash, &blob, usize_, layout) {
            Ok(t) => out.textures.push(t),
            Err(why) => out.failed.push((hash, why.to_string())),
        }
    }
    Ok(())
}
