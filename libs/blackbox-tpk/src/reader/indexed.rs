//! An index over a bundle's texture packs: where every texture's pixels lie, found in
//! one walk of the source and then read by hash with a single seek per texture.
//!
//! The ranged reader re-walks the whole file for every batch of wanted hashes, which on
//! the Vita's memory card costs 10–20 s per batch for the stream bundle (half a
//! gigabyte, 12 000 top-level chunks). A drive asks for a few dozen new hashes with
//! every tile: indexing the bundle once turns each of those into a handful of reads.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

use blackbox_chunk::{CONTAINER_BIT, HEADER_LEN, ids};

use super::compressed::{entry_fields, inflate_texture};
use super::parse_header;
use super::ranged::{Window, child, find_array};
use crate::info::InfoRecord;
use crate::layout::PackLayout;
use crate::{Error, Result, Texture};

const HEADER: u64 = HEADER_LEN as u64;

/// A plain pack's metadata: the info chunk as read, the data array's placement.
struct PlainPack {
    info: Vec<u8>,
    /// File offset of the data array's first byte, and its length.
    base: u64,
    len: u64,
    layout: &'static PackLayout,
}

/// A compressed pack's metadata: the entries table as read.
struct CompressedPack {
    entries: Vec<u8>,
    layout: &'static PackLayout,
}

enum Pack {
    Plain(PlainPack),
    Compressed(CompressedPack),
}

/// One pack's entry in the index: which pack holds the texture, and which record in it.
#[derive(Clone, Copy)]
struct Location {
    pack: u32,
    record: u32,
}

/// The textures of one source, by hash.
pub struct TextureIndex {
    packs: Vec<Pack>,
    by_hash: HashMap<u32, Location>,
}

impl TextureIndex {
    /// Walks `src` once and indexes every texture pack it finds. `descend` of `false`
    /// reads only the top-level chunks (see
    /// [`read_texture_packs_ranged_with`](super::read_texture_packs_ranged_with)).
    /// Nothing but metadata is read: the pixels stay on the source until [`read`](Self::read).
    pub fn build<R: Read + Seek>(src: &mut R, descend: bool) -> Result<Self> {
        let file_len = src.seek(SeekFrom::End(0))?;
        let mut src = Window::new(src, file_len);
        let mut index = Self { packs: Vec::new(), by_hash: HashMap::new() };
        let mut at = 0;
        let mut end = file_len;
        // Walk the top level: every pack is a top-level chunk in the shipping bundles;
        // with `descend`, nested containers are walked too, by recursion on a stack of
        // (at, end) ranges so the window keeps its place in the file.
        let mut stack: Vec<(u64, u64)> = Vec::new();
        loop {
            if at + HEADER > end {
                let Some(next) = stack.pop() else {
                    break;
                };
                (at, end) = next;
                continue;
            }
            let (id, size) = src.header(at, end)?;
            let payload = at + HEADER;
            if size > end - payload {
                let Some(next) = stack.pop() else {
                    break;
                };
                (at, end) = next;
                continue;
            }
            if id == ids::TEXTURE_PACK {
                index.index_pack(&mut src, at, payload + size)?;
                at = payload + size;
                continue;
            }
            if descend && id & CONTAINER_BIT != 0 {
                stack.push((payload + size, end));
                (at, end) = (payload, payload + size);
                continue;
            }
            at = payload + size;
        }
        Ok(index)
    }

    /// Indexes the pack chunk at `at` (header), ending at `end`. Returns its index.
    fn index_pack<R: Read + Seek>(&mut self, src: &mut Window<R>, at: u64, end: u64) -> Result<()> {
        let offset = at as usize;
        let err = |detail: &str| Error::Pack { offset, detail: detail.to_owned() };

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
        let (_, layout) = parse_header(offset, header.payload)?;
        let pack_idx = self.packs.len() as u32;
        match child(&info, ids::TEXTURE_PACK_INFO_ENTRIES) {
            Some(entries) => {
                let records = entries.payload.chunks_exact(layout.entry_len).count() as u32;
                for record in 0..records {
                    let e = &entries.payload[record as usize * layout.entry_len..][..layout.entry_len];
                    let (hash, _, _, _) = entry_fields(e);
                    self.by_hash.insert(hash, Location { pack: pack_idx, record });
                }
                self.packs.push(Pack::Compressed(CompressedPack { entries: entries.payload.to_vec(), layout }));
            }
            None => {
                let infos =
                    child(&info, ids::TEXTURE_PACK_INFO_TEXTURES).ok_or_else(|| err("no TexturePackInfoTextures"))?;
                let records = (infos.payload.len() / layout.info.len) as u32;
                for record in 0..records {
                    let raw = &infos.payload[record as usize * layout.info.len..][..layout.info.len];
                    self.by_hash.insert(InfoRecord { raw, layout }.name_hash(), Location { pack: pack_idx, record });
                }
                let (payload, len) = array.ok_or_else(|| err("no TexturePackDataArray"))?;
                // The array's payload starts at its address rounded up to the alignment.
                let skip = (payload.next_multiple_of(layout.data_align as u64) - payload).min(len);
                self.packs.push(Pack::Plain(PlainPack { info, base: payload + skip, len: len - skip, layout }));
            }
        }
        Ok(())
    }

    /// Whether a texture with this hash is in the source.
    pub fn contains(&self, hash: u32) -> bool {
        self.by_hash.contains_key(&hash)
    }

    /// Every hash the source holds.
    pub fn hashes(&self) -> impl Iterator<Item = u32> + '_ {
        self.by_hash.keys().copied()
    }

    /// Reads one texture by hash: a seek to its pixels, a read, a build. `None` when
    /// the source has no such texture.
    pub fn read<R: Read + Seek>(&self, src: &mut R, hash: u32) -> Result<Option<Texture>> {
        let Some(&loc) = self.by_hash.get(&hash) else {
            return Ok(None);
        };
        match &self.packs[loc.pack as usize] {
            Pack::Plain(pack) => self.read_plain(src, pack, loc.record, hash).map(Some),
            Pack::Compressed(pack) => self.read_compressed(src, pack, loc.record).map(Some),
        }
    }

    fn read_plain<R: Read + Seek>(&self, src: &mut R, pack: &PlainPack, record: u32, hash: u32) -> Result<Texture> {
        let layout = pack.layout;
        let err = |detail: &str| Error::Pack { offset: hash as usize, detail: detail.to_owned() };
        let infos =
            child(&pack.info, ids::TEXTURE_PACK_INFO_TEXTURES).ok_or_else(|| err("no TexturePackInfoTextures"))?;
        let plats = child(&pack.info, ids::TEXTURE_PACK_INFO_COMPS).ok_or_else(|| err("no TexturePackInfoComps"))?;
        let raw = &infos.payload[record as usize * layout.info.len..][..layout.info.len];
        let plat = &plats.payload[record as usize * layout.plat_len..][..layout.plat_len];
        let rec = InfoRecord { raw, layout };
        let image = (rec.image_placement() as u64, rec.image_size() as u64);
        let palette = (rec.palette_placement() as u64, rec.palette_size() as u64);
        let fits = image.0 + image.1 <= pack.len && (palette.1 == 0 || palette.0 + palette.1 <= pack.len);
        if !fits {
            return Err(err("pixel data lies outside TexturePackDataArray"));
        }
        let pixels = read_exact(src, pack.base + image.0, image.1)?;
        let colours = match palette.1 {
            0 => Vec::new(),
            n => read_exact(src, pack.base + palette.0, n)?,
        };
        Ok(rec.build(plat, pixels, colours))
    }

    fn read_compressed<R: Read + Seek>(&self, src: &mut R, pack: &CompressedPack, record: u32) -> Result<Texture> {
        let layout = pack.layout;
        let e = &pack.entries[record as usize * layout.entry_len..][..layout.entry_len];
        let (hash, offset, csize, usize_) = entry_fields(e);
        let blob = read_exact(src, offset as u64, csize as u64)?;
        inflate_texture(hash, &blob, usize_, layout)
    }
}

/// `len` bytes at `at`, in one seek and read.
fn read_exact<R: Read + Seek>(src: &mut R, at: u64, len: u64) -> Result<Vec<u8>> {
    let len = usize::try_from(len).map_err(|_| Error::Pack {
        offset: at as usize,
        detail: format!("a range of {len} bytes is too big to read"),
    })?;
    src.seek(SeekFrom::Start(at))?;
    let mut buf = vec![0u8; len];
    src.read_exact(&mut buf)?;
    Ok(buf)
}
