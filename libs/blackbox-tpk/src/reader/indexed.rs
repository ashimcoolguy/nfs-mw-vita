//! An index over a bundle's texture packs: where every texture's pixels lie, found in
//! one walk of the source and then read by hash with a single seek per texture.
//!
//! The ranged reader re-walks the whole file for every batch of wanted hashes, which on
//! the Vita's memory card costs 10–20 s per batch for the stream bundle (half a
//! gigabyte, 12 000 top-level chunks). A drive asks for a few dozen new hashes with
//! every tile: indexing the bundle once turns each of those into a handful of reads.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};

use blackbox_chunk::{CONTAINER_BIT, HEADER_LEN, ids};

use super::compressed::{entry_fields, inflate_texture};
use super::parse_header;
use super::ranged::{Window, child, find_array};
use crate::info::InfoRecord;
use crate::layout::PackLayout;
use crate::{Error, Result, Texture};

const HEADER: u64 = HEADER_LEN as u64;

/// The cache file's magic and format version: a mismatch is rebuilt by a new walk.
const CACHE_MAGIC: &[u8; 8] = b"NFSTPKIX";
const CACHE_FORMAT: u32 = 1;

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

/// A [`TextureIndex`] under construction, one top-level chunk per [`step`](Self::step):
/// the walk of a half-gigabyte bundle is ~5 000 small reads, which a frame loop on a
/// memory card spreads over frames instead of blocking on.
pub struct Indexer<R> {
    src: Window<R>,
    descend: bool,
    at: u64,
    end: u64,
    stack: Vec<(u64, u64)>,
    done: bool,
}

impl<R: Read + Seek> Indexer<R> {
    /// Starts indexing `src` as [`TextureIndex::build`] would.
    pub fn new(src: R, descend: bool) -> Result<Self> {
        let mut src = src;
        let file_len = src.seek(SeekFrom::End(0))?;
        Ok(Self { src: Window::new(src, file_len), descend, at: 0, end: file_len, stack: Vec::new(), done: false })
    }

    /// Processes one chunk of the walk into `index`: a texture pack is indexed, any
    /// other chunk is skipped with one header read. `false` once the source is
    /// exhausted; calling it again is a no-op that keeps returning `false`. One chunk
    /// per call keeps a frame loop's budget honest: a step is a few reads, never the
    /// skip to the next pack (up to 50 reads when two packs sit far apart).
    pub fn step(&mut self, index: &mut TextureIndex) -> Result<bool> {
        if self.done {
            return Ok(false);
        }
        loop {
            if self.at + HEADER > self.end {
                let Some(next) = self.stack.pop() else {
                    self.done = true;
                    return Ok(false);
                };
                (self.at, self.end) = next;
                continue;
            }
            let (id, size) = self.src.header(self.at, self.end)?;
            let payload = self.at + HEADER;
            if size > self.end - payload {
                // A truncated chunk ends this range: the enclosing container carries on.
                let Some(next) = self.stack.pop() else {
                    self.done = true;
                    return Ok(false);
                };
                (self.at, self.end) = next;
                continue;
            }
            if id == ids::TEXTURE_PACK {
                index.index_pack(&mut self.src, self.at, payload + size)?;
                self.at = payload + size;
                return Ok(true);
            }
            if self.descend && id & CONTAINER_BIT != 0 {
                self.stack.push((payload + size, self.end));
                (self.at, self.end) = (payload, payload + size);
                return Ok(true);
            }
            self.at = payload + size;
            return Ok(true);
        }
    }

    /// Whether the walk saw the source to its end (the last [`step`](Self::step)
    /// returned `false`).
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// The source, back: after the walk, [`TextureIndex::read`] takes it per call.
    pub fn into_source(self) -> R {
        self.src.into_source()
    }
}

impl TextureIndex {
    /// An index with nothing in it yet: the start of an [`Indexer`] walk.
    pub fn empty() -> Self {
        Self { packs: Vec::new(), by_hash: HashMap::new() }
    }

    /// Walks `src` once and indexes every texture pack it finds. `descend` of `false`
    /// reads only the top-level chunks (see
    /// [`read_texture_packs_ranged_with`](super::read_texture_packs_ranged_with)).
    /// Nothing but metadata is read: the pixels stay on the source until [`read`](Self::read).
    pub fn build<R: Read + Seek>(src: &mut R, descend: bool) -> Result<Self> {
        let mut indexer = Indexer::new(src, descend)?;
        let mut index = Self { packs: Vec::new(), by_hash: HashMap::new() };
        while indexer.step(&mut index)? {}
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

    /// Bytes of heap the index holds: the packs' info chunks and the hash table.
    pub fn heap_bytes(&self) -> usize {
        let packs: usize = self
            .packs
            .iter()
            .map(|p| match p {
                Pack::Plain(p) => p.info.len(),
                Pack::Compressed(p) => p.entries.len(),
            })
            .sum();
        packs + self.by_hash.len() * (8 + std::mem::size_of::<Location>())
    }

    /// The number of texture packs in the source.
    pub fn packs_count(&self) -> usize {
        self.packs.len()
    }

    /// Whether a texture with this hash is in the source.
    pub fn contains(&self, hash: u32) -> bool {
        self.by_hash.contains_key(&hash)
    }

    /// Every hash the source holds.
    pub fn hashes(&self) -> impl Iterator<Item = u32> + '_ {
        self.by_hash.keys().copied()
    }

    /// Serializes the index: the packs' metadata and the hash table. The pixels stay
    /// in the source, so a restored index reads them from there as before. A walk of a
    /// card-speed bundle costs seconds; a cache makes it once per install.
    pub fn to_writer(&self, out: &mut impl Write) -> Result<()> {
        out.write_all(CACHE_MAGIC)?;
        out.write_all(&CACHE_FORMAT.to_le_bytes())?;
        out.write_all(&(self.packs.len() as u32).to_le_bytes())?;
        for pack in &self.packs {
            match pack {
                Pack::Plain(p) => {
                    out.write_all(&[0])?;
                    out.write_all(&p.layout.version.to_le_bytes())?;
                    out.write_all(&p.base.to_le_bytes())?;
                    out.write_all(&p.len.to_le_bytes())?;
                    out.write_all(&(p.info.len() as u32).to_le_bytes())?;
                    out.write_all(&p.info)?;
                }
                Pack::Compressed(p) => {
                    out.write_all(&[1])?;
                    out.write_all(&p.layout.version.to_le_bytes())?;
                    out.write_all(&(p.entries.len() as u32).to_le_bytes())?;
                    out.write_all(&p.entries)?;
                }
            }
        }
        out.write_all(&(self.by_hash.len() as u32).to_le_bytes())?;
        for (&hash, &loc) in &self.by_hash {
            out.write_all(&hash.to_le_bytes())?;
            out.write_all(&loc.pack.to_le_bytes())?;
            out.write_all(&loc.record.to_le_bytes())?;
        }
        Ok(())
    }

    /// Restores an index written by [`to_writer`](Self::to_writer). `Err` unless the
    /// bytes carry the cache magic and a known pack layout: a foreign or stale cache
    /// is rebuilt by walking the source again.
    pub fn from_reader(src: &mut impl Read) -> Result<Self> {
        let mut word = [0u8; 4];
        let mut magic = [0u8; 8];
        src.read_exact(&mut magic)?;
        if &magic != CACHE_MAGIC {
            return Err(Error::Index("the bytes are not a texture index cache".into()));
        }
        src.read_exact(&mut word)?;
        if u32::from_le_bytes(word) != CACHE_FORMAT {
            return Err(Error::Index("the cache's format version differs".into()));
        }
        src.read_exact(&mut word)?;
        let mut packs = Vec::with_capacity(u32::from_le_bytes(word) as usize);
        for _ in 0..u32::from_le_bytes(word) {
            let mut kind = [0u8; 1];
            src.read_exact(&mut kind)?;
            src.read_exact(&mut word)?;
            let Some(layout) = crate::layout::for_version(u32::from_le_bytes(word)) else {
                return Err(Error::Index("the cache's pack layout is not supported".into()));
            };
            match kind[0] {
                0 => {
                    let mut span = [0u8; 8];
                    src.read_exact(&mut span)?;
                    let base = u64::from_le_bytes(span);
                    src.read_exact(&mut span)?;
                    let len = u64::from_le_bytes(span);
                    src.read_exact(&mut word)?;
                    let mut info = vec![0u8; u32::from_le_bytes(word) as usize];
                    src.read_exact(&mut info)?;
                    packs.push(Pack::Plain(PlainPack { info, base, len, layout }));
                }
                1 => {
                    src.read_exact(&mut word)?;
                    let mut entries = vec![0u8; u32::from_le_bytes(word) as usize];
                    src.read_exact(&mut entries)?;
                    packs.push(Pack::Compressed(CompressedPack { entries, layout }));
                }
                _ => return Err(Error::Index("the cache holds an unknown pack kind".into())),
            }
        }
        src.read_exact(&mut word)?;
        let mut by_hash = HashMap::with_capacity(u32::from_le_bytes(word) as usize);
        for _ in 0..u32::from_le_bytes(word) {
            src.read_exact(&mut word)?;
            let hash = u32::from_le_bytes(word);
            src.read_exact(&mut word)?;
            let pack = u32::from_le_bytes(word);
            src.read_exact(&mut word)?;
            by_hash.insert(hash, Location { pack, record: u32::from_le_bytes(word) });
        }
        Ok(Self { packs, by_hash })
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
