//! Texture upload for the vitaGL backend. Textures go up in their native compressed
//! format with the whole stored mip chain: the VRAM pool is 96 MiB, and decoded RGBA
//! chains for the world's 1 100 textures (70 MiB against 54 MiB compressed) do not
//! fit — uploads start failing and objects go missing.
//!
//! Punch-through textures (leaf cards, fences) are cut by `glAlphaFunc` at draw time,
//! which vitaGL's fixed-function shader implements. The host's core-profile GL through
//! Vita3K ignores the alpha test, so there — and there only — the punch-through
//! textures decode to RGBA8 with the threshold baked into the pixels.

use blackbox_gfx::{PixelFormat, RenderBackend, TextureDesc, TextureHandle};
use blackbox_tpk::{AlphaUsage, PixelFormat as TpkFormat, Texture};

/// Whether `glAlphaFunc` cuts fragments on this machine: vitaGL's fixed-function
/// shader applies it on a Vita, while the host's core-profile GL through Vita3K ignores
/// it. Decided once at the first upload. An emulator is known by its pool maths: more
/// VRAM free than the pool holds (Vita3K reports 4095 MiB free of 112 MiB) is
/// impossible on hardware.
fn alpha_test_works() -> bool {
    static WORKS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WORKS.get_or_init(|| unsafe { crate::sys::vglMemTotal(0) >= crate::sys::vglMemFree(0) })
}

/// Uploads `t` with its full mip chain. Punch-through textures stay compressed and are
/// cut by the alpha test at draw time where it works; elsewhere they decode to RGBA8
/// with the threshold baked (alpha < 128 becomes 0, else 255).
pub fn upload(backend: &mut dyn RenderBackend, t: &Texture) -> Option<TextureHandle> {
    upload_predecoded(backend, t, None)
}

/// Top-level byte size above which a texture comes up from its second mip instead:
/// the resident papers' full-size single levels crowded the CDRAM pool out (~96 MiB
/// of papers over a ~70 MiB pool — the drive sat at the shed watermark, streaming one
/// tile load and one unload per frame, at 10 fps). Dropping the top level cuts every
/// resident texture 4x (256x256 BC1 ships as 128x128, 16 KiB); close-up reads one
/// mip blurrier, and the eye takes it at play speeds. The few big, eye-minified
/// papers (ground, cliffs, sky) keep their chain through `MIP_LEVEL0`.
const TOP_LEVEL: usize = 64 * 1024;

/// Applies [`TOP_LEVEL`]: discards a texture's biggest level and halves the dims.
fn drop_top_level(t: &Texture, mips: &mut Vec<Vec<u8>>, width: &mut u32, height: &mut u32) {
    if mips.len() >= 2 && mips[0].len() >= TOP_LEVEL {
        mips.remove(0);
        *width = (t.width >> 1).max(1);
        *height = (t.height >> 1).max(1);
    }
}

/// Like [`upload`]; the pre-decoded level 0 is unused (the native path keeps the
/// compressed data, the punch-through path re-decodes every level).
pub fn upload_predecoded(
    backend: &mut dyn RenderBackend,
    t: &Texture,
    _decoded: Option<&[u8]>,
) -> Option<TextureHandle> {
    let native_dxt = matches!(t.format, TpkFormat::Dxt1 | TpkFormat::Dxt3 | TpkFormat::Dxt5);
    match (t.alpha_usage, t.format) {
        (AlphaUsage::PunchThrough, _) if !native_dxt || !alpha_test_works() => upload_decoded(backend, t),
        (_, TpkFormat::P8 | TpkFormat::Other(_) | TpkFormat::Argb8888) => upload_decoded(backend, t),
        (_, TpkFormat::Dxt1 | TpkFormat::Dxt3 | TpkFormat::Dxt5) => upload_native(backend, t),
    }
}

/// The compressed texture, up as stored. An incomplete chain (the data ends above 1x1)
/// is not mipmap-complete, so it drops to the lone top level and linear sampling instead.
fn upload_native(backend: &mut dyn RenderBackend, t: &Texture) -> Option<TextureHandle> {
    let format = match t.format {
        TpkFormat::Dxt1 => PixelFormat::Bc1,
        TpkFormat::Dxt3 => PixelFormat::Bc2,
        TpkFormat::Dxt5 => PixelFormat::Bc3,
        // Raw RGBA never comes here: Argb8888 is stored BGRA and must re-order through
        // the decoder, a raw upload swaps the paint's red and blue.
        _ => return None,
    };
    // The world shader of the original multiplies the texture by 2 times the light;
    // the fixed-function pipeline only offers texture times light, so the pictures go
    // up with their colour blocks scaled by 2 (see blackbox-tpk::gain).
    // A chain that stops above 1x1 (grass 256x1024 ships 6 of its 11 levels) is not
    // mipmap-complete: vitaGL rejects the filter, the texture drew with one level and
    // no minification — the distant streaks. The missing tail is synthesized: decode
    // the last shipped level, halve it down to 1x1, re-encode each tail level.
    let full = blackbox_tpk::full_mip_count(t.width, t.height);
    let mut mips: Vec<Vec<u8>> = Vec::new();
    for level in 0..t.mip_levels {
        let Some(mut data) = t.mip(level).map(<[u8]>::to_vec) else { break };
        blackbox_tpk::scale_dxt_colour(t.format, &mut data, 200);
        mips.push(data);
        let w = (t.width >> level).max(1);
        let h = (t.height >> level).max(1);
        if w == 1 && h == 1 {
            break;
        }
    }
    // vitaGL sizes every level > 0 off the texture's stored chain: each one
    // reallocates the CDRAM block and re-copies the chain. A realloc that fails under
    // VRAM pressure falls into a NULL memcpy inside vitaGL and corrupts the heap
    // (random crashes mid-drive). Two more constraints shape the policy:
    // - Streaming keeps the pool near full, so a free-memory gate never opens; a size
    //   gate decides instead. Level 0 at 128 KiB up — the ground, grass, cliff and sky
    //   papers the eye actually minifies — takes the chain (~88 section textures,
    //   +11 MiB); everything else stays the lone top level.
    // - An INCOMPLETE chain samples black past its last level (the sky dome went
    //   black above the horizon): a gated texture's missing tail is synthesized down
    //   to 1x1, making the chain complete.
    // - DXT1 punch-through textures stay out of the gate: the tail's decoder has no DXT1
    //   1-bit alpha, so the synthesized levels would turn the fence's holes black. DXT3/5
    //   cut-outs (foliage, fences) carry real alpha and keep the chain, which removes the
    //   speckled, broken branches the single-level sampling produced at distance.
    const MIP_LEVEL0: usize = 128 * 1024;
    let punch_dxt1 = t.alpha_usage == AlphaUsage::PunchThrough && t.format == TpkFormat::Dxt1;
    let cutout = t.alpha_usage == AlphaUsage::PunchThrough && !punch_dxt1;
    let big = !punch_dxt1 && (mips[0].len() >= MIP_LEVEL0 || cutout);
    let mut width = t.width;
    let mut height = t.height;
    if !big {
        // One level only; when the full-size level is a pool hog it comes up from the
        // second mip instead (see `TOP_LEVEL`), so the texture ships half-sized.
        if mips.len() >= 2 && mips[0].len() >= TOP_LEVEL {
            mips.remove(0);
            width = (t.width >> 1).max(1);
            height = (t.height >> 1).max(1);
        }
        mips.truncate(1);
    }
    if big && mips.len() < full as usize {
        let format = match format {
            PixelFormat::Bc1 => blackbox_tpk::PixelFormat::Dxt1,
            PixelFormat::Bc2 => blackbox_tpk::PixelFormat::Dxt3,
            PixelFormat::Bc3 => blackbox_tpk::PixelFormat::Dxt5,
            _ => return None,
        };
        let last = mips.len() - 1;
        let level_no = last as u32;
        let (w, h) = ((t.width >> level_no).max(1), (t.height >> level_no).max(1));
        if let Some(last_rgba) = blackbox_tpk::decode_mip_rgba8(t, level_no) {
            // The decoded RGBA is raw (the gain is a DXT-block transform applied to
            // the shipped levels only); every encoded tail level gains itself below.
            let mut level = blackbox_tpk::Level { width: w, height: h, rgba: last_rgba };
            // vitaGL's internal DXT path crashes on levels narrower than one block
            // (its stb compressor sees width 1 or 2): the tail stops at the last
            // level that is a full 4x4 block or bigger.
            while level.width > 4 || level.height > 4 {
                level = blackbox_tpk::halve(&level);
                if level.width < 4 || level.height < 4 {
                    break;
                }
                let Some(mut bytes) = blackbox_tpk::encode_level(format, &level) else { break };
                blackbox_tpk::scale_dxt_colour(t.format, &mut bytes, 200);
                mips.push(bytes);
            }
        }
    }
    if mips.is_empty() {
        return None;
    }
    let refs: Vec<&[u8]> = mips.iter().map(|m| &m[..]).collect();
    Some(backend.create_texture(&TextureDesc { label: &t.name, width, height, format, mips: refs }))
}

/// Punch-through and exotic formats decode to RGBA8, the alpha threshold baked into
/// every level.
fn upload_decoded(backend: &mut dyn RenderBackend, t: &Texture) -> Option<TextureHandle> {
    let punch = t.alpha_usage == AlphaUsage::PunchThrough;
    let mut mips: Vec<Vec<u8>> = Vec::new();
    for level in 0..t.mip_levels {
        let Some(mut rgba) = blackbox_tpk::decode_mip_rgba8(t, level) else {
            break;
        };
        if punch {
            for p in rgba.as_chunks_mut::<4>().0 {
                p[3] = if p[3] < 128 { 0 } else { 255 };
            }
        }
        // The same 2x the world shader applies (see upload_native).
        for p in rgba.as_chunks_mut::<4>().0 {
            p[0] = p[0].saturating_add(p[0]);
            p[1] = p[1].saturating_add(p[1]);
            p[2] = p[2].saturating_add(p[2]);
        }
        mips.push(rgba);
        let w = (t.width >> level).max(1);
        let h = (t.height >> level).max(1);
        if w == 1 && h == 1 {
            break;
        }
    }
    if mips.is_empty() {
        return None;
    }
    let mut width = t.width;
    let mut height = t.height;
    drop_top_level(t, &mut mips, &mut width, &mut height);
    if mips.len() > 1 {
        let last = mips.len() - 1;
        let tiny = (width >> last).max(1) == 1 && (height >> last).max(1) == 1;
        if !tiny {
            mips.truncate(1);
        }
    }
    let refs: Vec<&[u8]> = mips.iter().map(|m| &m[..]).collect();
    Some(backend.create_texture(&TextureDesc { label: &t.name, width, height, format: PixelFormat::Rgba8, mips: refs }))
}

/// The GL error of the last call, named, or `None` for `GL_NO_ERROR`. Uploads run in a
/// tight startup burst, so failures are logged — a silent one leaves the texture black
/// or garbled and nobody would know why.
pub fn gl_error(context: &str, label: &str, w: i32, h: i32) -> Option<&'static str> {
    let names = [
        (0x0500, "GL_INVALID_ENUM"),
        (0x0501, "GL_INVALID_VALUE"),
        (0x0502, "GL_INVALID_OPERATION"),
        (0x0503, "GL_STACK_OVERFLOW"),
        (0x0504, "GL_STACK_UNDERFLOW"),
        (0x0505, "GL_OUT_OF_MEMORY"),
    ];
    let code = unsafe { crate::sys::glGetError() };
    if code == 0 {
        return None;
    }
    let name = names.iter().find(|&&(c, _)| c == code).map_or("?", |&(_, n)| n);
    crate::log!("[NFSMW-VITA] GL {name} at {context} for {label} {w}x{h}");
    Some(name)
}

/// Uploads `desc` to a fresh GL texture: every mip level it carries, mipmapped sampling.
/// Compressed levels pass the exact block-grid byte size — the stored slice should
/// already match it, and a mismatched size crashes the host driver.
pub fn upload_gl(desc: &TextureDesc<'_>) -> u32 {
    let mut id = 0u32;
    unsafe {
        crate::sys::glGenTextures(1, &mut id);
        crate::sys::glBindTexture(crate::sys::GL_TEXTURE_2D, id);

        crate::sys::glTexParameteri(
            crate::sys::GL_TEXTURE_2D,
            crate::sys::GL_TEXTURE_MIN_FILTER,
            if desc.mips.len() > 1 { crate::sys::GL_LINEAR_MIPMAP_LINEAR } else { crate::sys::GL_LINEAR },
        );
        crate::sys::glTexParameteri(
            crate::sys::GL_TEXTURE_2D,
            crate::sys::GL_TEXTURE_MAG_FILTER,
            crate::sys::GL_LINEAR,
        );
        crate::sys::glTexParameteri(crate::sys::GL_TEXTURE_2D, crate::sys::GL_TEXTURE_WRAP_S, crate::sys::GL_REPEAT);
        crate::sys::glTexParameteri(crate::sys::GL_TEXTURE_2D, crate::sys::GL_TEXTURE_WRAP_T, crate::sys::GL_REPEAT);
        // The GPU has no anisotropic filtering (vitaGL ignores it), so grazed surfaces —
        // treeline panoramas, slopes — smear into stripes at the coarsest mip. A sharp
        // LOD bias pulls the mip selection back toward the detailed levels. vitaGL's
        // glTexParameteri takes the bias in raw units (it adds its own +31 GXM offset);
        // a fixed-point value here overflows the 6-bit field and corrupts the texture.
        if desc.mips.len() > 1 {
            crate::sys::glTexParameteri(crate::sys::GL_TEXTURE_2D, crate::sys::GL_TEXTURE_LOD_BIAS, -2);
        }

        let mut w = desc.width as i32;
        let mut h = desc.height as i32;
        for (level, mip_data) in desc.mips.iter().enumerate() {
            let level = level as i32;
            let block = |bytes: i32| (w + 3) / 4 * (h + 3) / 4 * bytes;
            match desc.format {
                PixelFormat::Bc1 => crate::sys::glCompressedTexImage2D(
                    crate::sys::GL_TEXTURE_2D,
                    level,
                    crate::sys::GL_COMPRESSED_RGB_S3TC_DXT1_EXT,
                    w,
                    h,
                    0,
                    block(8),
                    mip_data.as_ptr() as *const _,
                ),
                PixelFormat::Bc2 => crate::sys::glCompressedTexImage2D(
                    crate::sys::GL_TEXTURE_2D,
                    level,
                    crate::sys::GL_COMPRESSED_RGBA_S3TC_DXT3_EXT,
                    w,
                    h,
                    0,
                    block(16),
                    mip_data.as_ptr() as *const _,
                ),
                PixelFormat::Bc3 => crate::sys::glCompressedTexImage2D(
                    crate::sys::GL_TEXTURE_2D,
                    level,
                    crate::sys::GL_COMPRESSED_RGBA_S3TC_DXT5_EXT,
                    w,
                    h,
                    0,
                    block(16),
                    mip_data.as_ptr() as *const _,
                ),
                PixelFormat::Rgba8 => crate::sys::glTexImage2D(
                    crate::sys::GL_TEXTURE_2D,
                    level,
                    crate::sys::GL_RGBA as i32,
                    w,
                    h,
                    0,
                    crate::sys::GL_RGBA,
                    crate::sys::GL_UNSIGNED_BYTE,
                    mip_data.as_ptr() as *const _,
                ),
            }
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }
    }
    id
}
