//! Texture upload for the vitaGL backend. Ordinary textures go up in their native
//! compressed format with the whole stored mip chain (the GL pool is 32 MiB — decoded
//! RGBA chains for the world's textures do not fit, and uploads start failing as grey
//! and garbled surfaces). Punch-through textures (leaf cards, fences) decode to RGBA8
//! with the alpha threshold baked into the pixels, because `glAlphaTest` does not
//! survive the host's core-profile GL through Vita3K.

use blackbox_gfx::{PixelFormat, RenderBackend, TextureDesc, TextureHandle};
use blackbox_tpk::{AlphaUsage, PixelFormat as TpkFormat, Texture};

/// Uploads `t` with its full mip chain; punch-through textures decode to RGBA8 with the
/// alpha threshold baked (alpha < 128 becomes 0, else 255), so the cut-out needs no
/// alpha-test at draw time.
pub fn upload(backend: &mut dyn RenderBackend, t: &Texture) -> Option<TextureHandle> {
    upload_predecoded(backend, t, None)
}

/// Like [`upload`]; the pre-decoded level 0 is unused (the native path keeps the
/// compressed data, the punch-through path re-decodes every level).
pub fn upload_predecoded(
    backend: &mut dyn RenderBackend,
    t: &Texture,
    _decoded: Option<&[u8]>,
) -> Option<TextureHandle> {
    match (t.alpha_usage, t.format) {
        (AlphaUsage::PunchThrough, _) | (_, TpkFormat::P8 | TpkFormat::Other(_) | TpkFormat::Argb8888) => {
            upload_decoded(backend, t)
        }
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
    if mips.is_empty() {
        return None;
    }
    if mips.len() > 1 {
        let last = mips.len() - 1;
        let tiny = (t.width >> last).max(1) == 1 && (t.height >> last).max(1) == 1;
        if !tiny {
            mips.truncate(1);
        }
    }
    let refs: Vec<&[u8]> = mips.iter().map(|m| &m[..]).collect();
    Some(backend.create_texture(&TextureDesc { label: &t.name, width: t.width, height: t.height, format, mips: refs }))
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
    if mips.len() > 1 {
        let last = mips.len() - 1;
        let tiny = (t.width >> last).max(1) == 1 && (t.height >> last).max(1) == 1;
        if !tiny {
            mips.truncate(1);
        }
    }
    let refs: Vec<&[u8]> = mips.iter().map(|m| &m[..]).collect();
    Some(backend.create_texture(&TextureDesc {
        label: &t.name,
        width: t.width,
        height: t.height,
        format: PixelFormat::Rgba8,
        mips: refs,
    }))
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
        gl_error("texture upload", desc.label, desc.width as i32, desc.height as i32);
    }
    id
}
