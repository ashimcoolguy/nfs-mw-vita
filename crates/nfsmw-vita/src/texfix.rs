//! Texture upload for the vitaGL backend: punch-through alpha is baked into the pixels,
//! because `glAlphaTest` does not survive the host's core-profile GL through Vita3K, and
//! every texture keeps its mip chain, because a lone top mip shimmers and smears.

use blackbox_gfx::{PixelFormat, RenderBackend, TextureDesc, TextureHandle};
use blackbox_tpk::{AlphaUsage, Texture};

/// Uploads `t` with its full mip chain; punch-through textures decode to RGBA8 with the
/// alpha threshold baked (alpha < 128 becomes 0, else 255), so the cut-out needs no
/// alpha-test at draw time.
pub fn upload(backend: &mut dyn RenderBackend, t: &Texture) -> Option<TextureHandle> {
    upload_predecoded(backend, t, None)
}

/// Like [`upload`], with the RGBA8 the loader already decoded as level 0.
pub fn upload_predecoded(
    backend: &mut dyn RenderBackend,
    t: &Texture,
    decoded: Option<&[u8]>,
) -> Option<TextureHandle> {
    if t.alpha_usage != AlphaUsage::PunchThrough {
        return blackbox_scene::upload_texture_predecoded(backend, t, decoded);
    }
    // Bake the cut-out into every level of the chain (decode each, threshold alpha).
    let count = (0..t.mip_levels.min(32)).take_while(|&level| t.mip(level).is_some()).count();
    if count == 0 {
        return None;
    }
    let mut mips = Vec::with_capacity(count);
    for level in 0..count {
        let mut rgba = blackbox_tpk::decode_mip_rgba8(t, level as u32)?;
        for p in rgba.as_chunks_mut::<4>().0 {
            p[3] = if p[3] < 128 { 0 } else { 255 };
        }
        mips.push(rgba);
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

/// Uploads `desc` to a fresh GL texture. RGBA8 gets its whole mip chain with mipmapped
/// sampling; compressed formats get level 0 only — the host rejects compressed uploads
/// of the small levels (their sizes leave the 4×4 block grid), so those sample linear.
pub fn upload_gl(desc: &TextureDesc<'_>) -> u32 {
    let mut id = 0u32;
    unsafe {
        crate::sys::glGenTextures(1, &mut id);
        crate::sys::glBindTexture(crate::sys::GL_TEXTURE_2D, id);

        let chain = desc.format == PixelFormat::Rgba8 && desc.mips.len() > 1;
        crate::sys::glTexParameteri(
            crate::sys::GL_TEXTURE_2D,
            crate::sys::GL_TEXTURE_MIN_FILTER,
            if chain { crate::sys::GL_LINEAR_MIPMAP_LINEAR } else { crate::sys::GL_LINEAR },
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
            if level > 0 && desc.format != PixelFormat::Rgba8 {
                break;
            }
            let level = level as i32;
            match desc.format {
                PixelFormat::Bc1 => crate::sys::glCompressedTexImage2D(
                    crate::sys::GL_TEXTURE_2D,
                    level,
                    crate::sys::GL_COMPRESSED_RGB_S3TC_DXT1_EXT,
                    w,
                    h,
                    0,
                    mip_data.len() as i32,
                    mip_data.as_ptr() as *const _,
                ),
                PixelFormat::Bc2 => crate::sys::glCompressedTexImage2D(
                    crate::sys::GL_TEXTURE_2D,
                    level,
                    crate::sys::GL_COMPRESSED_RGBA_S3TC_DXT3_EXT,
                    w,
                    h,
                    0,
                    mip_data.len() as i32,
                    mip_data.as_ptr() as *const _,
                ),
                PixelFormat::Bc3 => crate::sys::glCompressedTexImage2D(
                    crate::sys::GL_TEXTURE_2D,
                    level,
                    crate::sys::GL_COMPRESSED_RGBA_S3TC_DXT5_EXT,
                    w,
                    h,
                    0,
                    mip_data.len() as i32,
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
