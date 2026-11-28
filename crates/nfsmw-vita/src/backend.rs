//! VitaGL implementation of `blackbox_gfx::RenderBackend`.

use std::collections::HashMap;
use std::ffi::c_void;

use blackbox_gfx::{
    BackendInfo, Capabilities, CaptureId, DrawRange, EffectLayer, Environment, FrameParams,
    FrameStatus, GlossyMaterial, GlossyMaterialHandle, GraphicsApi, GraphicsSettings,
    Instance, LightingRig, MeshDesc, MeshHandle, PixelFormat, RenderBackend, RenderError,
    RenderStats, Resolved, RgbaImage, TextureDesc, TextureHandle, UiLayer, UiTextureId,
    UiTexturePatch,
};

use crate::sys;

#[derive(Debug)]
struct VitaTexture {
    gl_id: u32,
    width: u32,
    height: u32,
}

#[derive(Debug)]
struct VitaMesh {
    vbo: u32,
    ibo: u32,
    draws: Vec<DrawRange>,
    indices_count: usize,
}

pub struct VitaGlBackend {
    info: BackendInfo,
    caps: Capabilities,
    settings: GraphicsSettings,
    textures: Vec<Option<VitaTexture>>,
    meshes: Vec<Option<VitaMesh>>,
    redirects: HashMap<TextureHandle, TextureHandle>,
    white_texture: u32,
    vsync: bool,
    width: u32,
    height: u32,
}

impl VitaGlBackend {
    pub fn new(width: u32, height: u32) -> Self {
        let info = BackendInfo {
            renderer: "vitagl",
            api: GraphicsApi::Gl,
            adapter: "SGX543MP4+".to_string(),
            driver: "VitaGL".to_string(),
        };

        let mut caps = Capabilities::baseline("vitagl", GraphicsApi::Gl);
        caps.compressed_bc = true;

        let settings = GraphicsSettings::default();

        // Create 16x16 solid white fallback texture
        let mut white_tex = 0u32;
        unsafe {
            sys::glGenTextures(1, &mut white_tex);
            sys::glBindTexture(sys::GL_TEXTURE_2D, white_tex);
            sys::glTexParameteri(sys::GL_TEXTURE_2D, sys::GL_TEXTURE_MIN_FILTER, sys::GL_NEAREST);
            sys::glTexParameteri(sys::GL_TEXTURE_2D, sys::GL_TEXTURE_MAG_FILTER, sys::GL_NEAREST);
            sys::glTexParameteri(sys::GL_TEXTURE_2D, sys::GL_TEXTURE_WRAP_S, sys::GL_CLAMP_TO_EDGE);
            sys::glTexParameteri(sys::GL_TEXTURE_2D, sys::GL_TEXTURE_WRAP_T, sys::GL_CLAMP_TO_EDGE);
            let white_pixels = [0xFFu8; 16 * 16 * 4];
            sys::glTexImage2D(
                sys::GL_TEXTURE_2D,
                0,
                sys::GL_RGBA as i32,
                16,
                16,
                0,
                sys::GL_RGBA,
                sys::GL_UNSIGNED_BYTE,
                white_pixels.as_ptr() as *const _,
            );
        }

        Self {
            info,
            caps,
            settings,
            textures: Vec::new(),
            meshes: Vec::new(),
            redirects: HashMap::new(),
            white_texture: white_tex,
            vsync: true,
            width,
            height,
        }
    }
}

impl RenderBackend for VitaGlBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn capabilities(&self) -> &Capabilities {
        &self.caps
    }

    fn resize(&mut self, size: [u32; 2]) {
        self.width = size[0];
        self.height = size[1];
        unsafe {
            sys::glViewport(0, 0, self.width as i32, self.height as i32);
        }
    }

    fn surface_size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    fn set_vsync(&mut self, vsync: bool) {
        self.vsync = vsync;
    }

    fn apply_graphics(&mut self, requested: &GraphicsSettings) -> Resolved {
        let resolved = blackbox_gfx::resolve(requested, &self.caps);
        self.settings = resolved.effective;
        resolved
    }

    fn graphics(&self) -> &GraphicsSettings {
        &self.settings
    }

    fn render_size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    fn create_texture(&mut self, desc: &TextureDesc<'_>) -> TextureHandle {
        let mut id = 0u32;
        unsafe {
            sys::glGenTextures(1, &mut id);
            sys::glBindTexture(sys::GL_TEXTURE_2D, id);

            sys::glTexParameteri(sys::GL_TEXTURE_2D, sys::GL_TEXTURE_MIN_FILTER, sys::GL_LINEAR);
            sys::glTexParameteri(sys::GL_TEXTURE_2D, sys::GL_TEXTURE_MAG_FILTER, sys::GL_LINEAR);
            sys::glTexParameteri(sys::GL_TEXTURE_2D, sys::GL_TEXTURE_WRAP_S, sys::GL_REPEAT);
            sys::glTexParameteri(sys::GL_TEXTURE_2D, sys::GL_TEXTURE_WRAP_T, sys::GL_REPEAT);

            // Upload top mip level 0 (instantaneous upload without mipchain reallocations)
            if let Some(&mip_data) = desc.mips.first() {
                let w = desc.width as i32;
                let h = desc.height as i32;
                match desc.format {
                    PixelFormat::Bc1 => {
                        sys::glCompressedTexImage2D(
                            sys::GL_TEXTURE_2D,
                            0,
                            sys::GL_COMPRESSED_RGB_S3TC_DXT1_EXT,
                            w,
                            h,
                            0,
                            mip_data.len() as i32,
                            mip_data.as_ptr() as *const _,
                        );
                    }
                    PixelFormat::Bc2 => {
                        sys::glCompressedTexImage2D(
                            sys::GL_TEXTURE_2D,
                            0,
                            sys::GL_COMPRESSED_RGBA_S3TC_DXT3_EXT,
                            w,
                            h,
                            0,
                            mip_data.len() as i32,
                            mip_data.as_ptr() as *const _,
                        );
                    }
                    PixelFormat::Bc3 => {
                        sys::glCompressedTexImage2D(
                            sys::GL_TEXTURE_2D,
                            0,
                            sys::GL_COMPRESSED_RGBA_S3TC_DXT5_EXT,
                            w,
                            h,
                            0,
                            mip_data.len() as i32,
                            mip_data.as_ptr() as *const _,
                        );
                    }
                    PixelFormat::Rgba8 => {
                        sys::glTexImage2D(
                            sys::GL_TEXTURE_2D,
                            0,
                            sys::GL_RGBA as i32,
                            w,
                            h,
                            0,
                            sys::GL_RGBA,
                            sys::GL_UNSIGNED_BYTE,
                            mip_data.as_ptr() as *const _,
                        );
                    }
                }
            }
        }

        let handle_idx = self.textures.len();
        self.textures.push(Some(VitaTexture {
            gl_id: id,
            width: desc.width,
            height: desc.height,
        }));
        TextureHandle::from_raw(handle_idx)
    }

    fn destroy_texture(&mut self, handle: TextureHandle) {
        if let Some(tex) = self.textures.get_mut(handle.raw()).and_then(|t| t.take()) {
            unsafe {
                sys::glDeleteTextures(1, &tex.gl_id);
            }
        }
        self.redirects.remove(&handle);
    }

    fn redirect_texture(&mut self, from: TextureHandle, to: Option<TextureHandle>) {
        if let Some(to_handle) = to {
            self.redirects.insert(from, to_handle);
        } else {
            self.redirects.remove(&from);
        }
    }

    fn create_mesh(&mut self, desc: &MeshDesc<'_>) -> MeshHandle {
        let mut vbo = 0u32;
        let mut ibo = 0u32;

        unsafe {
            sys::glGenBuffers(1, &mut vbo);
            sys::glBindBuffer(sys::GL_ARRAY_BUFFER, vbo);

            // Swap BGRA to RGBA for standard GL color attribute
            let mut vertices = desc.vertices.to_vec();
            for v in &mut vertices {
                v.color_bgra.swap(0, 2);
            }

            sys::glBufferData(
                sys::GL_ARRAY_BUFFER,
                (vertices.len() * std::mem::size_of::<blackbox_gfx::Vertex>()) as isize,
                vertices.as_ptr() as *const _,
                sys::GL_STATIC_DRAW,
            );

            // Bake base_vertex into indices so glDrawElements indexes correct vertices without GL_ARB_draw_elements_base_vertex
            let mut indices = desc.indices.to_vec();
            for draw in &desc.draws {
                if draw.base_vertex != 0 {
                    let start = draw.first_index as usize;
                    let end = (draw.first_index + draw.index_count) as usize;
                    if end <= indices.len() {
                        for idx in &mut indices[start..end] {
                            *idx = ((*idx as i32) + draw.base_vertex) as u16;
                        }
                    }
                }
            }

            sys::glGenBuffers(1, &mut ibo);
            sys::glBindBuffer(sys::GL_ELEMENT_ARRAY_BUFFER, ibo);
            sys::glBufferData(
                sys::GL_ELEMENT_ARRAY_BUFFER,
                (indices.len() * std::mem::size_of::<u16>()) as isize,
                indices.as_ptr() as *const _,
                sys::GL_STATIC_DRAW,
            );

            sys::glBindBuffer(sys::GL_ARRAY_BUFFER, 0);
            sys::glBindBuffer(sys::GL_ELEMENT_ARRAY_BUFFER, 0);
        }

        let handle_idx = self.meshes.len();
        self.meshes.push(Some(VitaMesh {
            vbo,
            ibo,
            draws: desc.draws.clone(),
            indices_count: desc.indices.len(),
        }));
        MeshHandle::from_raw(handle_idx)
    }

    fn destroy_mesh(&mut self, handle: MeshHandle) {
        if let Some(mesh) = self.meshes.get_mut(handle.raw()).and_then(|m| m.take()) {
            unsafe {
                sys::glDeleteBuffers(1, &mesh.vbo);
                sys::glDeleteBuffers(1, &mesh.ibo);
            }
        }
    }

    fn create_glossy_material(&mut self, _material: &GlossyMaterial) -> GlossyMaterialHandle {
        GlossyMaterialHandle::from_raw(1)
    }

    fn destroy_glossy_material(&mut self, _handle: GlossyMaterialHandle) {}

    fn set_lighting_rig(&mut self, _rig: &LightingRig) {}

    fn set_environment(&mut self, _environment: Environment<'_>) {}

    fn set_effects(&mut self, _layer: &EffectLayer) {}

    fn update_ui_texture(&mut self, _patch: &UiTexturePatch<'_>) {}

    fn free_ui_texture(&mut self, _id: UiTextureId) {}

    fn set_ui_layer(&mut self, _layer: UiLayer) {}

    fn render(&mut self, frame: &FrameParams, instances: &[Instance]) -> Result<FrameStatus, RenderError> {
        unsafe {
            sys::glClearColor(
                frame.clear_color[0],
                frame.clear_color[1],
                frame.clear_color[2],
                1.0,
            );
            sys::glClear(sys::GL_COLOR_BUFFER_BIT | sys::GL_DEPTH_BUFFER_BIT);

            sys::glEnable(sys::GL_DEPTH_TEST);
            sys::glDepthFunc(sys::GL_LEQUAL);
            sys::glDepthMask(1);

            // Projection matrix
            sys::glMatrixMode(sys::GL_PROJECTION);
            let proj = match frame.projection {
                blackbox_gfx::Projection::PerspectiveInfiniteReverse { fov_y, aspect, near } => {
                    glam::camera::rh::proj::opengl::perspective(fov_y, aspect, near, 2000.0)
                }
                blackbox_gfx::Projection::Identity => glam::Mat4::IDENTITY,
            };
            sys::glLoadMatrixf(proj.to_cols_array().as_ptr());

            // Lighting
            sys::glDisable(sys::GL_COLOR_MATERIAL);

            // Set up lighting in view space (after applying view to MODELVIEW)
            sys::glMatrixMode(sys::GL_MODELVIEW);
            sys::glLoadMatrixf(frame.view.to_cols_array().as_ptr());

            let global_ambient = [0.0f32, 0.0f32, 0.0f32, 1.0f32];
            sys::glLightModelfv(sys::GL_LIGHT_MODEL_AMBIENT, global_ambient.as_ptr());

            let light_pos = [-frame.light_dir.x, -frame.light_dir.y, -frame.light_dir.z, 0.0f32];
            sys::glLightfv(sys::GL_LIGHT0, sys::GL_POSITION, light_pos.as_ptr());
            let light_diffuse = [0.85f32, 0.85f32, 0.85f32, 1.0f32];
            let light_ambient = [0.35f32, 0.35f32, 0.38f32, 1.0f32];
            let light_specular = [0.50f32, 0.50f32, 0.50f32, 1.0f32];
            sys::glLightfv(sys::GL_LIGHT0, sys::GL_DIFFUSE, light_diffuse.as_ptr());
            sys::glLightfv(sys::GL_LIGHT0, sys::GL_AMBIENT, light_ambient.as_ptr());
            sys::glLightfv(sys::GL_LIGHT0, sys::GL_SPECULAR, light_specular.as_ptr());

            // Fog disabled to prevent runtime FFP shader recompilation stalls and preserve clear view
            sys::glDisable(sys::GL_FOG);

            sys::glEnable(sys::GL_TEXTURE_2D);

            let stride = std::mem::size_of::<blackbox_gfx::Vertex>() as i32;

            for instance in instances {
                let mesh_idx = instance.mesh.raw();
                let Some(Some(mesh)) = self.meshes.get(mesh_idx) else {
                    continue;
                };

                let modelview = frame.view * instance.transform;
                sys::glMatrixMode(sys::GL_MODELVIEW);
                sys::glLoadMatrixf(modelview.to_cols_array().as_ptr());

                sys::glBindBuffer(sys::GL_ARRAY_BUFFER, mesh.vbo);
                sys::glBindBuffer(sys::GL_ELEMENT_ARRAY_BUFFER, mesh.ibo);

                sys::glEnableClientState(sys::GL_VERTEX_ARRAY);
                sys::glVertexPointer(3, sys::GL_FLOAT, stride, 0 as *const _);

                // The world's baked texture shading draws full-bright (emission 1) without the
                // vertices' occlusion bytes; the car keeps its baked shading, except lit lamps,
                // whose Prelit draws are unlit too.
                sys::glColor4f(1.0, 1.0, 1.0, 1.0);
                let full_bright = instance.emission >= 1.0
                    || mesh.draws.iter().any(|d| d.shading == blackbox_gfx::Shading::Prelit);
                if full_bright {
                    sys::glDisableClientState(sys::GL_COLOR_ARRAY);
                } else {
                    sys::glEnableClientState(sys::GL_COLOR_ARRAY);
                    sys::glColorPointer(4, sys::GL_UNSIGNED_BYTE, stride, 24 as *const _);
                }

                sys::glEnableClientState(sys::GL_TEXTURE_COORD_ARRAY);
                sys::glTexCoordPointer(2, sys::GL_FLOAT, stride, 28 as *const _);

                for draw in &mesh.draws {
                    // Texture lookup with redirection
                    let actual_handle = draw.texture.map(|h| {
                        self.redirects.get(&h).copied().unwrap_or(h)
                    });
                    let tex_id = actual_handle
                        .and_then(|h| self.textures.get(h.raw()).and_then(|t| t.as_ref()))
                        .map(|t| t.gl_id)
                        .unwrap_or(self.white_texture);

                    sys::glEnable(sys::GL_TEXTURE_2D);
                    sys::glBindTexture(sys::GL_TEXTURE_2D, tex_id);

                    if matches!(draw.blend, blackbox_gfx::BlendMode::AlphaBlend | blackbox_gfx::BlendMode::AlphaOverlay) {
                        let mat_diff = [0.60f32, 0.65f32, 0.70f32, 0.50f32];
                        let mat_amb = [0.40f32, 0.45f32, 0.50f32, 0.50f32];
                        let mat_spec = [0.90f32, 0.90f32, 0.90f32, 1.0f32];
                        sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_DIFFUSE, mat_diff.as_ptr());
                        sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_AMBIENT, mat_amb.as_ptr());
                        sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_SPECULAR, mat_spec.as_ptr());
                        sys::glMaterialf(sys::GL_FRONT_AND_BACK, sys::GL_SHININESS, 64.0);
                    } else {
                        let mat_diff = [1.0f32, 1.0f32, 1.0f32, 1.0f32];
                        let mat_amb = [0.55f32, 0.55f32, 0.58f32, 1.0f32];
                        let mat_spec = [0.35f32, 0.35f32, 0.35f32, 1.0f32];
                        sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_DIFFUSE, mat_diff.as_ptr());
                        sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_AMBIENT, mat_amb.as_ptr());
                        sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_SPECULAR, mat_spec.as_ptr());
                        sys::glMaterialf(sys::GL_FRONT_AND_BACK, sys::GL_SHININESS, 20.0);
                    }

                    // Blend mode
                    match draw.blend {
                        blackbox_gfx::BlendMode::Opaque => {
                            sys::glDisable(sys::GL_BLEND);
                            sys::glDisable(sys::GL_ALPHA_TEST);
                            sys::glDepthMask(1);
                        }
                        blackbox_gfx::BlendMode::AlphaTest => {
                            sys::glDisable(sys::GL_BLEND);
                            sys::glEnable(sys::GL_ALPHA_TEST);
                            sys::glAlphaFunc(sys::GL_GREATER, 0.5);
                            sys::glDepthMask(1);
                        }
                        blackbox_gfx::BlendMode::AlphaBlend | blackbox_gfx::BlendMode::AlphaOverlay => {
                            sys::glEnable(sys::GL_BLEND);
                            sys::glBlendFunc(sys::GL_SRC_ALPHA, sys::GL_ONE_MINUS_SRC_ALPHA);
                            sys::glDisable(sys::GL_ALPHA_TEST);
                            sys::glDepthMask(0);
                        }
                        blackbox_gfx::BlendMode::Additive => {
                            sys::glEnable(sys::GL_BLEND);
                            sys::glBlendFunc(sys::GL_SRC_ALPHA, sys::GL_ONE);
                            sys::glDisable(sys::GL_ALPHA_TEST);
                            sys::glDepthMask(0);
                        }
                        blackbox_gfx::BlendMode::Subtractive => {
                            sys::glEnable(sys::GL_BLEND);
                            sys::glBlendFunc(sys::GL_ZERO, sys::GL_ONE_MINUS_SRC_COLOR);
                            sys::glDisable(sys::GL_ALPHA_TEST);
                            sys::glDepthMask(0);
                        }
                    }

                    // Face culling
                    if draw.two_sided {
                        sys::glDisable(sys::GL_CULL_FACE);
                    } else {
                        sys::glEnable(sys::GL_CULL_FACE);
                        sys::glCullFace(sys::GL_BACK);
                    }

                    // Disable dynamic lighting to avoid VitaGL FFP shader recompiler normal-pack rainbow artifacts
                    sys::glDisable(sys::GL_LIGHTING);

                    let index_offset = (draw.first_index as usize * 2) as *const c_void;
                    sys::glDrawElements(
                        sys::GL_TRIANGLES,
                        draw.index_count as i32,
                        sys::GL_UNSIGNED_SHORT,
                        index_offset,
                    );
                }

                sys::glDisableClientState(sys::GL_VERTEX_ARRAY);
                sys::glDisableClientState(sys::GL_COLOR_ARRAY);
                sys::glDisableClientState(sys::GL_TEXTURE_COORD_ARRAY);
            }

            sys::glBindBuffer(sys::GL_ARRAY_BUFFER, 0);
            sys::glBindBuffer(sys::GL_ELEMENT_ARRAY_BUFFER, 0);
            sys::glDepthMask(1);

            sys::vglSwapBuffers(if self.vsync { 1 } else { 0 });
        }

        Ok(FrameStatus::Presented)
    }

    fn request_capture(
        &mut self,
        _size: [u32; 2],
        _frame: &FrameParams,
        _instances: &[Instance],
    ) -> Result<CaptureId, RenderError> {
        Err(RenderError::Device("captures not supported on PS Vita".into()))
    }

    fn poll_capture(&mut self, _id: CaptureId) -> Option<Result<RgbaImage, RenderError>> {
        None
    }

    fn stats(&self) -> RenderStats {
        RenderStats {
            meshes: self.meshes.iter().filter(|m| m.is_some()).count(),
            textures: self.textures.iter().filter(|t| t.is_some()).count(),
            effect_capacities: [0, 0],
            streak_capacity: 0,
        }
    }
}
