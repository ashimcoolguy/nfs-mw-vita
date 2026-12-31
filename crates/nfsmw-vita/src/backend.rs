//! VitaGL implementation of `blackbox_gfx::RenderBackend`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use blackbox_gfx::{
    BackendInfo, BlendMode, Capabilities, CaptureId, DrawRange, EffectLayer, Environment, FrameParams, FrameStatus,
    GlossyMaterial, GlossyMaterialHandle, GraphicsApi, GraphicsSettings, Instance, LightingRig, MeshDesc, MeshHandle,
    PixelFormat, RenderBackend, RenderError, RenderStats, Resolved, RgbaImage, TextureDesc, TextureHandle, UiLayer,
    UiTextureId, UiTexturePatch,
};

use blackbox_scene::{Aabb, Frustum};

use crate::sys;

/// Draw calls issued during the last `render` (the distance cull's effect shows here).
static DRAWN: AtomicUsize = AtomicUsize::new(0);
static BACKDROPS: AtomicUsize = AtomicUsize::new(0);
static BACKDROP_DRAWS: AtomicUsize = AtomicUsize::new(0);

/// The last frame's draw-call count, for diagnostics logging.
/// Instances drawn in the backdrop pass last frame (sky domes, panoramas): 0 means
/// the background layer never rendered and the screen shows the clear colour.
pub fn last_frame_backdrops() -> usize {
    BACKDROPS.load(Ordering::Relaxed)
}

/// Draw calls issued in the backdrop pass last frame.
pub fn last_frame_backdrop_draws() -> usize {
    BACKDROP_DRAWS.load(Ordering::Relaxed)
}

pub fn last_frame_drawn() -> usize {
    DRAWN.load(Ordering::Relaxed)
}

/// Drains the error queue left at the end of a frame, counting what it swallowed: an
/// error raised mid-frame would otherwise surface at the next texture upload and blame
/// the wrong asset. Logged sparingly.
pub fn drain_errors() {
    static FRAMES: AtomicUsize = AtomicUsize::new(0);
    let mut n = 0;
    while unsafe { sys::glGetError() } != 0 {
        n += 1;
    }
    if n > 0 && FRAMES.fetch_add(1, Ordering::Relaxed) % 600 == 0 {
        crate::log!("[NFSMW-VITA] frame swallowed {n} queued GL errors");
    }
}

#[derive(Debug)]
struct VitaTexture {
    gl_id: u32,
    width: u32,
    height: u32,
}

#[derive(Debug)]
struct VitaMesh {
    label: String,
    vbo: u32,
    ibo: u32,
    /// Bounds sphere of the vertex data (center, radius), for the distance cull.
    center: [f32; 3],
    radius: f32,
    draws: Vec<DrawRange>,
    indices_count: usize,
    /// Background layer (the `PAN_*` panoramas): drawn without depth write, so world
    /// geometry in front always wins whatever the draw order.
    backdrop: bool,
}

pub struct VitaGlBackend {
    info: BackendInfo,
    caps: Capabilities,
    settings: GraphicsSettings,
    textures: Vec<Option<VitaTexture>>,
    meshes: Vec<Option<VitaMesh>>,
    redirects: HashMap<TextureHandle, TextureHandle>,
    /// Blend mode per texture handle, overriding the one baked into mesh draws. Meshes
    /// created while a texture was still the grey stand-in bake `Opaque`; the real
    /// texture's blend must take over once the redirect resolves.
    blend_overrides: HashMap<u32, BlendMode>,
    /// Handles whose draws do not render: the streaming grey stand-ins. The meshes that
    /// bake them stay; a later redirect to the real texture pops the geometry in.
    hidden: std::collections::HashSet<u32>,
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
            blend_overrides: HashMap::new(),
            hidden: std::collections::HashSet::new(),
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
        let id = crate::texfix::upload_gl(desc);
        let handle_idx = self.textures.len();
        self.textures.push(Some(VitaTexture { gl_id: id, width: desc.width, height: desc.height }));
        TextureHandle::from_raw(handle_idx)
    }

    fn destroy_texture(&mut self, handle: TextureHandle) {
        if let Some(tex) = self.textures.get_mut(handle.raw()).and_then(|t| t.take()) {
            unsafe {
                sys::glDeleteTextures(1, &tex.gl_id);
            }
        }
        self.redirects.remove(&handle);
        // The index returns to the pool: a later create_texture may hand it out again,
        // and the new texture must not inherit the stand-in's invisibility.
        self.hidden.remove(&(handle.raw() as u32));
        self.blend_overrides.remove(&(handle.raw() as u32));
    }

    fn redirect_texture(&mut self, from: TextureHandle, to: Option<TextureHandle>) {
        if let Some(to_handle) = to {
            self.redirects.insert(from, to_handle);
            // The redirected-from handle was a stand-in: the geometry baked with it is
            // real now, so it draws again.
            self.hidden.remove(&(from.raw() as u32));
        } else {
            self.redirects.remove(&from);
        }
    }

    fn hide_texture(&mut self, handle: TextureHandle, hidden: bool) {
        if hidden {
            self.hidden.insert(handle.raw() as u32);
        } else {
            self.hidden.remove(&(handle.raw() as u32));
        }
    }

    fn set_texture_blend(&mut self, handle: TextureHandle, blend: BlendMode) {
        self.blend_overrides.insert(handle.raw() as u32, blend);
    }

    fn set_backdrop(&mut self, mesh: MeshHandle, backdrop: bool) {
        if let Some(Some(m)) = self.meshes.get_mut(mesh.raw()) {
            m.backdrop = backdrop;
        }
    }

    fn create_mesh(&mut self, desc: &MeshDesc<'_>) -> MeshHandle {
        let mut bounds_min = [f32::MAX; 3];
        let mut bounds_max = [f32::MIN; 3];
        for v in desc.vertices {
            for a in 0..3 {
                bounds_min[a] = bounds_min[a].min(v.position[a]);
                bounds_max[a] = bounds_max[a].max(v.position[a]);
            }
        }
        let center = [
            (bounds_min[0] + bounds_max[0]) * 0.5,
            (bounds_min[1] + bounds_max[1]) * 0.5,
            (bounds_min[2] + bounds_max[2]) * 0.5,
        ];
        let radius = 0.5
            * ((bounds_max[0] - bounds_min[0]).powi(2)
                + (bounds_max[1] - bounds_min[1]).powi(2)
                + (bounds_max[2] - bounds_min[2]).powi(2))
            .sqrt();
        let mut vbo = 0u32;
        let mut ibo = 0u32;

        unsafe {
            sys::glGenBuffers(1, &mut vbo);
            sys::glBindBuffer(sys::GL_ARRAY_BUFFER, vbo);
            let step = |what: &str| {
                crate::texfix::gl_error(
                    &format!("mesh at {what}"),
                    desc.label,
                    desc.vertices.len() as i32,
                    desc.indices.len() as i32,
                );
            };
            step("bind vbo");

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
            step("vbo data");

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

            step("gen ibo");
            sys::glGenBuffers(1, &mut ibo);
            sys::glBindBuffer(sys::GL_ELEMENT_ARRAY_BUFFER, ibo);
            sys::glBufferData(
                sys::GL_ELEMENT_ARRAY_BUFFER,
                (indices.len() * std::mem::size_of::<u16>()) as isize,
                indices.as_ptr() as *const _,
                sys::GL_STATIC_DRAW,
            );
            step("ibo data");

            sys::glBindBuffer(sys::GL_ARRAY_BUFFER, 0);
            sys::glBindBuffer(sys::GL_ELEMENT_ARRAY_BUFFER, 0);
        }

        let handle_idx = self.meshes.len();
        self.meshes.push(Some(VitaMesh {
            label: desc.label.to_string(),
            vbo,
            ibo,
            center,
            radius,
            draws: desc.draws.clone(),
            indices_count: desc.indices.len(),
            backdrop: false,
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
        DRAWN.store(0, Ordering::Relaxed);
        BACKDROPS.store(0, Ordering::Relaxed);
        BACKDROP_DRAWS.store(0, Ordering::Relaxed);
        unsafe {
            sys::glClearColor(frame.clear_color[0], frame.clear_color[1], frame.clear_color[2], 1.0);
            sys::glClear(sys::GL_COLOR_BUFFER_BIT | sys::GL_DEPTH_BUFFER_BIT);

            sys::glEnable(sys::GL_DEPTH_TEST);
            sys::glDepthFunc(sys::GL_LEQUAL);
            sys::glDepthMask(1);

            // Projection matrix
            sys::glMatrixMode(sys::GL_PROJECTION);
            let (fov_y, aspect, near) = match frame.projection {
                blackbox_gfx::Projection::PerspectiveInfiniteReverse { fov_y, aspect, near } => (fov_y, aspect, near),
                blackbox_gfx::Projection::Identity => (0.0, 1.0, 0.0),
            };
            let proj = match frame.projection {
                blackbox_gfx::Projection::PerspectiveInfiniteReverse { .. } => {
                    glam::camera::rh::proj::opengl::perspective(fov_y, aspect, near, 2000.0)
                }
                blackbox_gfx::Projection::Identity => glam::Mat4::IDENTITY,
            };
            sys::glLoadMatrixf(proj.to_cols_array().as_ptr());
            // Frustum cull: only instances intersecting the view volume issue draw
            // calls. The scene's planes assume depth [0, 1], whose near plane (z >= 0)
            // is tighter than OpenGL's (z >= -w): still conservative, nothing visible
            // is culled.
            let frustum = Frustum::from_view_proj(&(proj * frame.view));

            crate::render_setup::set_up_lighting(frame);

            sys::glEnable(sys::GL_TEXTURE_2D);

            let stride = std::mem::size_of::<blackbox_gfx::Vertex>() as i32;

            // The frame's camera position, already in world (render) space. Instances
            // past the draw distance skip their draw calls; at ten thousand of them the
            // per-call overhead is the frame. The zone set carries the far sections'
            // vista (the original streams it), so the distance must reach the
            // projection's far plane, not a few hundred metres: a short cull is the
            // black band between the streamed near ground and the far impostors.
            let eye = frame.camera_position;
            const CULL: f32 = 2000.0;

            // Two passes. Backdrops (sky domes, PAN_* panoramas) draw first under a
            // 25 km projection: the domes are 19 km across, and the ordinary 2 km far
            // plane clipped them into a black sky. They never write depth, so the
            // world pass draws straight over them.
            let proj_far = glam::camera::rh::proj::opengl::perspective(fov_y, aspect, near, 25000.0);
            let frustum_far = Frustum::from_view_proj(&(proj_far * frame.view));
            for pass in 0..2 {
                if pass == 0 {
                    sys::glMatrixMode(sys::GL_PROJECTION);
                    sys::glLoadMatrixf(proj_far.to_cols_array().as_ptr());
                    // The pass's panoramas (PAN_*) are authored to dissolve into the
                    // haze: they keep the fog here. The sky dome's draws disable it
                    // themselves (Shading::Sky below).
                    sys::glEnable(sys::GL_FOG);
                    sys::glDepthMask(0);
                } else {
                    sys::glMatrixMode(sys::GL_PROJECTION);
                    sys::glLoadMatrixf(proj.to_cols_array().as_ptr());
                    sys::glEnable(sys::GL_FOG);
                    sys::glDepthMask(1);
                }
                for instance in instances {
                    let Some(Some(mesh)) = self.meshes.get(instance.mesh.raw()) else {
                        continue;
                    };
                    if mesh.backdrop != (pass == 0) {
                        continue;
                    }
                    if pass == 0 {
                        BACKDROPS.fetch_add(1, Ordering::Relaxed);
                    }
                    let frustum = if pass == 0 { &frustum_far } else { &frustum };
                    if crate::render_setup::culled(&instance.transform, mesh.center, mesh.radius, frustum, eye, CULL) {
                        continue;
                    }
                    let modelview = frame.view * instance.transform;
                    sys::glMatrixMode(sys::GL_MODELVIEW);
                    sys::glLoadMatrixf(modelview.to_cols_array().as_ptr());

                    sys::glBindBuffer(sys::GL_ARRAY_BUFFER, mesh.vbo);
                    sys::glBindBuffer(sys::GL_ELEMENT_ARRAY_BUFFER, mesh.ibo);

                    sys::glEnableClientState(sys::GL_VERTEX_ARRAY);
                    sys::glVertexPointer(3, sys::GL_FLOAT, stride, std::ptr::null());

                    // The world's baked texture shading draws full-bright (emission 1) without the
                    // vertices' occlusion bytes; the car keeps its baked shading, except lit lamps,
                    // whose Prelit draws are unlit too.
                    sys::glColor4f(1.0, 1.0, 1.0, 1.0);
                    let full_bright = instance.emission >= 1.0
                        || mesh
                            .draws
                            .iter()
                            .any(|d| matches!(d.shading, blackbox_gfx::Shading::Prelit | blackbox_gfx::Shading::Sky));
                    if full_bright {
                        sys::glDisableClientState(sys::GL_COLOR_ARRAY);
                    } else {
                        sys::glEnableClientState(sys::GL_COLOR_ARRAY);
                        sys::glColorPointer(4, sys::GL_UNSIGNED_BYTE, stride, 24 as *const _);
                    }

                    sys::glEnableClientState(sys::GL_TEXTURE_COORD_ARRAY);
                    sys::glTexCoordPointer(2, sys::GL_FLOAT, stride, 28 as *const _);

                    for draw in &mesh.draws {
                        // Texture lookup with redirection; a hidden stand-in draw (the
                        // streaming grey block) is skipped entirely.
                        let actual_handle = draw.texture.map(|h| self.redirects.get(&h).copied().unwrap_or(h));
                        if actual_handle.is_some_and(|h| self.hidden.contains(&(h.raw() as u32))) {
                            continue;
                        }
                        let tex_id = actual_handle
                            .and_then(|h| self.textures.get(h.raw()).and_then(|t| t.as_ref()))
                            .map(|t| t.gl_id)
                            .unwrap_or(self.white_texture);
                        // The draw's baked blend is what its texture was when the mesh was
                        // created — possibly the grey stand-in's `Opaque`. A blend override
                        // from the resolved texture wins (shadow decals, cut-outs). Sky draws
                        // keep their baked blend too: the clouds' and caps' RGB is pure white
                        // with the cloud shape in the alpha channel (decoded:
                        // SKY_*_CLOUDS_A alpha 0..181), so forcing Opaque painted the whole
                        // dome white. The gradient's alpha is a uniform 255, so blending it
                        // changes nothing.
                        let sky_draw = draw.shading == blackbox_gfx::Shading::Sky;
                        let blend = actual_handle
                            .and_then(|h| self.blend_overrides.get(&(h.raw() as u32)).copied())
                            .unwrap_or(draw.blend);

                        sys::glEnable(sys::GL_TEXTURE_2D);
                        sys::glBindTexture(sys::GL_TEXTURE_2D, tex_id);

                        // The sky domes (Shading::Sky) sit past any fog end — they draw
                        // unlit AND unfogged, or the fog paints them the clear colour.
                        if mesh.draws.iter().any(|d| d.shading == blackbox_gfx::Shading::Sky) {
                            // The sky domes (Shading::Sky) sit past any fog end and must draw
                            // unfogged — but not by disabling GL_FOG: vitaGL's fixed-function
                            // program for "fog off + mipmapped texture" samples black, and the
                            // dome's textures are mipmapped (the sky went black with the mip
                            // gate). Fog stays on, its range pushed past the dome; the dome
                            // draws unfogged through the working variant. Restored after the draw.
                            sys::glEnable(sys::GL_FOG);
                            sys::glFogf(sys::GL_FOG_START, crate::render_setup::SKY_FOG_START);
                            sys::glFogf(sys::GL_FOG_END, crate::render_setup::SKY_FOG_END);
                            // Per-texture probe: what does each Sky draw bind? Black
                            // domes mean one sky solid's texture samples black (the
                            // specular map is dark grey: as a diffuse it paints the dome
                            // black). Every distinct texture handle logs once per run.
                            static SKY_PROBED: [std::sync::atomic::AtomicU64; 48] = {
                                #[allow(clippy::declare_interior_mutable_const)]
                                const ZERO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                                [ZERO; 48]
                            };
                            let raw = draw.texture.map(|h| h.raw()).unwrap_or(0);
                            let first = SKY_PROBED
                                .get(raw / 64)
                                .map(|w| w.fetch_or(1u64 << (raw % 64), std::sync::atomic::Ordering::Relaxed))
                                .map(|prev| prev & (1u64 << (raw % 64)) == 0)
                                .unwrap_or(false);
                            if first {
                                let resolved = actual_handle.is_some();
                                let hidden_now = actual_handle.is_some_and(|h| self.hidden.contains(&(h.raw() as u32)));
                                let redirected = draw.texture.and_then(|h| self.redirects.get(&h).copied());
                                let dim = actual_handle
                                    .and_then(|h| self.textures.get(h.raw()).and_then(|t| t.as_ref()))
                                    .map(|t| (t.width, t.height));
                                crate::log!(
                                    "[NFSMW-VITA] sky draw: baked={:?} resolved={resolved} redirected={:?} hidden={hidden_now} dim={:?} blend_baked={:?} glerr={}",
                                    draw.texture.map(|h| h.raw()),
                                    redirected.map(|h| h.raw()),
                                    dim,
                                    draw.blend as u32,
                                    sys::glGetError(),
                                );
                            }
                        } else {
                            sys::glEnable(sys::GL_FOG);
                        }

                        if matches!(blend, blackbox_gfx::BlendMode::AlphaBlend | blackbox_gfx::BlendMode::AlphaOverlay)
                        {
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
                        match blend {
                            blackbox_gfx::BlendMode::Opaque => {
                                sys::glDisable(sys::GL_BLEND);
                                sys::glDisable(sys::GL_ALPHA_TEST);
                                sys::glDepthMask(1);
                            }
                            blackbox_gfx::BlendMode::AlphaTest => {
                                // glAlphaTest does not survive the host's core-profile GL
                                // through Vita3K (the punch-through alpha is baked to 0/255
                                // at decode), so the cut-out runs on blending: a transparent
                                // pixel contributes nothing and the background survives.
                                sys::glEnable(sys::GL_BLEND);
                                sys::glBlendFunc(sys::GL_SRC_ALPHA, sys::GL_ONE_MINUS_SRC_ALPHA);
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
                        DRAWN.fetch_add(1, Ordering::Relaxed);
                        if pass == 0 {
                            BACKDROP_DRAWS.fetch_add(1, Ordering::Relaxed);
                        }
                        sys::glDrawElements(
                            sys::GL_TRIANGLES,
                            draw.index_count as i32,
                            sys::GL_UNSIGNED_SHORT,
                            index_offset,
                        );
                        if sky_draw {
                            sys::glFogf(sys::GL_FOG_START, crate::render_setup::FOG_START);
                            sys::glFogf(sys::GL_FOG_END, crate::render_setup::FOG_END);
                        }
                    }

                    sys::glDisableClientState(sys::GL_VERTEX_ARRAY);
                    sys::glDisableClientState(sys::GL_COLOR_ARRAY);
                    sys::glDisableClientState(sys::GL_TEXTURE_COORD_ARRAY);
                }
            }

            crate::backend::drain_errors();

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
