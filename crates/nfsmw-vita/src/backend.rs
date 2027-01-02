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
    /// Axis-aligned local bounds, for the near-panorama strip test.
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    draws: Vec<DrawRange>,
    indices_count: usize,
    /// Background layer (the `PAN_*` panoramas): drawn without depth write, so world
    /// geometry in front always wins whatever the draw order.
    backdrop: bool,
    /// Per-mesh draw flags precomputed once at creation instead of scanning `draws`
    /// for every instance every frame.
    has_sky: bool,
    /// Whether any draw is unlit (Prelit/Sky), which draws the whole mesh without
    /// the vertex colour array.
    bright: bool,
}

/// GL ids a destroy queued for a later frame's real delete: see `VitaGlBackend::graveyard`.
#[derive(Debug)]
struct Grave {
    texture: u32,
    vbo: u32,
    ibo: u32,
    /// The render frame the delete was queued on.
    frame: usize,
}

/// Frames that must pass before a queued delete fires: the display queue draws a few
/// frames behind the CPU, and four vsynced swaps retire any queued sample.
const GRAVE_DELAY: usize = 4;

pub struct VitaGlBackend {
    info: BackendInfo,
    caps: Capabilities,
    settings: GraphicsSettings,
    textures: Vec<Option<VitaTexture>>,
    meshes: Vec<Option<VitaMesh>>,
    redirects: HashMap<TextureHandle, TextureHandle>,
    /// GL objects queued for deletion a few frames back: the display queue is a few
    /// vsynced frames deep, and deleting a texture a queued frame still samples races
    /// the host's async GL thread (Vita3K SIGSEGVs walking the freed object). A whole
    /// `glFinish` per unload frame costs half the framerate, so the deletes wait here.
    graveyard: Vec<Grave>,
    frames: usize,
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
            graveyard: Vec::new(),
            frames: 0,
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
            self.graveyard.push(Grave { texture: tex.gl_id, vbo: 0, ibo: 0, frame: self.frames });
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
        let has_sky = desc.draws.iter().any(|d| d.shading == blackbox_gfx::Shading::Sky);
        let bright =
            desc.draws.iter().any(|d| matches!(d.shading, blackbox_gfx::Shading::Prelit | blackbox_gfx::Shading::Sky));
        self.meshes.push(Some(VitaMesh {
            label: desc.label.to_string(),
            vbo,
            ibo,
            center,
            radius,
            bounds_min,
            bounds_max,
            draws: desc.draws.clone(),
            indices_count: desc.indices.len(),
            backdrop: false,
            has_sky,
            bright,
        }));
        MeshHandle::from_raw(handle_idx)
    }

    fn destroy_mesh(&mut self, handle: MeshHandle) {
        if let Some(mesh) = self.meshes.get_mut(handle.raw()).and_then(|m| m.take()) {
            self.graveyard.push(Grave { texture: 0, vbo: mesh.vbo, ibo: mesh.ibo, frame: self.frames });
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
        self.frames += 1;
        // Deletes queued GRAVE_DELAY frames ago fire now: the display queue drew and
        // swapped them meanwhile, so no queued frame samples the ids any more.
        let now = self.frames;
        let mut retired: Vec<Grave> = Vec::new();
        self.graveyard.retain(|g| {
            if now - g.frame >= GRAVE_DELAY {
                retired.push(Grave { texture: g.texture, vbo: g.vbo, ibo: g.ibo, frame: g.frame });
                return false;
            }
            true
        });
        for g in retired {
            unsafe {
                if g.texture != 0 {
                    sys::glDeleteTextures(1, &g.texture);
                }
                if g.vbo != 0 {
                    sys::glDeleteBuffers(1, &g.vbo);
                }
                if g.ibo != 0 {
                    sys::glDeleteBuffers(1, &g.ibo);
                }
            }
        }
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
            // Lighting is off for every draw the port makes (the world's shading is
            // baked into the vertex colours): disable it once here instead of per
            // draw, where thousands of calls a frame cost real driver time.
            sys::glDisable(sys::GL_LIGHTING);

            sys::glEnable(sys::GL_TEXTURE_2D);

            let stride = std::mem::size_of::<blackbox_gfx::Vertex>() as i32;

            // The frame's camera position, already in world (render) space. Instances
            // past the draw distance skip their draw calls; at ten thousand of them the
            // per-call overhead is the frame. The zone set carries the far sections'
            // vista (the original streams it), so the distance must reach past the
            // streamed tiles' rim — but not much past the fog: geometry beyond
            // FOG_END (1500 m) renders as pure fog colour, so culling it changes
            // nothing visually and skips the draws entirely.
            let eye = frame.camera_position;
            const CULL: f32 = 1350.0;

            // Two passes. Backdrops (sky domes, PAN_* panoramas) draw first under a
            // 25 km projection: the domes are 19 km across, and the ordinary 2 km far
            // plane clipped them into a black sky. They never write depth, so the
            // world pass draws straight over them.
            let proj_far = glam::camera::rh::proj::opengl::perspective(fov_y, aspect, near, 25000.0);
            let frustum_far = Frustum::from_view_proj(&(proj_far * frame.view));
            // The draw loop's GL state cache: each redundant call costs ~1 us on the
            // FFP host, and thousands of draws a frame made them tens of milliseconds.
            // Textures never unbind elsewhere inside render, so the ids persist across
            // passes; the fog range flips only between sky and world draws.
            let mut bound_tex: u32 = u32::MAX;
            let mut fog_level: Option<u8> = None;
            let mut bound_vbo: u32 = u32::MAX;
            let mut bound_ibo: u32 = u32::MAX;
            let mut alpha_material = false;
            let mut last_blend: Option<blackbox_gfx::BlendMode> = None;
            let mut last_two_sided: Option<bool> = None;
            // Client arrays stay enabled for the whole frame instead of toggling per
            // instance; the pointer calls only re-run when the bound VBO changes.
            let mut pointers_vbo: u32 = u32::MAX;
            let mut color_array = false;
            let mut drawn_local = 0usize;
            let mut backdrops_local = 0usize;
            let mut backdrop_draws_local = 0usize;
            sys::glEnableClientState(sys::GL_VERTEX_ARRAY);
            sys::glEnableClientState(sys::GL_TEXTURE_COORD_ARRAY);
            // Sync the cache with the real GL state: the previous frame may have ended
            // with the colour array enabled (the car), and the sky draws first assuming
            // it is off — stale car colours darkened the cloud layer.
            sys::glDisableClientState(sys::GL_COLOR_ARRAY);
            sys::glColor4f(1.0, 1.0, 1.0, 1.0);
            for pass in 0..2 {
                if pass == 0 {
                    sys::glMatrixMode(sys::GL_PROJECTION);
                    sys::glLoadMatrixf(proj_far.to_cols_array().as_ptr());
                    // The pass's panoramas (PAN_*) are authored to dissolve into the
                    // haze: they keep the fog here. The sky dome's draws disable it
                    // themselves (Shading::Sky below). The pass writes depth so the
                    // backdrops occlude each other correctly (without it a wide
                    // backdrop drawn later paints straight over the building backdrops
                    // drawn earlier — the white smear over the ticket office).
                    sys::glEnable(sys::GL_FOG);
                    sys::glDepthMask(1);
                } else {
                    // The backdrop layer is behind the world by definition: clear its
                    // depth so the world always draws over it. The low-poly panorama
                    // proxies (PAN_ISLAND_*, the coastal strips) span kilometres with
                    // a handful of triangles, so some of their faces sit in front of
                    // the detailed tiles and, sharing depth, painted stretched
                    // backdrop texture over the real road and water.
                    sys::glDepthMask(1);
                    sys::glClear(sys::GL_DEPTH_BUFFER_BIT);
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
                        backdrops_local += 1;
                    }
                    let frustum = if pass == 0 { &frustum_far } else { &frustum };
                    if crate::render_setup::culled(&instance.transform, mesh.center, mesh.radius, frustum, eye, CULL) {
                        continue;
                    }
                    let modelview = frame.view * instance.transform;
                    // A scenery panorama near the player reads as a wall of stretched
                    // texture over the road: the near mountains and terrain strips
                    // (PAN_*TERRAIN, PAN_*MOUNTAINS, the tree walls) hang low-poly and
                    // crisp inside the fog-free zone (fog starts at 350), where the
                    // streamed tiles already draw the same view in full detail. The
                    // building backdrops are content at any distance — the port's
                    // streamed geometry does not cover them — so only the scenery
                    // strips drop when close; far ones keep the horizon.
                    if pass == 0 && mesh.label.starts_with("PAN_") {
                        // Terrain panoramas are real ground (the harbor shipyard basin is
                        // PAN_BOARDWALKTERRAIN / PAN_INDUSTRIALTERRAIN_01), so they stay.
                        // The mountain and tree walls are the low-poly strips that read as
                        // stretched walls up close: drop them when their nearest point is
                        // inside the fog-free zone.
                        let scenery_strip = mesh.label.contains("MOUNTAINS") || mesh.label.contains("TREES");
                        if scenery_strip {
                            let mut near = [f32::MAX; 3];
                            for a in 0..2 {
                                for b in 0..2 {
                                    for c in 0..2 {
                                        let p = instance.transform
                                            * glam::Vec4::new(
                                                if a == 0 { mesh.bounds_min[0] } else { mesh.bounds_max[0] },
                                                if b == 0 { mesh.bounds_min[1] } else { mesh.bounds_max[1] },
                                                if c == 0 { mesh.bounds_min[2] } else { mesh.bounds_max[2] },
                                                1.0,
                                            );
                                        for k in 0..3 {
                                            near[k] = near[k].min(p[k]);
                                        }
                                    }
                                }
                            }
                            let mut far = [f32::MIN; 3];
                            for a in 0..2 {
                                for b in 0..2 {
                                    for c in 0..2 {
                                        let p = instance.transform
                                            * glam::Vec4::new(
                                                if a == 0 { mesh.bounds_min[0] } else { mesh.bounds_max[0] },
                                                if b == 0 { mesh.bounds_min[1] } else { mesh.bounds_max[1] },
                                                if c == 0 { mesh.bounds_min[2] } else { mesh.bounds_max[2] },
                                                1.0,
                                            );
                                        for k in 0..3 {
                                            far[k] = far[k].max(p[k]);
                                        }
                                    }
                                }
                            }
                            let mut d2 = 0.0f32;
                            for k in 0..3 {
                                let v = if eye[k] < near[k] {
                                    near[k] - eye[k]
                                } else if eye[k] > far[k] {
                                    eye[k] - far[k]
                                } else {
                                    0.0
                                };
                                d2 += v * v;
                            }
                            if d2 < 800.0 * 800.0 {
                                continue;
                            }
                        }
                    }
                    sys::glMatrixMode(sys::GL_MODELVIEW);
                    sys::glLoadMatrixf(modelview.to_cols_array().as_ptr());

                    if bound_vbo != mesh.vbo {
                        sys::glBindBuffer(sys::GL_ARRAY_BUFFER, mesh.vbo);
                        bound_vbo = mesh.vbo;
                    }
                    if bound_ibo != mesh.ibo {
                        sys::glBindBuffer(sys::GL_ELEMENT_ARRAY_BUFFER, mesh.ibo);
                        bound_ibo = mesh.ibo;
                    }

                    // The world's baked texture shading draws full-bright (emission 1) without the
                    // vertices' occlusion bytes; the car keeps its baked shading, except lit lamps,
                    // whose Prelit draws are unlit too.
                    let full_bright = instance.emission >= 1.0 || mesh.bright;
                    if bound_vbo != pointers_vbo {
                        sys::glVertexPointer(3, sys::GL_FLOAT, stride, std::ptr::null());
                        sys::glTexCoordPointer(2, sys::GL_FLOAT, stride, 28 as *const _);
                        if !full_bright {
                            sys::glColorPointer(4, sys::GL_UNSIGNED_BYTE, stride, 24 as *const _);
                        }
                        pointers_vbo = bound_vbo;
                    }
                    if full_bright == color_array {
                        if full_bright {
                            sys::glDisableClientState(sys::GL_COLOR_ARRAY);
                        } else {
                            sys::glEnableClientState(sys::GL_COLOR_ARRAY);
                            sys::glColorPointer(4, sys::GL_UNSIGNED_BYTE, stride, 24 as *const _);
                        }
                        color_array = !full_bright;
                    }

                    // The sky-fog branch is per mesh, not per draw: the any() scan in
                    // the loop made a 12-draw mesh pay 144 iterator steps a frame.
                    let has_sky = mesh.has_sky;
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
                        let blend = actual_handle
                            .and_then(|h| self.blend_overrides.get(&(h.raw() as u32)).copied())
                            .unwrap_or(draw.blend);

                        if tex_id != bound_tex {
                            sys::glBindTexture(sys::GL_TEXTURE_2D, tex_id);
                            bound_tex = tex_id;
                        }

                        // The sky domes (Shading::Sky) sit past any fog end — they draw
                        // unlit AND unfogged, or the fog paints them the clear colour.
                        // The fog range flips only when it actually changes: a repeat
                        // call re-runs the driver's fixed-function recompile. Three
                        // levels: 0 world, 1 backdrop panorama, 2 sky dome.
                        let want_fog = if has_sky {
                            2
                        } else if pass == 0 {
                            1
                        } else {
                            0
                        };
                        if fog_level != Some(want_fog) {
                            // The sky domes (Shading::Sky) sit past any fog end and must draw
                            // unfogged — but not by disabling GL_FOG: vitaGL's fixed-function
                            // program for "fog off + mipmapped texture" samples black, and the
                            // dome's textures are mipmapped (the sky went black with the mip
                            // gate). Fog stays on, its range pushed past the dome; the dome
                            // draws unfogged through the working variant. Restored after the draw.
                            let (start, end) = match want_fog {
                                2 => (crate::render_setup::SKY_FOG_START, crate::render_setup::SKY_FOG_END),
                                1 => (crate::render_setup::BACKDROP_FOG_START, crate::render_setup::BACKDROP_FOG_END),
                                _ => (crate::render_setup::FOG_START, crate::render_setup::FOG_END),
                            };
                            sys::glEnable(sys::GL_FOG);
                            sys::glFogf(sys::GL_FOG_START, start);
                            sys::glFogf(sys::GL_FOG_END, end);
                            fog_level = Some(want_fog);
                        }
                        if has_sky {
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
                        }

                        if matches!(blend, blackbox_gfx::BlendMode::AlphaBlend | blackbox_gfx::BlendMode::AlphaOverlay)
                        {
                            if !alpha_material {
                                let mat_diff = [0.60f32, 0.65f32, 0.70f32, 0.50f32];
                                let mat_amb = [0.40f32, 0.45f32, 0.50f32, 0.50f32];
                                let mat_spec = [0.90f32, 0.90f32, 0.90f32, 1.0f32];
                                sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_DIFFUSE, mat_diff.as_ptr());
                                sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_AMBIENT, mat_amb.as_ptr());
                                sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_SPECULAR, mat_spec.as_ptr());
                                sys::glMaterialf(sys::GL_FRONT_AND_BACK, sys::GL_SHININESS, 64.0);
                                alpha_material = true;
                            }
                        } else if alpha_material {
                            let mat_diff = [1.0f32, 1.0f32, 1.0f32, 1.0f32];
                            let mat_amb = [0.55f32, 0.55f32, 0.58f32, 1.0f32];
                            let mat_spec = [0.35f32, 0.35f32, 0.35f32, 1.0f32];
                            sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_DIFFUSE, mat_diff.as_ptr());
                            sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_AMBIENT, mat_amb.as_ptr());
                            sys::glMaterialfv(sys::GL_FRONT_AND_BACK, sys::GL_SPECULAR, mat_spec.as_ptr());
                            sys::glMaterialf(sys::GL_FRONT_AND_BACK, sys::GL_SHININESS, 20.0);
                            alpha_material = false;
                        }

                        // Blend mode — skipped when the draw's mode matches the cached
                        // one: a repeat call re-runs the driver's state recompile.
                        if last_blend != Some(blend) {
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
                            last_blend = Some(blend);
                        }

                        // Face culling
                        if last_two_sided != Some(draw.two_sided) {
                            if draw.two_sided {
                                sys::glDisable(sys::GL_CULL_FACE);
                            } else {
                                sys::glEnable(sys::GL_CULL_FACE);
                                sys::glCullFace(sys::GL_BACK);
                            }
                            last_two_sided = Some(draw.two_sided);
                        }

                        // Disable dynamic lighting to avoid VitaGL FFP shader recompiler normal-pack rainbow artifacts
                        // (disabled once per frame in set_up_lighting's caller).

                        let index_offset = (draw.first_index as usize * 2) as *const c_void;
                        drawn_local += 1;
                        if pass == 0 {
                            backdrop_draws_local += 1;
                        }
                        sys::glDrawElements(
                            sys::GL_TRIANGLES,
                            draw.index_count as i32,
                            sys::GL_UNSIGNED_SHORT,
                            index_offset,
                        );
                    }
                    // The sky-fog restore that used to follow every sky draw now
                    // happens once, in the fog_sky cache, when the next world draw
                    // leaves the sky range.
                }
            }
            sys::glDisableClientState(sys::GL_VERTEX_ARRAY);
            sys::glDisableClientState(sys::GL_COLOR_ARRAY);
            sys::glDisableClientState(sys::GL_TEXTURE_COORD_ARRAY);
            DRAWN.store(drawn_local, Ordering::Relaxed);
            BACKDROPS.store(backdrops_local, Ordering::Relaxed);
            BACKDROP_DRAWS.store(backdrop_draws_local, Ordering::Relaxed);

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
