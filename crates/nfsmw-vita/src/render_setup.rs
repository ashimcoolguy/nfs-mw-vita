//! Fixed-function frame setup shared by the vitaGL backend: the lighting rig and the
//! two-stage cull test. Split out of `backend.rs` to keep both files small.

use blackbox_gfx::FrameParams;
use blackbox_scene::{Aabb, Frustum};
use glam::{Mat4, Vec3};

use crate::sys;

/// Where the world's linear fog starts and ends, in metres.
pub const FOG_START: f32 = 350.0;
/// Fog end == draw cull distance: geometry past the fog is pure haze colour, so the
/// 1500 m rim cost draws for pixels that changed nothing.
pub const FOG_END: f32 = 1300.0;
/// The range the sky domes draw under: fog stays enabled (see `backend.rs`), but
/// no dome vertex is this far, so nothing is fogged.
// Kept inside the range the fixed-function fog stage handles on hardware (a huge
// 1e7/1e8 pair overflowed and fogged the whole dome to the fog colour). The dome's
// farthest vertex is ~14 km from the player.
pub const SKY_FOG_START: f32 = 20000.0;
pub const SKY_FOG_END: f32 = 40000.0;
/// The backdrop pass's own range: the `PAN_*` panoramas (islands, hills, the ocean
/// plane) span kilometres, so the world's 1.3 km fog end turned every one of them
/// into a flat wall of haze colour. They dissolve into the horizon out near the dome.
pub const BACKDROP_FOG_START: f32 = 1500.0;
pub const BACKDROP_FOG_END: f32 = 12000.0;

/// Sets up the FFP lighting rig in view space: directional sun light with a two-sided
/// model (undersides seen through gaps in the city get flipped normals, so they light
/// like the front instead of rendering near-black). Fog stays off to prevent runtime
/// FFP shader recompilation stalls.
pub fn set_up_lighting(frame: &FrameParams) {
    unsafe {
        sys::glDisable(sys::GL_COLOR_MATERIAL);

        sys::glMatrixMode(sys::GL_MODELVIEW);
        sys::glLoadMatrixf(frame.view.to_cols_array().as_ptr());

        let two_side = [1.0f32];
        sys::glLightModelfv(sys::GL_LIGHT_MODEL_TWO_SIDE, two_side.as_ptr());
        // vitaGL's core-profile host rejects the two-sided model (GL_INVALID_ENUM); real
        // vitaGL may accept it. Rejected, undersides keep the front normal and stay dark.
        if sys::glGetError() != 0 {
            static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !TOLD.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::log!("[NFSMW-VITA] two-sided lighting rejected: undersides stay dark");
            }
        }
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

        // Linear distance fog to the frame's clear colour: the panorama solids
        // (PAN_*, the ocean plane and the distant city) are authored to dissolve into
        // it, and un-fogged they hang over the road as walls of stretched texture.
        // Start late enough that the drivable city stays crisp; end inside the
        // projection's far plane so the streamed-tiles' rim blends away too.
        // The haze colour is the sky's horizon, not the clear colour: fogged geometry
        // dissolves into the sky the backdrop pass painted, and a dark clear here is
        // what made every far hill and panorama render near-black.
        let fog = [0.78f32, 0.80, 0.84, 1.0];
        sys::glFogfv(sys::GL_FOG_COLOR, fog.as_ptr());
        sys::glFogi(sys::GL_FOG_MODE, sys::GL_LINEAR);
        sys::glFogf(sys::GL_FOG_START, FOG_START);
        sys::glFogf(sys::GL_FOG_END, FOG_END);
        sys::glEnable(sys::GL_FOG);
    }
}

/// Whether an instance passes the two-stage cull: a bounds sphere against the draw
/// distance, then a conservative radius box against the frustum. The mesh centre rides
/// the instance transform, so world-space pieces (identity transform, global vertices)
/// still test against their real position.
pub fn culled(
    transform: &Mat4,
    center: [f32; 3],
    radius: f32,
    frustum: &Frustum,
    eye: Vec3,
    draw_distance: f32,
) -> bool {
    let c = center;
    let tr = transform;
    let cx = tr.x_axis.x * c[0] + tr.y_axis.x * c[1] + tr.z_axis.x * c[2] + tr.w_axis.x;
    let cy = tr.x_axis.y * c[0] + tr.y_axis.y * c[1] + tr.z_axis.y * c[2] + tr.w_axis.y;
    let cz = tr.x_axis.z * c[0] + tr.y_axis.z * c[1] + tr.z_axis.z * c[2] + tr.w_axis.z;
    let reach = draw_distance + radius;
    let dx = cx - eye.x;
    let dy = cy - eye.y;
    let dz = cz - eye.z;
    let d2 = dx * dx + dy * dy + dz * dz;
    if d2 > reach * reach {
        return true;
    }
    // A prop whose bounding sphere projects under ~2 px is invisible, yet dense
    // city zones carry thousands of small scenery meshes and every draw call costs
    // ~8 µs (15-18 fps in those zones at 5000+ draws). Skip far tiny objects: the
    // threshold is distance/radius = 300, about 1.7 px radius at 544p/55°.
    const MIN_ANGULAR: f32 = 300.0;
    if d2 > radius * radius * MIN_ANGULAR * MIN_ANGULAR {
        return true;
    }
    // A radius box around the transformed centre stands in for the rotated bounds:
    // conservative on all sides.
    let r = radius;
    !frustum.intersects(&Aabb::new([cx - r, cy - r, cz - r], [cx + r, cy + r, cz + r]))
}
