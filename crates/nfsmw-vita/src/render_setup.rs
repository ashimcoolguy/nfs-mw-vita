//! Fixed-function frame setup shared by the vitaGL backend. Split out of `backend.rs`
//! to keep both files small.

use blackbox_gfx::FrameParams;

use crate::sys;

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

        sys::glDisable(sys::GL_FOG);
    }
}
