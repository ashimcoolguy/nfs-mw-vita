//! Glue between the EA Black Box format readers and `blackbox-render`:
//! uploading [`blackbox_tpk::Texture`]s and [`blackbox_solid::Solid`]s, and the
//! small amount of geometry math scenes need (bounding boxes, frustum culling).
//! Game-agnostic.

mod aabb;
mod frustum;
mod meshes;
mod sides;
mod textures;

pub use aabb::Aabb;
pub use frustum::Frustum;
pub use meshes::{
    MaterialLookup, repair_world_uvs, solid_mesh, solid_vertices, upload_rigid_part, upload_solid, upload_solid_placed,
};
pub use sides::Sidedness;
pub use textures::{blend_mode, upload_texture, upload_texture_predecoded, upload_texture_predecoded_mips};
