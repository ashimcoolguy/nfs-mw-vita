//! Groups left on the grey stand-in: a solid's draw groups whose texture no source
//! has resolved. Split out of `mod.rs` to keep both files small.

use std::collections::HashMap;

/// Removes a solid's groups whose texture only exists as the grey stand-in — except the
/// ones still queued for the stream bun walk: the walk finds nearly every hash (48 of
/// the 49 the log ever greyed), and a group dropped now can never come back, so its
/// mountain would keep a hole even after the redirect repairs the material.
pub(super) fn drop_grey_groups(
    solid: &mut blackbox_solid::Solid,
    grey: &std::collections::HashSet<u32>,
    pending: &HashMap<u32, ()>,
) {
    let greyed: Vec<(usize, u32)> = solid
        .groups
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            g.diffuse_texture(solid).filter(|h| grey.contains(h) && !pending.contains_key(h)).map(|h| (i, h))
        })
        .collect();
    if greyed.is_empty() {
        return;
    }
    let hashes: Vec<String> = greyed.iter().map(|(_, h)| format!("{h:08X}")).collect();
    crate::log!("[NFSMW-VITA] drop grey groups {}: {} x {}", solid.name, greyed.len(), hashes.join(","));
    for (i, _) in greyed.into_iter().rev() {
        solid.groups.remove(i);
    }
}
