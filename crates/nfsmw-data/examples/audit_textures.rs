//! Audits every texture of the game's pools (GLOBALB, InGameA, GLOBALA, STREAML2RA): the
//! alpha-channel statistics of each, classified by the render path the vita backend
//! would take. A mountain that shows through means a terrain texture whose alpha is
//! real translucency (values between the cut-out threshold) or a blend flag the fixed
//! function path mangles. Nothing is written; findings print to stdout.
//!
//! ```text
//! cargo run --release -p nfsmw-data --example audit_textures -- <game dir>
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;

use blackbox_tpk::{AlphaUsage, Texture};

/// The pools the streamer consults, in its resolution order.
const POOLS: [&str; 4] = ["GLOBAL/GLOBALB.BUN", "GLOBAL/InGameA.bun", "GLOBAL/GLOBALA.BUN", "TRACKS/STREAML2RA.BUN"];

/// The alpha buckets the audit classes a texture into.
struct AlphaHistogram {
    zero: u64,
    cut: u64,
    mid: u64,
    full: u64,
}

impl AlphaHistogram {
    fn measure(t: &Texture) -> Option<Self> {
        let rgba = blackbox_tpk::decode_rgba8(t)?;
        let mut h = Self { zero: 0, cut: 0, mid: 0, full: 0 };
        for p in rgba.as_chunks::<4>().0 {
            match p[3] {
                0 => h.zero += 1,
                1..=127 => h.cut += 1,
                128..=254 => h.mid += 1,
                _ => h.full += 1,
            }
        }
        Some(h)
    }

    fn total(&self) -> u64 {
        self.zero + self.cut + self.mid + self.full
    }

    /// Fraction of texels in the 1..=254 range: anything above noise means the alpha is
    /// a real gradient, not a cut-out mask.
    fn translucency(&self) -> f64 {
        let total = self.total().max(1) as f64;
        (self.cut + self.mid) as f64 / total
    }
}

/// The render path the vita backend picks for `t` (`texfix::upload` and
/// `blend_mode`): where a mid-range alpha would be destroyed or blended away.
fn render_path(t: &Texture) -> &'static str {
    match t.alpha_blend {
        1 | 4 => "alpha blend",
        2 => "additive",
        3 => "subtractive",
        _ if t.alpha_usage == AlphaUsage::PunchThrough => "alpha test (baked 0/255)",
        _ => "opaque",
    }
}

fn walk(path: &PathBuf) -> Vec<blackbox_tpk::TexturePack> {
    let Ok(mut file) = std::fs::File::open(path) else {
        eprintln!("skip {}: not readable", path.display());
        return Vec::new();
    };
    match blackbox_tpk::read_texture_packs_ranged(&mut file, |_| true) {
        Ok(packs) => packs,
        Err(e) => {
            eprintln!("skip {}: {e}", path.display());
            Vec::new()
        }
    }
}

fn main() {
    let Some(root) = std::env::args().nth(1).map(PathBuf::from) else {
        eprintln!("usage: audit_textures <game dir>");
        std::process::exit(2);
    };

    // hash -> (name, pool, render path, histogram) for every texture the game can reach.
    let mut seen: BTreeMap<u32, (String, &'static str, &'static str, AlphaHistogram)> = BTreeMap::new();
    let mut clashes: usize = 0;
    let mut undecodable: usize = 0;
    for pool in POOLS {
        for pack in walk(&root.join(pool)) {
            for t in pack.textures {
                let Some(h) = AlphaHistogram::measure(&t) else {
                    undecodable += 1;
                    continue;
                };
                if seen.insert(t.name_hash, (t.name.clone(), pool, render_path(&t), h)).is_some() {
                    clashes += 1;
                }
            }
        }
    }

    println!("textures: {} unique, {clashes} hash clashes, {undecodable} undecodable", seen.len());

    // 1. Textures whose alpha is a real gradient but which the backend pushes through the
    //    punch-through bake (alpha < 128 -> 0): translucent texels become invisible.
    println!("\n== broken: real translucency on the alpha-test path ==");
    for (hash, (name, pool, path, h)) in &seen {
        if path.contains("alpha test") && h.translucency() > 0.02 {
            println!("  {hash:08X} {name} [{pool}] mid-cut {:.1}% ({path})", h.translucency() * 100.0);
        }
    }

    // 2. Terrain-looking textures on any blended or cut path: the mountains.
    println!("\n== terrain-named textures off the opaque path ==");
    for (hash, (name, pool, path, h)) in &seen {
        let terrainish =
            name.contains("TERRAIN") || name.contains("TRN_") || name.contains("ROAD") || name.contains("SHD_");
        if terrainish && !path.contains("opaque") {
            println!(
                "  {hash:08X} {name} [{pool}] {path} a=0 {:.1}% cut {:.1}% mid {:.1}% full {:.1}%",
                h.zero as f64 / h.total().max(1) as f64 * 100.0,
                h.cut as f64 / h.total().max(1) as f64 * 100.0,
                h.mid as f64 / h.total().max(1) as f64 * 100.0,
                h.full as f64 / h.total().max(1) as f64 * 100.0
            );
        }
    }

    // 3. Every texture with meaningful translucency, by path: the whole see-through set.
    println!("\n== all textures with >2% translucent texels ==");
    let mut count = 0;
    for (hash, (name, pool, path, h)) in &seen {
        if h.translucency() > 0.02 {
            count += 1;
            println!("  {hash:08X} {name} [{pool}] {path} {:.1}%", h.translucency() * 100.0);
        }
    }
    println!("  ({count} total)");

    audit_objects(&root, &seen);
}

/// Walks every spatial section of the streamed world and classes each drawn shading
/// group by the render path its diffuse texture takes. Terrain pieces on a blended or
/// cut-out path are the see-through mountains.
fn audit_objects(root: &PathBuf, seen: &BTreeMap<u32, (String, &'static str, &'static str, AlphaHistogram)>) {
    let Ok(dir) = game_install::GameDir::open(root) else {
        eprintln!("world pass: not a game dir");
        return;
    };
    match nfsmw_data::world::WorldIndex::open(&dir, "L2RA") {
        Ok(index) => audit_sections(index, dir, seen),
        Err(e) => eprintln!("world pass: {e:#}"),
    }
}

fn audit_sections(
    index: nfsmw_data::world::WorldIndex,
    dir: game_install::GameDir,
    seen: &BTreeMap<u32, (String, &'static str, &'static str, AlphaHistogram)>,
) {
    let Ok(mut file) = std::fs::File::open(dir.root().join(&index.stream_file)) else {
        eprintln!("world pass: no stream bun");
        return;
    };

    // path -> group count, and the blended/cut terrain groups themselves.
    let mut per_path: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut unresolved: usize = 0;
    let mut terrain_offenders: Vec<(u32, String, String, &'static str, f64)> = Vec::new();
    for (t, section) in index.sections.iter().enumerate() {
        if !section.is_spatial() {
            continue;
        }
        let Ok(data) = nfsmw_data::world::load_section(&mut file, t, section) else {
            continue;
        };
        for solid in &data.solids {
            if solid.name.starts_with("PAN_") || solid.name.starts_with("PANORAMA") || solid.name.starts_with("SHADOW_")
            {
                continue;
            }
            for group in &solid.groups {
                let Some(hash) = group.diffuse_texture(solid) else {
                    unresolved += 1;
                    continue;
                };
                let Some((tex_name, _pool, path, h)) = seen.get(&hash) else {
                    unresolved += 1;
                    continue;
                };
                *per_path.entry(path).or_insert(0) += 1;
                let terrainish =
                    solid.name.contains("TERRAIN") || solid.name.contains("TRN_") || solid.name.contains("CLIFF");
                if terrainish && !path.contains("opaque") && h.translucency() > 0.1 {
                    terrain_offenders.push((hash, solid.name.clone(), tex_name.clone(), path, h.translucency()));
                }
            }
        }
    }

    println!("\n== world groups by render path ==");
    for (path, n) in &per_path {
        println!("  {path}: {n}");
    }
    println!("  (groups without a resolvable diffuse: {unresolved})");

    terrain_offenders.sort_by(|a, b| b.4.total_cmp(&a.4));
    println!("\n== terrain/cliff groups on a blended path with >10% translucent texels ==");
    for (hash, solid, tex, path, frac) in terrain_offenders.iter().take(40) {
        println!("  {hash:08X} {frac:.0}% {} -> {tex} [{path}]", solid);
    }
    let mut unique: std::collections::HashSet<u32> = terrain_offenders.iter().map(|o| o.0).collect();
    println!("  ({} groups total, {} distinct textures)", terrain_offenders.len(), unique.len());
}
