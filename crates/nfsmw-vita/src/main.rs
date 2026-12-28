//! Main entry point for NFS: Most Wanted on PS Vita.
#![allow(unused_imports, dead_code)]

mod backend;
mod drive;
mod loader;
mod log;
mod physics;
mod render_setup;
mod stream;
mod sys;
mod texfix;

use std::path::Path;

use backend::VitaGlBackend;
use blackbox_gfx::{FrameParams, Projection, RenderBackend};
use game_install::GameDir;
use glam::Vec3;
use nfsmw_sim::InputState;
use physics::{DriveState, SimGround, chase_view};
use stream::TileStream;
use sys::*;

const TRACK: &str = "L2RA";

/// The range `base..base + count` clamped into `len` (a stale base drains nothing).
fn clamp_range(base: usize, count: usize, len: usize) -> std::ops::Range<usize> {
    let start = base.min(len);
    start..(base.saturating_add(count)).min(len)
}

fn init_vita_runtime() {
    unsafe {
        // Boost Cortex-A9 CPU to 444 MHz, GPU to 222 MHz
        scePowerSetArmClockFrequency(444);
        scePowerSetBusClockFrequency(222);
        scePowerSetGpuClockFrequency(222);
        scePowerSetGpuXbarClockFrequency(166);

        // Enable analog stick sampling
        sceCtrlSetSamplingMode(SCE_CTRL_MODE_ANALOG);

        // Ensure ux0:data/nfsmw folder exists
        sceIoMkdir(c"ux0:data".as_ptr().cast(), 0o777);
        sceIoMkdir(c"ux0:data/nfsmw".as_ptr().cast(), 0o777);

        sceClibPrintf(
            c"[NFSMW-VITA] Runtime initialized: 444MHz, heap=%u MiB\n".as_ptr().cast(),
            _newlib_heap_size_user >> 20,
        );
    }
}

fn main() {
    init_vita_runtime();
    crate::log::open();

    unsafe {
        // vglInitExtended's last size argument is the memory to LEAVE for the app
        // (the threshold), not the pool size: the RAM pool becomes the free RAM at
        // init minus the threshold. The 192 MiB heap left ~60 MiB free, so the old
        // "192 MiB pool" request sized the pool at free−192M = zero and every
        // texture and VBO fell back into the app heap — the device ran out of
        // memory mid-drive and the streamed world went black. A 128 MiB heap and a
        // 24 MiB threshold give the pool what remains (~100 MiB on device) for
        // textures and meshes. Without MSAA the framebuffers cost a third of the
        // 4x memory.
        for threshold in [24 * 1024 * 1024, 48 * 1024 * 1024] {
            let res = vglInitExtended(0, 960, 544, threshold, SCE_GXM_MULTISAMPLE_NONE);
            if res == 0 {
                crate::log!("[NFSMW-VITA] vitaGL init: heap 128M, threshold {}M, no MSAA", threshold >> 20);
                break;
            }
            crate::log!("[NFSMW-VITA] vitaGL init refused at threshold {}M (res {res})", threshold >> 20);
        }
        glViewport(0, 0, 960, 544);
        let free = |kind: u32| crate::sys::vglMemFree(kind);
        let total = |kind: u32| crate::sys::vglMemTotal(kind);
        crate::log!(
            "[NFSMW-VITA] vgl pools: vram {}/{}M ram {}/{}M free/total",
            free(0) >> 20,
            total(0) >> 20,
            free(1) >> 20,
            total(1) >> 20
        );
    }

    let mut backend = VitaGlBackend::new(960, 544);

    crate::log!("[NFSMW-VITA] Searching for game data in ux0:data/nfsmw...");
    let Some(dir) = loader::find_game_data() else {
        crate::log!("[NFSMW-VITA] No game data in ux0:data/nfsmw, nothing to show");
        return;
    };
    crate::log!("[NFSMW-VITA] Found game data");

    let model = match loader::load_car(&mut backend, &dir, "BMWM3GTRE46") {
        Ok(model) => {
            crate::log!("[NFSMW-VITA] Loaded car {} with {} instances", model.name, model.instances.len());
            model
        }
        Err(err) => {
            crate::log!("[NFSMW-VITA] Failed to load car: {err:#}");
            return;
        }
    };

    // Garage view instances (static orbit camera) until X enters the drive.
    let garage_instances = model.instances.clone();

    // The world around the spawn tile.
    let mut world_instances: Vec<blackbox_gfx::Instance> = Vec::new();
    let mut drive: Option<DriveState> = None;
    let mut drive_ground: Option<SimGround> = None;
    // The streamed world and its ground triangles, alive while driving.
    let mut tiles: Option<stream::TileStream> = None;
    // The frame's draw list, reused across frames.
    let mut draw_buffer: Vec<blackbox_gfx::Instance> = Vec::new();

    let mut pad = SceCtrlData::default();
    let mut frame_count: u64 = 0;
    let mut last_us: u64 = unsafe { sceKernelGetSystemTimeWide() };
    let mut last_hitch_log_us: u64 = 0;
    let mut frame_seconds: f32 = 1.0 / 60.0;

    // Garage camera orbit parameters (Z-up: XY ground plane in car space, rendered as world z-up).
    let mut yaw: f32 = 0.8;
    let mut pitch: f32 = 0.35;
    let mut distance: f32 = 4.5;
    let target = Vec3::new(0.0, 0.0, 0.6);

    crate::log!("[NFSMW-VITA] Entering main render loop...");

    loop {
        unsafe {
            sceKernelPowerTick(0);
            sceCtrlPeekBufferPositive(0, &mut pad, 1);
        }

        let stick_x = (pad.lx as i32) - 128;
        let stick_y = (pad.ly as i32) - 128;

        let in_drive = drive.is_some();

        // X enters the drive scene, START leaves it back to the garage.
        if !in_drive && (pad.buttons & SCE_CTRL_CROSS) != 0 {
            crate::log!("[NFSMW-VITA] Entering drive mode...");
            match stream::TileStream::open(&dir, TRACK) {
                Some(mut stream) => {
                    // The spawn point: the centre of the nearest tile to the map centre —
                    // a tile's own middle always sits inside its collision pack, while the
                    // map centre can fall in the seam between two tiles' packs.
                    let map_centre = stream.index.centre();
                    let (spawn_map_x, spawn_map_y, spawn_tile) = {
                        let mut best = (map_centre[0], map_centre[1], 0usize);
                        let mut best_d = f32::INFINITY;
                        for t in stream.index.tiles() {
                            let c = stream.index.sections[t].center;
                            let d = (c[0] - map_centre[0]).powi(2) + (c[1] - map_centre[1]).powi(2);
                            if d < best_d {
                                best_d = d;
                                best = (c[0], c[1], t);
                            }
                        }
                        best
                    };
                    let spawn_updates = stream.update(&mut backend, spawn_map_x, spawn_map_y, 8, None);
                    let mut sim_ground = SimGround {
                        collision: blackbox_collision::CollisionWorld::new(stream.index.collision_grid.clone()),
                        surfaces: nfsmw_data::car::physics::SurfaceTable::default(),
                    };
                    let mut world: Vec<blackbox_gfx::Instance> = Vec::new();
                    // The sky and its fellows join at the head of the world list once
                    // poll_shared reaches Z0 (they outlive every tile the way the
                    // library does, so no unload drain ever crosses them).
                    for load in spawn_updates {
                        // The packs go in with `insert`: the grid already indexes the
                        // install's sections (the game streams them the same way).
                        for pack in load.packs {
                            sim_ground.collision.insert(pack);
                        }
                        stream.commit(load.tile, world.len());
                        world.extend(load.instances);
                    }
                    crate::log!(
                        "[NFSMW-VITA] World: {} instances, {} tiles resident",
                        world.len(),
                        stream.resident_count()
                    );
                    // Road height: a ray straight down through the loaded packs at the
                    // spawn point (the game's own placement ray), not a guess from bounds.
                    let spawn_phys = [-spawn_map_y, spawn_map_x];
                    let ground_z = sim_ground.road_y(spawn_phys[0], spawn_phys[1], 300.0).unwrap_or(145.0);
                    crate::log!(
                        "[NFSMW-VITA] Road height at spawn ({spawn_map_x:.0},{spawn_map_y:.0}) tile {}: {ground_z:.1}",
                        stream.index.sections[spawn_tile].name
                    );
                    // The real vehicle physics: the M3 GTR's own pvehicle record. The physics
                    // data also carries the road-surface grip table.
                    let phys_data = nfsmw_data::car::physics::PhysicsData::load(&dir).ok();
                    sim_ground.surfaces = phys_data.as_ref().map(|d| d.surfaces.clone()).unwrap_or_default();
                    let phys = phys_data.as_ref().and_then(|d| d.car("BMWM3GTR").ok());
                    // The spawn in physics space: bConvertToBond maps the render centre
                    // (x, y, z) to physics (-y, z, x).
                    let spawn = [-spawn_map_y, ground_z, spawn_map_x];
                    let state = match phys {
                        Some(phys) => {
                            crate::log!("[NFSMW-VITA] physics: {} kg, spawn {:?}", phys.spec.mass, spawn);
                            DriveState::new(&model, phys.spec, phys.walls, spawn, 0.0, &sim_ground, ground_z)
                        }
                        None => {
                            crate::log!("[NFSMW-VITA] physics unavailable, example car");
                            let example = blackbox_vehicle::VehicleSpec::example();
                            let example_walls = nfsmw_data::car::physics::WallSpec {
                                friction: [0.8, 0.6],
                                elasticity: Vec3::ZERO,
                                moment_scale: Vec3::ONE,
                            };
                            DriveState::new(&model, example, example_walls, spawn, 0.0, &sim_ground, ground_z)
                        }
                    };
                    let _ = &state;
                    drive_ground = Some(sim_ground);
                    world_instances = world;
                    for inst in world_instances.iter_mut() {
                        inst.emission = 1.0;
                    }
                    tiles = Some(stream);
                    drive = Some(state);
                }
                None => crate::log!("[NFSMW-VITA] World index failed"),
            }
        }
        if in_drive && (pad.buttons & SCE_CTRL_START) != 0 {
            crate::log!("[NFSMW-VITA] Back to the garage");
            drive = None;
            drive_ground = None;
            world_instances.clear();
            tiles = None;
        }

        if let Some(state) = drive.as_mut() {
            // Left stick x: steer. The physics' positive steering is right, like the stick's.
            let input = nfsmw_sim::InputState {
                steer: (stick_x as f32 / 128.0).clamp(-1.0, 1.0),
                throttle: if (pad.buttons & SCE_CTRL_CROSS) != 0 { 1.0 } else { 0.0 },
                brake: if (pad.buttons & SCE_CTRL_SQUARE) != 0 { 1.0 } else { 0.0 },
                handbrake: if (pad.buttons & SCE_CTRL_RTRIGGER) != 0 { 1.0 } else { 0.0 },
                ..nfsmw_sim::InputState::default()
            };
            match drive_ground.as_ref() {
                Some(ground) => state.step(&input, ground, frame_seconds),
                None => state.step(&input, &SimGround::empty(), frame_seconds),
            }
        } else {
            // Garage camera: stick orbits, D-Pad / triggers zoom, triangle resets.
            if stick_x.abs() > 20 {
                yaw += (stick_x as f32) * 0.00035;
            }
            if stick_y.abs() > 20 {
                pitch = (pitch - (stick_y as f32) * 0.00035).clamp(-1.2, 1.2);
            }
            if (pad.buttons & SCE_CTRL_UP) != 0 || (pad.buttons & SCE_CTRL_RTRIGGER) != 0 {
                distance = (distance - 0.08).max(1.5);
            }
            if (pad.buttons & SCE_CTRL_DOWN) != 0 || (pad.buttons & SCE_CTRL_LTRIGGER) != 0 {
                distance = (distance + 0.08).min(20.0);
            }
            if (pad.buttons & SCE_CTRL_TRIANGLE) != 0 {
                yaw = 0.8;
                pitch = 0.35;
                distance = 4.5;
            }
            if stick_x.abs() <= 20 && (pad.buttons & (SCE_CTRL_LEFT | SCE_CTRL_RIGHT)) == 0 {
                yaw += 0.005;
            }
        }

        // Camera and frame.
        let (view, camera_pos) = if let Some(state) = drive.as_ref() {
            let (eye, at) = chase_view(&state.car, 8.0, 3.0);
            (glam::camera::rh::view::look_at_mat4(eye, at, Vec3::Z), eye)
        } else {
            let dir_v = Vec3::new(yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin());
            let camera_pos = target + dir_v * distance;
            (glam::camera::rh::view::look_at_mat4(camera_pos, target, Vec3::Z), camera_pos)
        };

        // Streaming: load and unload the tiles around the car (a few per frame at most).
        if let (Some(stream), Some(state), Some(ground)) = (tiles.as_mut(), drive.as_ref(), drive_ground.as_mut()) {
            let p = state.car.position();
            // Physics space back to the world map: (x, y, z) -> (z, -x) on the map plane.
            let (map_x, map_y) = (p.z, -p.x);
            stream.poll_bun(&mut backend);
            // The X0 library streams in beside the tiles: a few solids a frame, each
            // landing mesh splices its waiting scenery into the tile's block.
            stream.poll_shared(&mut backend, &mut world_instances);
            // A frame's spare time goes to loading: quick tiles batch up, a slow card
            // read stands alone instead of stretching the hitch.
            let budget = std::time::Instant::now() + std::time::Duration::from_millis(120);
            for load in stream.update(&mut backend, map_x, map_y, crate::stream::BATCH, Some(budget)) {
                for pack in load.packs {
                    ground.collision.insert(pack);
                }
                stream.commit(load.tile, world_instances.len());
                let mut batch = load.instances;
                for inst in batch.iter_mut() {
                    inst.emission = 1.0;
                }
                world_instances.extend(batch);
            }
            // Under memory pressure the hysteresis margin goes: unload anything
            // stale so streaming can keep up with the budget. Under VRAM pressure
            // several go per frame — one per frame was too slow to outrun the pool
            // running dry (the churn unloaded and reloaded the same tiles instead).
            let pressure = unsafe { crate::sys::mallinfo().fordblks } < 32 * 1024 * 1024;
            for _ in 0..4 {
                let Some(unload) = stream.unload_stale(&mut backend, map_x, map_y, pressure) else {
                    break;
                };
                // Every pack the tile carried goes — a leftover one stays behind as a
                // wall nobody sees.
                for section in &unload.sections {
                    ground.collision.remove(*section);
                }
                // Drop the tile's blocks; clamp the ranges so a stale base cannot panic.
                let scene = clamp_range(unload.scene_base, unload.scene_count, world_instances.len());
                world_instances.drain(scene);
                stream.shift_bases_after(unload.scene_base, unload.scene_count);
            }
        }

        let frame = FrameParams {
            view,
            projection: Projection::PerspectiveInfiniteReverse {
                fov_y: 55.0f32.to_radians(),
                aspect: 960.0 / 544.0,
                // Half a metre: nearer planes shred depth precision at the map's
                // two-kilometre coordinates, and distant buildings z-fight.
                near: 0.5,
            },
            camera_position: camera_pos,
            light_dir: Vec3::new(-0.4, -0.3, -1.0).normalize(),
            clear_color: [1.0, 0.0, 1.0], // DIAG: magenta — sky-dome diagnostic, revert
            fog: None,
            scattering: None,
            surface_light: None,
            camera_cut: false,
            shadow_tuning: None,
        };

        // The frame's draw list: the world plus the posed car, into a reused buffer (a
        // fresh clone of thousands of instances each frame cost real frame time).
        let draw_list: &Vec<blackbox_gfx::Instance> = match drive.as_ref() {
            Some(state) => {
                draw_buffer.clear();
                draw_buffer.extend_from_slice(&world_instances);
                draw_buffer.extend(state.posed());
                &draw_buffer
            }
            None => &garage_instances,
        };

        let _ = backend.render(&frame, draw_list);

        // The next frame's physics budget: the real frame time, clamped so a hitch does not
        // simulate a whole second at once.
        let now_us = unsafe { sceKernelGetSystemTimeWide() };
        let dt_us = now_us.saturating_sub(last_us);
        last_us = now_us;
        frame_seconds = (dt_us as f32 / 1.0e6).clamp(1.0 / 240.0, 1.0 / 15.0);
        // Rate-limited: a line costs ~20 ms of card time, so logging every over-50 ms
        // frame pushed the next frame over 50 ms too — a self-sustaining hitch loop.
        if dt_us > 50_000 && drive.is_some() && now_us.saturating_sub(last_hitch_log_us) > 2_000_000 {
            last_hitch_log_us = now_us;
            let work = tiles.as_mut().map_or((0, 0, 0, 0), TileStream::take_work);
            let (tiles_loaded, uploads, bun, lib) = work;
            crate::log!(
                "[NFSMW-VITA] hitch {} ms: tiles+{tiles_loaded} tex+{uploads} bun+{bun} lib+{lib} heap_free={}M vram={}M ram={}M",
                dt_us / 1000,
                unsafe { crate::sys::mallinfo().fordblks >> 20 },
                unsafe { crate::sys::vglMemFree(0) >> 20 },
                unsafe { crate::sys::vglMemFree(1) >> 20 },
            );
        }

        frame_count += 1;
        if frame_count % 300 == 0 {
            let msg = match (drive.as_ref(), drive_ground.as_ref()) {
                (Some(state), Some(ground)) => {
                    let p = state.car.position();
                    let under = ground.road_y(p.x, p.z, p.y + 5.0);
                    format!(
                        "[NFSMW-VITA] Frame {frame_count}: drive pos=({:.1},{:.1},{:.1}) speed={:.1} road_under={under:?} inst={inst} drawn={drawn} bd={backdrops}/{bd_draws} tiles={tiles} refs={refs} bun={bun_up} lib={lib_up} heap_used={heap_u}M heap_free={heap_f}M vram={vram}M ram={ram}M",
                        p.x,
                        p.y,
                        p.z,
                        state.car.forward_speed(),
                        inst = world_instances.len(),
                        tiles = tiles.as_ref().map_or(0, |s| s.resident_count()),
                        refs = tiles.as_ref().map_or(0, |s| s.ref_count()),
                        bun_up = tiles.as_ref().map_or(0, |s| s.bun_uploaded()),
                        lib_up = tiles.as_ref().map_or(0, |s| s.lib_uploaded()),
                        drawn = crate::backend::last_frame_drawn(),
                        backdrops = crate::backend::last_frame_backdrops(),
                        bd_draws = crate::backend::last_frame_backdrop_draws(),
                        heap_u = unsafe { crate::sys::mallinfo().uordblks / 1024 / 1024 },
                        heap_f = unsafe { crate::sys::mallinfo().fordblks / 1024 / 1024 },
                        vram = unsafe { crate::sys::vglMemFree(0) >> 20 },
                        ram = unsafe { crate::sys::vglMemFree(1) >> 20 },
                    )
                }
                (Some(state), None) => format!(
                    "[NFSMW-VITA] Frame {frame_count}: drive pos=({:.1},{:.1},{:.1}) speed={:.1}",
                    state.car.position().x,
                    state.car.position().y,
                    state.car.position().z,
                    state.car.forward_speed()
                ),
                (None, _) => format!("[NFSMW-VITA] Frame {frame_count}: garage yaw={yaw:.2}"),
            };
            crate::log::line(&msg);
        }

        // Exit on START + SELECT
        if (pad.buttons & (SCE_CTRL_START | SCE_CTRL_SELECT)) == (SCE_CTRL_START | SCE_CTRL_SELECT) {
            crate::log!("[NFSMW-VITA] Exiting...");
            break;
        }
    }
}
