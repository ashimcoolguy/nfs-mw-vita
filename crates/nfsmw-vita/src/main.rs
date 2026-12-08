//! Main entry point for NFS: Most Wanted on PS Vita.
#![allow(unused_imports, dead_code)]

mod backend;
mod drive;
mod loader;
mod physics;
mod stream;
mod sys;
mod texfix;

use std::path::Path;

use backend::VitaGlBackend;
use blackbox_gfx::{FrameParams, Projection, RenderBackend};
use physics::{DriveState, SimGround, chase_view};
use game_install::GameDir;
use glam::Vec3;
use nfsmw_sim::InputState;
use sys::*;

const TRACK: &str = "L2RA";

/// The range `base..base + count` clamped into `len` (a stale base drains nothing).
fn clamp_range(base: usize, count: usize, len: usize) -> std::ops::Range<usize> {
    let start = base.min(len);
    start..(base.saturating_add(count)).min(len)
}

/// Reads the collision packs of tile `t` (the stream hands out the tile index).
fn read_packs(
    dir: &GameDir,
    index: &nfsmw_data::world::WorldIndex,
    t: usize,
) -> Vec<blackbox_collision::CollisionPack> {
    if !index.sections[t].is_spatial() {
        return Vec::new();
    }
    let Ok(mut file) = std::fs::File::open(dir.root().join(&index.stream_file)) else {
        return Vec::new();
    };
    match nfsmw_data::world::load_section(&mut file, t, &index.sections[t]) {
        Ok(data) => data.collision,
        Err(_) => Vec::new(),
    }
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
        sceIoMkdir(b"ux0:data\0".as_ptr(), 0o777);
        sceIoMkdir(b"ux0:data/nfsmw\0".as_ptr(), 0o777);

        sceClibPrintf(
            b"[NFSMW-VITA] Runtime initialized: 444MHz, heap=%u MiB\n\0".as_ptr(),
            _newlib_heap_size_user >> 20,
        );
    }
}

fn main() {
    init_vita_runtime();

    unsafe {
        // Initialize vitaGL with 32 MiB RAM pool
        vglInitExtended(0, 960, 544, 0x2000000, 0);
        glViewport(0, 0, 960, 544);
    }

    let mut backend = VitaGlBackend::new(960, 544);

    println!("[NFSMW-VITA] Searching for game data in ux0:data/nfsmw...");
    let Some(dir) = loader::find_game_data() else {
        println!("[NFSMW-VITA] No game data in ux0:data/nfsmw, nothing to show");
        return;
    };
    println!("[NFSMW-VITA] Found game data");

    let model = match loader::load_car(&mut backend, &dir, "BMWM3GTRE46") {
        Ok(model) => {
            println!("[NFSMW-VITA] Loaded car {} with {} instances", model.name, model.instances.len());
            model
        }
        Err(err) => {
            println!("[NFSMW-VITA] Failed to load car: {err:#}");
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
    let mut frame_seconds: f32 = 1.0 / 60.0;

    // Garage camera orbit parameters (Z-up: XY ground plane in car space, rendered as world z-up).
    let mut yaw: f32 = 0.8;
    let mut pitch: f32 = 0.35;
    let mut distance: f32 = 4.5;
    let target = Vec3::new(0.0, 0.0, 0.6);

    println!("[NFSMW-VITA] Entering main render loop...");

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
            println!("[NFSMW-VITA] Entering drive mode...");
            match stream::TileStream::open(&mut backend, &dir, TRACK) {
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
                    let spawn_updates = stream.update(&mut backend, spawn_map_x, spawn_map_y);
                    let mut sim_ground = SimGround {
                        collision: blackbox_collision::CollisionWorld::new(stream.index.collision_grid.clone()),
                        surfaces: nfsmw_data::car::physics::SurfaceTable::default(),
                        prop_boxes: Vec::new(),
                    };
                    let mut world: Vec<blackbox_gfx::Instance> = Vec::new();
                    for load in spawn_updates {
                        // The pack goes in with `insert`: the grid already indexes the
                        // install's sections (the game streams them the same way).
                        for pack in read_packs(&dir, &stream.index, load.tile) {
                            sim_ground.collision.insert(pack);
                        }
                        let prop_base = sim_ground.prop_boxes.len();
                        sim_ground.prop_boxes.extend(load.prop_boxes);
                        stream.commit(load.tile, world.len(), prop_base);
                        world.extend(load.instances);
                    }
                    println!(
                        "[NFSMW-VITA] World: {} instances, {} tiles resident, {} prop boxes",
                        world.len(),
                        stream.resident_count(),
                        sim_ground.prop_boxes.len()
                    );
                    // Road height: a ray straight down through the loaded packs at the
                    // spawn point (the game's own placement ray), not a guess from bounds.
                    let spawn_phys = [-spawn_map_y, spawn_map_x];
                    let ground_z = sim_ground.road_y(spawn_phys[0], spawn_phys[1], 300.0).unwrap_or(145.0);
                    println!("[NFSMW-VITA] Road height at spawn ({spawn_map_x:.0},{spawn_map_y:.0}) tile {}: {ground_z:.1}", stream.index.sections[spawn_tile].name);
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
                            println!("[NFSMW-VITA] physics: {} kg, spawn {:?}", phys.spec.mass, spawn);
                            DriveState::new(&model, phys.spec, phys.walls, spawn, 0.0, &sim_ground, ground_z)
                        }
                        None => {
                            println!("[NFSMW-VITA] physics unavailable, example car");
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
                None => println!("[NFSMW-VITA] World index failed"),
            }
        }
        if in_drive && (pad.buttons & SCE_CTRL_START) != 0 {
            println!("[NFSMW-VITA] Back to the garage");
            drive = None;
            drive_ground = None;
            world_instances.clear();
            tiles = None;
        }

        if let Some(state) = drive.as_mut() {
            // Left stick x: steer. The physics' positive steering is right, like the stick's.
            let mut input = nfsmw_sim::InputState::default();
            input.steer = (stick_x as f32 / 128.0).clamp(-1.0, 1.0);
            input.throttle = if (pad.buttons & SCE_CTRL_CROSS) != 0 { 1.0 } else { 0.0 };
            input.brake = if (pad.buttons & SCE_CTRL_SQUARE) != 0 { 1.0 } else { 0.0 };
            input.handbrake = if (pad.buttons & SCE_CTRL_RTRIGGER) != 0 { 1.0 } else { 0.0 };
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
            for load in stream.update(&mut backend, map_x, map_y) {
                for pack in read_packs(&dir, &stream.index, load.tile) {
                    ground.collision.insert(pack);
                }
                let prop_base = ground.prop_boxes.len();
                ground.prop_boxes.extend(load.prop_boxes);
                stream.commit(load.tile, world_instances.len(), prop_base);
                let mut batch = load.instances;
                for inst in batch.iter_mut() {
                    inst.emission = 1.0;
                }
                world_instances.extend(batch);
            }
            if let Some(unload) = stream.unload_far(&mut backend, map_x, map_y) {
                if unload.section != 0 {
                    ground.collision.remove(unload.section);
                }
                // Drop the tile's blocks; clamp the ranges so a stale base cannot panic.
                let scene = clamp_range(unload.scene_base, unload.scene_count, world_instances.len());
                world_instances.drain(scene);
                let props = clamp_range(unload.prop_base, unload.prop_count, ground.prop_boxes.len());
                ground.prop_boxes.drain(props);
                stream.shift_bases_after(unload.scene_base, unload.scene_count, unload.prop_base, unload.prop_count);
            }
        }

        let frame = FrameParams {
            view,
            projection: Projection::PerspectiveInfiniteReverse {
                fov_y: 55.0f32.to_radians(),
                aspect: 960.0 / 544.0,
                near: 0.1,
            },
            camera_position: camera_pos,
            light_dir: Vec3::new(-0.4, -0.3, -1.0).normalize(),
            clear_color: [0.15, 0.13, 0.10],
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

        frame_count += 1;
        if frame_count % 300 == 0 {
            let msg = match drive.as_ref() {
                Some(state) => format!(
                    "[NFSMW-VITA] Frame {frame_count}: drive pos=({:.1},{:.1},{:.1}) speed={:.1}\n",
                    state.car.position().x,
                    state.car.position().y,
                    state.car.position().z,
                    state.car.forward_speed()
                ),
                None => format!("[NFSMW-VITA] Frame {frame_count}: garage yaw={yaw:.2}\n"),
            };
            unsafe {
                sceClibPrintf(msg.as_ptr());
            }
        }

        // Exit on START + SELECT
        if (pad.buttons & (SCE_CTRL_START | SCE_CTRL_SELECT)) == (SCE_CTRL_START | SCE_CTRL_SELECT) {
            println!("[NFSMW-VITA] Exiting...");
            break;
        }
    }
}
