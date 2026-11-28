//! Main entry point for NFS: Most Wanted on PS Vita.
#![allow(unused_imports, dead_code)]

mod backend;
mod drive;
mod loader;
mod sys;

use std::path::Path;

use backend::VitaGlBackend;
use blackbox_gfx::{FrameParams, Projection, RenderBackend};
use drive::{DriveState, chase_view};
use glam::Vec3;
use nfsmw_sim::InputState;
use sys::*;

const TRACK: &str = "L2RA";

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

    let model = match loader::load_car(&mut backend, &dir, "BMWM3GTR") {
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
    let mut drive_ground: Option<drive::SimGround> = None;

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
            let index = nfsmw_data::world::WorldIndex::open(&dir, TRACK);
            match index {
                Ok(index) => {
                    let mut materials = std::collections::HashMap::new();
                    let centre = index.centre();
                    // The spatial sections nearest the spawn point, plus the one shared
                    // section that resolves their external meshes (X0 holds the track's
                    // common solids; loading every shared section overflows the heap).
                    let nearest: Vec<usize> = {
                        let mut v: Vec<usize> = index.tiles().collect();
                        v.sort_by(|&a, &b| {
                            let ca = index.sections[a].center;
                            let cb = index.sections[b].center;
                            let da = (ca[0] - centre[0]).powi(2) + (ca[1] - centre[1]).powi(2);
                            let db = (cb[0] - centre[0]).powi(2) + (cb[1] - centre[1]).powi(2);
                            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                        });
                        v.truncate(4);
                        v
                    };
                    // X0 (section number 2400) carries the tiles' external meshes; the
                    // Y0 texture pool is read selectively in `load_track`, straight from
                    // the stream (parsing it whole overflows the heap).
                    let mut tiles: Vec<usize> = index
                        .shared()
                        .filter(|&t| index.sections[t].number == 2400)
                        .collect();
                    if let Some(y0) = index.shared().find(|&t| index.sections[t].number == 2500) {
                        tiles.push(y0);
                    }
                    tiles.extend(&nearest);
                    let meshes = drive::load_track(&mut backend, &dir, &index, &tiles, &mut materials);
                    println!("[NFSMW-VITA] World: {} instances from {} tiles", meshes.len(), tiles.len());
                    // Road height: the z band of the nearest tile's road solids.
                    let ground_z = drive::road_height(&dir, &index, &nearest).unwrap_or(145.0);
                    println!("[NFSMW-VITA] Road height at spawn: {ground_z:.1}");
                    // The game's own collision packs: the ground, walls and barriers the
                    // physics drives on, plus the surfaces' grip from attributes.bin.
                    let mut sim_ground = {
                        let grid = index.collision_grid.clone();
                        let mut g = drive::SimGround {
                            collision: blackbox_collision::CollisionWorld::new(grid),
                            surfaces: nfsmw_data::car::physics::SurfaceTable::default(),
                            prop_boxes: Vec::new(),
                        };
                        let mut file = std::fs::File::open(dir.root().join(&index.stream_file)).unwrap();
                        for &t in &nearest {
                            if let Ok(data) = nfsmw_data::world::load_section(&mut file, t, &index.sections[t]) {
                                for pack in data.collision {
                                    g.collision.insert(pack);
                                }
                                // Placed props (parked cars among them) have no collision-pack
                                // geometry: their spawner-linked instances carry an OBB each.
                                for scenery in &data.scenery {
                                    for (i, inst) in scenery.instances.iter().enumerate() {
                                        let Some(info) = scenery.info_of(inst) else { continue };
                                        if !scenery.override_hooks.iter().any(|h| h.instance_index as usize == i)
                                        {
                                            continue;
                                        }
                                        let m = inst.matrix_columns();
                                        let centre_r = Vec3::new(m[3][0], m[3][1], m[3][2]);
                                        // The instance's own bounds give the box its size: a
                                        // car is roughly 4.5 x 1.5 x 1.8 m here.
                                        let half_r = Vec3::new(
                                            ((inst.bbox_max[0] - inst.bbox_min[0]) * 0.5).max(0.8),
                                            ((inst.bbox_max[1] - inst.bbox_min[1]) * 0.5).max(0.6),
                                            ((inst.bbox_max[2] - inst.bbox_min[2]) * 0.5).max(1.0),
                                        );
                                        // bConvertToBond: render (x, y, z) -> physics (-y, z, x);
                                        // the axes map the same way (rows are directions).
                                        let axes = [
                                            Vec3::new(-m[0][1], m[0][2], m[0][0]),
                                            Vec3::new(-m[1][1], m[1][2], m[1][0]),
                                            Vec3::new(-m[2][1], m[2][2], m[2][0]),
                                        ];
                                        g.prop_boxes.push(drive::PropBox {
                                            centre: Vec3::new(-centre_r.y, centre_r.z, centre_r.x),
                                            axes,
                                            half: half_r,
                                        });
                                    }
                                }
                            }
                        }
                        println!("[NFSMW-VITA] {} prop boxes", g.prop_boxes.len());
                        g
                    };
                    // The real vehicle physics: the M3 GTR's own pvehicle record. The physics
                    // data also carries the road-surface grip table.
                    let phys_data = nfsmw_data::car::physics::PhysicsData::load(&dir).ok();
                    sim_ground.surfaces = phys_data
                        .as_ref()
                        .map(|d| d.surfaces.clone())
                        .unwrap_or_default();
                    let phys = phys_data.as_ref().and_then(|d| d.car("BMWM3GTR").ok());
                    // The spawn in physics space: bConvertToBond maps the render centre
                    // (x, y, z) to physics (-y, z, x).
                    let spawn = [-centre[1], ground_z, centre[0]];
                    let mut state = match phys {
                        Some(phys) => {
                            println!("[NFSMW-VITA] physics: {} kg, spawn {:?}", phys.spec.mass, spawn);
                            DriveState::new(
                                &model,
                                phys.spec,
                                phys.walls,
                                spawn,
                                0.0,
                                &sim_ground,
                                ground_z,
                            )
                        }
                        None => {
                            println!("[NFSMW-VITA] physics unavailable, example car");
                            let example = blackbox_vehicle::VehicleSpec::example();
                            let example_walls = nfsmw_data::car::physics::WallSpec {
                                friction: [0.8, 0.6],
                                elasticity: Vec3::ZERO,
                                moment_scale: Vec3::ONE,
                            };
                            DriveState::new(
                                &model,
                                example,
                                example_walls,
                                spawn,
                                0.0,
                                &sim_ground,
                                ground_z,
                            )
                        }
                    };
                    let _ = &state;
                    drive_ground = Some(sim_ground);
                    world_instances = meshes;
                    for inst in world_instances.iter_mut() {
                        inst.emission = 1.0;
                    }
                    drive = Some(state);
                }
                Err(e) => println!("[NFSMW-VITA] World index failed: {e:#}"),
            }
        }
        if in_drive && (pad.buttons & SCE_CTRL_START) != 0 {
            println!("[NFSMW-VITA] Back to the garage");
            drive = None;
            world_instances.clear();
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
                None => state.step(&input, &drive::SimGround::empty(), frame_seconds),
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

        let instances: Vec<blackbox_gfx::Instance> = match drive.as_ref() {
            Some(state) => {
                let mut all = world_instances.clone();
                all.extend(state.posed());
                all
            }
            None => garage_instances.clone(),
        };

        let _ = backend.render(&frame, &instances);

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
                    state.car.position().x, state.car.position().y, state.car.position().z,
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
