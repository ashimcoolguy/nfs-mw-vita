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

    let mut pad = SceCtrlData::default();
    let mut frame_count: u64 = 0;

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
                    let tiles: Vec<usize> = index.tiles().take(3).collect();
                    let meshes = drive::load_track(&mut backend, &dir, &index, &tiles, &mut materials);
                    println!("[NFSMW-VITA] World: {} instances from {} tiles", meshes.len(), tiles.len());
                    let centre = index.centre();
                    let mut state = DriveState::new(&model, [centre[0], centre[1]], [0.0, 1.0]);
                    world_instances = meshes;
                    // Drive mode renders the car body through the sim transform.
                    state.body = model.instances.clone();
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
            // Left stick: steer (x) and throttle/brake (y); X gas, square brake, R handbrake.
            let mut input = nfsmw_sim::InputState::default();
            input.steer = (stick_x as f32 / 128.0).clamp(-1.0, 1.0);
            input.throttle = if (pad.buttons & SCE_CTRL_CROSS) != 0 { 1.0 } else { 0.0 };
            input.brake = if (pad.buttons & SCE_CTRL_SQUARE) != 0 { 1.0 } else { 0.0 };
            input.handbrake = if (pad.buttons & SCE_CTRL_RTRIGGER) != 0 { 1.0 } else { 0.0 };
            for _ in 0..2 {
                state.step(&input);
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
                let car_transform = state.transform();
                let mut all = world_instances.clone();
                for inst in &state.body {
                    let mut i = inst.clone();
                    i.transform = car_transform * i.transform;
                    all.push(i);
                }
                all
            }
            None => garage_instances.clone(),
        };

        let _ = backend.render(&frame, &instances);

        frame_count += 1;
        if frame_count % 300 == 0 {
            let msg = match drive.as_ref() {
                Some(state) => format!(
                    "[NFSMW-VITA] Frame {frame_count}: drive pos=({:.1},{:.1}) speed={:.1}\n",
                    state.car.pos[0], state.car.pos[1], state.car.speed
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
