//! Main entry point for NFS: Most Wanted on PS Vita.
#![allow(unused_imports, dead_code)]

mod backend;
mod loader;
mod sys;

use std::path::Path;
use backend::VitaGlBackend;
use blackbox_gfx::{Fog, FrameParams, Projection, RenderBackend};
use glam::{Mat4, Vec3};
use sys::*;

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
    let (instances, model_name) = if let Some(dir) = loader::find_game_data() {
        println!("[NFSMW-VITA] Found game data");
        match loader::load_car(&mut backend, &dir, "BMWM3GTR") {
            Ok(model) => {
                println!(
                    "[NFSMW-VITA] Loaded car {} with {} instances",
                    model.name,
                    model.instances.len()
                );
                (model.instances, model.name)
            }
            Err(err) => {
                println!("[NFSMW-VITA] Failed to load car: {err:#}, falling back to test cube");
                let (_mesh, inst) = loader::create_test_cube(&mut backend);
                (vec![inst], "Test Cube (Fallback)".to_string())
            }
        }
    } else {
        println!("[NFSMW-VITA] No game data in ux0:data/nfsmw, using test cube");
        let (_mesh, inst) = loader::create_test_cube(&mut backend);
        (vec![inst], "Test Cube".to_string())
    };

    println!("[NFSMW-VITA] Scene initialized: {}", model_name);

    let mut pad = SceCtrlData::default();
    let mut frame_count: u64 = 0;

    // Camera orbit parameters (Z-up coordinate system: XY ground plane, +Z height)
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

        // Left analog stick: orbit yaw & pitch
        let stick_x = (pad.lx as i32) - 128;
        let stick_y = (pad.ly as i32) - 128;
        if stick_x.abs() > 20 {
            yaw += (stick_x as f32) * 0.00035;
        }
        if stick_y.abs() > 20 {
            pitch = (pitch - (stick_y as f32) * 0.00035).clamp(-1.2, 1.2);
        }

        // D-Pad / Triggers: zoom distance
        if (pad.buttons & SCE_CTRL_UP) != 0 || (pad.buttons & SCE_CTRL_RTRIGGER) != 0 {
            distance = (distance - 0.08).max(1.5);
        }
        if (pad.buttons & SCE_CTRL_DOWN) != 0 || (pad.buttons & SCE_CTRL_LTRIGGER) != 0 {
            distance = (distance + 0.08).min(20.0);
        }

        // Triangle: reset camera
        if (pad.buttons & SCE_CTRL_TRIANGLE) != 0 {
            yaw = 0.8;
            pitch = 0.35;
            distance = 4.5;
        }

        // Auto-spin slightly if idle
        if stick_x.abs() <= 20 && (pad.buttons & (SCE_CTRL_LEFT | SCE_CTRL_RIGHT)) == 0 {
            yaw += 0.005;
        }

        // Calculate camera position in Z-up coordinate system
        let dir = Vec3::new(yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin());
        let camera_pos = target + dir * distance;
        let view = glam::camera::rh::view::look_at_mat4(camera_pos, target, Vec3::Z);

        let frame = FrameParams {
            view,
            projection: Projection::PerspectiveInfiniteReverse {
                fov_y: 55.0f32.to_radians(),
                aspect: 960.0 / 544.0,
                near: 0.1,
            },
            camera_position: camera_pos,
            light_dir: Vec3::new(-0.4, -0.3, -1.0).normalize(),
            // NFSMW signature sepia atmosphere clear color
            clear_color: [0.15, 0.13, 0.10],
            fog: None,
            scattering: None,
            surface_light: None,
            camera_cut: false,
            shadow_tuning: None,
        };

        let _ = backend.render(&frame, &instances);

        frame_count += 1;
        if frame_count % 300 == 0 {
            unsafe {
                sceClibPrintf(
                    b"[NFSMW-VITA] Frame %llu: yaw=%.2f pitch=%.2f dist=%.2f\n\0".as_ptr(),
                    frame_count,
                    yaw as f64,
                    pitch as f64,
                    distance as f64,
                );
            }
        }

        // Exit on START + SELECT
        if (pad.buttons & (SCE_CTRL_START | SCE_CTRL_SELECT)) == (SCE_CTRL_START | SCE_CTRL_SELECT) {
            println!("[NFSMW-VITA] Exiting...");
            break;
        }
    }
}
