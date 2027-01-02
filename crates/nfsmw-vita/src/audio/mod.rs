//! Engine sound on the Vita's main audio output. The car's sound set comes from the same
//! AttribSys records and Ginsu loops the PC build uses; `blackbox-carsound` drives the mix
//! and a small worker thread renders it through `sceAudioOut`.

mod synth;
mod tuning;

use std::sync::Arc;

use blackbox_carsound::{CarInput, CarSoundTuning, EngineMixer, WheelInput};
use blackbox_vehicle::Vehicle;
use game_install::GameDir;
use nfsmw_data::sound::{EngineLoops, SoundUpgrades};
use nfsmw_sim::InputState;

use synth::{EngineMix, LoopMix, Shared};

/// The car whose sound set the garage and drive scenes use.
const CAR_NAME: &str = "BMWM3GTRE46";

/// The engine voice: main-thread controller plus the audio worker's shared mix slot.
pub struct Audio {
    shared: Arc<Shared>,
    handles: Option<[std::thread::JoinHandle<()>; 2]>,
    tuning: CarSoundTuning,
    mixer: EngineMixer,
}

impl Audio {
    /// Loads the car's engine loops and starts the audio worker. Returns `None` (with a
    /// logged reason) when the data or the audio port is unavailable, so the game keeps
    /// running silently.
    pub fn start(dir: &GameDir) -> Option<Self> {
        let t0 = std::time::Instant::now();
        let bytes = match dir.read(nfsmw_data::shared::ATTRIBUTES_FILE) {
            Ok(bytes) => bytes,
            Err(e) => {
                crate::log!("[NFSMW-VITA] audio: attributes read failed: {e:#}");
                return None;
            }
        };
        let db = match blackbox_attrib::Database::open(&bytes) {
            Ok(db) => db,
            Err(e) => {
                crate::log!("[NFSMW-VITA] audio: attributes parse failed: {e:#}");
                return None;
            }
        };
        let sound = match nfsmw_data::sound::car_sound(&db, CAR_NAME, SoundUpgrades::default()) {
            Ok(sound) => sound,
            Err(e) => {
                crate::log!("[NFSMW-VITA] audio: no sound set for {CAR_NAME}: {e:#}");
                return None;
            }
        };
        let loops = match EngineLoops::load(dir, &sound.engine) {
            Ok(loops) => loops,
            Err(e) => {
                crate::log!("[NFSMW-VITA] audio: loop load failed: {e:#}");
                return None;
            }
        };
        let Some(accel) = loops.accel.as_ref() else {
            crate::log!("[NFSMW-VITA] audio: {CAR_NAME} has no Ginsu accelerate loop");
            return None;
        };
        let accel_min = accel.tables().min_frequency();
        let tuning = tuning::tuning(&sound, accel_min);
        // The database is only needed to read the records above: drop it before the drive's
        // memory peak rather than keeping it in nfsmw-data's session cache.
        drop(db);
        drop(bytes);
        let mut mixer = EngineMixer::new(&tuning);
        mixer.set_redline_sample_available(false);
        let start_mix = EngineMix {
            accel: LoopMix { frequency: sound.engine.min_rpm, volume: 0.0, pitch: 1.0 },
            decel: LoopMix { frequency: sound.engine.min_rpm, volume: 0.0, pitch: 1.0 },
            low_pass_hz: 25_000.0,
            azimuth: 0,
            dry: 1.0,
        };
        let shared = Arc::new(Shared::new(start_mix));
        let Some(handles) = synth::spawn(shared.clone(), loops, start_mix) else {
            return None;
        };
        crate::log!(
            "[NFSMW-VITA] audio: {} engine {} accel={} ({accel_min:.0}..{:.0} Hz) decel={} in {} ms, heap_free={}M",
            sound.car,
            sound.engine.name,
            sound.engine.accel_loop,
            sound.engine.max_rpm,
            sound.engine.decel_loop,
            t0.elapsed().as_millis(),
            crate::sys::heap_info().fordblks >> 20,
        );
        Some(Self { shared, handles: Some(handles), tuning, mixer })
    }

    /// Resets the controller when entering the drive so a new session starts at idle.
    pub fn begin_drive(&mut self) {
        self.mixer = EngineMixer::new(&self.tuning);
        self.mixer.set_redline_sample_available(false);
    }

    /// Mutes the engine when leaving the drive.
    pub fn end_drive(&mut self) {
        self.shared.mute();
    }

    /// Advances the engine controller and hands the new mix to the audio worker.
    pub fn update(&mut self, dt: f32, car: &Vehicle, input: &InputState) {
        let spec = car.powertrain().engine_spec();
        let display_rpm = car.powertrain().rpm_display();
        let span = spec.red_line - spec.idle;
        let rpm_pct = if span > 0.0 { ((display_rpm - spec.idle) / span).clamp(0.0, 1.0) } else { 0.0 };
        let wheels = std::array::from_fn(|i| {
            let wheel = car.wheel(i);
            WheelInput { on_ground: wheel.on_ground, compression: wheel.compression, ..WheelInput::default() }
        });
        let up_dot = (car.rotation() * glam::Vec3::Y).y;
        let car_input = CarInput {
            rpm_pct,
            throttle: input.throttle,
            brake: input.brake,
            gear: car.gear() as i32,
            top_gear: Some(car.powertrain().top_gear() as i32),
            speed: car.linear_velocity().length(),
            nos_active: car.nos_burning(),
            wheels,
            up_dot,
            ..CarInput::default()
        };
        let out = self.mixer.update(dt, &car_input);
        let mix = EngineMix {
            accel: LoopMix {
                frequency: out.accel_loop.frequency,
                volume: out.accel_volume,
                pitch: out.accel_loop.playback_rate,
            },
            decel: LoopMix {
                frequency: out.decel_loop.frequency,
                volume: out.decel_volume,
                pitch: out.decel_loop.playback_rate,
            },
            low_pass_hz: out.low_pass_hz.min(25_000.0),
            azimuth: 0,
            dry: 1.0,
        };
        self.shared.set(mix);
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        self.shared.close();
        if let Some(handles) = self.handles.take() {
            for handle in handles {
                let _ = handle.join();
            }
        }
    }
}
