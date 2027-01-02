//! The `sceAudioOut` worker: renders the accelerate and decelerate Ginsu loops into 48 kHz
//! stereo blocks. Same resampling and loop drive as the PC engine voice, without `kira`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use blackbox_ginsu::{GinsuData, GinsuSynth, SynthParams};
use nfsmw_data::sound::EngineLoops;

/// Main audio port rate: the Vita requires 48 kHz on this port.
const SAMPLE_RATE: i32 = 48_000;
/// Frames per output block (multiple of 64, ~10.7 ms).
const BLOCK_FRAMES: usize = 512;
/// Samples one synthesiser renders at once.
const CHUNK: usize = 256;

/// What one loop should sound like right now.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopMix {
    /// Target frequency in the loop's units (engine "RPM").
    pub frequency: f32,
    /// Linear volume.
    pub volume: f32,
    /// Playback rate multiplier (1 = natural).
    pub pitch: f32,
}

impl Default for LoopMix {
    fn default() -> Self {
        Self { frequency: 0.0, volume: 0.0, pitch: 1.0 }
    }
}

/// What the engine should sound like right now.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineMix {
    pub accel: LoopMix,
    pub decel: LoopMix,
    pub low_pass_hz: f32,
    pub azimuth: u16,
    pub dry: f32,
}

impl Default for EngineMix {
    fn default() -> Self {
        Self { accel: LoopMix::default(), decel: LoopMix::default(), low_pass_hz: 25_000.0, azimuth: 0, dry: 1.0 }
    }
}

/// The shared mix slot between the main thread and the audio worker.
pub struct Shared {
    mix: Mutex<EngineMix>,
    closed: AtomicBool,
}

impl Shared {
    pub fn new(start: EngineMix) -> Self {
        Self { mix: Mutex::new(start), closed: AtomicBool::new(false) }
    }

    pub fn set(&self, mix: EngineMix) {
        if let Ok(mut slot) = self.mix.lock() {
            *slot = mix;
        }
    }

    pub fn mute(&self) {
        if let Ok(mut slot) = self.mix.lock() {
            slot.accel.volume = 0.0;
            slot.decel.volume = 0.0;
        }
    }

    pub fn latest(&self, fallback: EngineMix) -> EngineMix {
        match self.mix.try_lock() {
            Ok(slot) => *slot,
            Err(_) => fallback,
        }
    }

    pub fn close(&self) {
        self.closed.store(true, Ordering::Relaxed);
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Relaxed)
    }
}

/// Spawns the audio worker; `None` when the thread could not start.
pub fn spawn(shared: Arc<Shared>, loops: EngineLoops, start: EngineMix) -> Option<std::thread::JoinHandle<()>> {
    let spawn = std::thread::Builder::new()
        .name("engine-audio".into())
        .stack_size(256 * 1024)
        .spawn(move || run(shared, loops, start));
    match spawn {
        Ok(handle) => Some(handle),
        Err(e) => {
            crate::log!("[NFSMW-VITA] audio: worker spawn failed: {e}");
            None
        }
    }
}

fn run(shared: Arc<Shared>, loops: EngineLoops, start: EngineMix) {
    let port = unsafe {
        crate::sys::sceAudioOutOpenPort(
            crate::sys::SCE_AUDIO_OUT_PORT_TYPE_MAIN,
            BLOCK_FRAMES as i32,
            SAMPLE_RATE,
            crate::sys::SCE_AUDIO_OUT_MODE_STEREO,
        )
    };
    if port < 0 {
        crate::log!("[NFSMW-VITA] audio: sceAudioOutOpenPort failed: {port:#x}");
        return;
    }
    crate::log!("[NFSMW-VITA] audio: port {port}, {BLOCK_FRAMES} frames at {SAMPLE_RATE} Hz");
    let Some(mut synth) = Synth::new(loops, start) else {
        unsafe {
            crate::sys::sceAudioOutReleasePort(port);
        }
        return;
    };
    let mut out = vec![0i16; BLOCK_FRAMES * 2];
    let mut mix = start;
    while !shared.is_closed() {
        mix = shared.latest(mix);
        synth.render(mix, &mut out);
        let res = unsafe { crate::sys::sceAudioOutOutput(port, out.as_ptr().cast()) };
        if res < 0 {
            crate::log!("[NFSMW-VITA] audio: sceAudioOutOutput failed: {res:#x}");
            break;
        }
    }
    unsafe {
        crate::sys::sceAudioOutOutput(port, core::ptr::null());
        crate::sys::sceAudioOutReleasePort(port);
    }
    crate::log!("[NFSMW-VITA] audio: worker stopped");
}

/// The two loops, resampled to the device rate and summed.
struct Synth {
    accel: Stream,
    decel: Option<Stream>,
    filter: LowPass,
}

impl Synth {
    fn new(loops: EngineLoops, start: EngineMix) -> Option<Self> {
        let accel = Stream::new(loops.accel.as_ref()?, start.accel.frequency)?;
        let decel = match loops.decel {
            Some(data) => match Stream::new(&data, start.decel.frequency) {
                Some(stream) => Some(stream),
                None => {
                    crate::log!("[NFSMW-VITA] audio: decel loop synth failed; playing accel only");
                    None
                }
            },
            None => None,
        };
        Some(Self { accel, decel, filter: LowPass::default() })
    }

    fn render(&mut self, mix: EngineMix, out: &mut [i16]) {
        let dt = 1.0 / f64::from(SAMPLE_RATE);
        let cutoff = if mix.low_pass_hz.is_finite() { mix.low_pass_hz.clamp(0.0, 25_000.0) } else { 25_000.0 };
        self.filter.set(cutoff, SAMPLE_RATE as f32);
        for frame in out.chunks_exact_mut(2) {
            let mut sample = self.accel.sample(mix.accel, dt);
            if let Some(decel) = self.decel.as_mut() {
                sample += decel.sample(mix.decel, dt);
            }
            sample = self.filter.process(sample);
            let s = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
            frame[0] = s;
            frame[1] = s;
        }
    }
}

/// One loop's synthesiser and the linear resampler that brings it to the device rate.
struct Stream {
    synth: GinsuSynth,
    rate: f64,
    buffer: [f32; CHUNK],
    index: usize,
    previous: f32,
    next: f32,
    position: f64,
}

impl Stream {
    fn new(data: &Arc<GinsuData>, start: f32) -> Option<Self> {
        let min = data.tables().min_frequency();
        let frequency = if start.is_finite() { start.max(min) } else { min };
        let synth = match GinsuSynth::new(data.clone(), frequency) {
            Ok(synth) => synth,
            Err(e) => {
                crate::log!("[NFSMW-VITA] audio: GinsuSynth init failed: {e}");
                return None;
            }
        };
        let rate = f64::from(data.tables().sample_rate());
        Some(Self { synth, rate, buffer: [0.0; CHUNK], index: CHUNK, previous: 0.0, next: 0.0, position: 0.0 })
    }

    /// The next output sample at `dt` seconds per output frame.
    fn sample(&mut self, drive: LoopMix, dt: f64) -> f32 {
        let frequency = if drive.frequency.is_finite() { drive.frequency.clamp(0.0, 100_000.0) } else { 0.0 };
        let volume = if drive.volume.is_finite() { drive.volume.clamp(0.0, 4.0) } else { 0.0 };
        let pitch = if drive.pitch.is_finite() { drive.pitch.clamp(0.05, 8.0) } else { 1.0 };
        self.position += self.rate * f64::from(pitch) * dt;
        while self.position >= 1.0 {
            self.position -= 1.0;
            self.previous = self.next;
            if self.index == CHUNK {
                self.synth.render(&SynthParams::new(frequency).with_volume(volume), &mut self.buffer);
                self.index = 0;
            }
            self.next = self.buffer[self.index];
            self.index += 1;
        }
        self.previous + (self.next - self.previous) * self.position as f32
    }
}

/// One-pole low-pass for the engine loop cutoff; transparent when the cutoff is near Nyquist.
#[derive(Default)]
struct LowPass {
    state: f32,
    alpha: f32,
}

impl LowPass {
    fn set(&mut self, hz: f32, rate: f32) {
        self.alpha = if hz >= rate * 0.45 {
            1.0
        } else if hz <= 0.0 {
            0.0
        } else {
            1.0 - (-core::f32::consts::TAU * hz / rate).exp()
        };
    }

    fn process(&mut self, x: f32) -> f32 {
        self.state += self.alpha * (x - self.state);
        self.state
    }
}
