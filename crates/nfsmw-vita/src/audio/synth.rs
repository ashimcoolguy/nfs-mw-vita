//! The `sceAudioOut` worker: renders the accelerate and decelerate Ginsu loops into 48 kHz
//! stereo blocks. Same resampling and loop drive as the PC engine voice, without `kira`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};

use blackbox_ginsu::{GinsuData, GinsuSynth, SynthParams};
use nfsmw_data::sound::EngineLoops;

/// Main audio port rate: the Vita requires 48 kHz on this port.
const SAMPLE_RATE: i32 = 48_000;
/// Frames per output block (multiple of 64, ~10.7 ms).
const BLOCK_FRAMES: usize = 512;
/// Rendered blocks kept ahead of the output thread.
const RING: usize = 3;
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

/// Spawns the render and output threads; `None` when a thread could not start.
pub fn spawn(shared: Arc<Shared>, loops: EngineLoops, start: EngineMix) -> Option<[std::thread::JoinHandle<()>; 2]> {
    // `sceAudioOutOutput` blocks until only a fraction of a millisecond before the next
    // block is due, so the thread that calls it must never render in between: a render
    // thread fills a small ring of finished blocks and the output thread only drains it.
    let (ready_tx, ready_rx) = sync_channel::<Vec<i16>>(RING);
    let (recycle_tx, recycle_rx) = sync_channel::<Vec<i16>>(RING);
    let render_shared = shared.clone();
    let render = std::thread::Builder::new()
        .name("engine-render".into())
        .stack_size(256 * 1024)
        .spawn(move || run_render(render_shared, loops, start, ready_tx, recycle_rx));
    let render = match render {
        Ok(handle) => handle,
        Err(e) => {
            crate::log!("[NFSMW-VITA] audio: render thread spawn failed: {e}");
            return None;
        }
    };
    let output = std::thread::Builder::new()
        .name("engine-output".into())
        .stack_size(128 * 1024)
        .spawn(move || run_output(shared, ready_rx, recycle_tx));
    match output {
        Ok(handle) => Some([render, handle]),
        Err(e) => {
            crate::log!("[NFSMW-VITA] audio: output thread spawn failed: {e}");
            None
        }
    }
}

fn run_render(
    shared: Arc<Shared>,
    loops: EngineLoops,
    start: EngineMix,
    ready: SyncSender<Vec<i16>>,
    recycle: Receiver<Vec<i16>>,
) {
    let Some(mut synth) = Synth::new(loops, start) else {
        return;
    };
    // Above the main render thread (0x60) but below the output thread: a heavy frame must
    // not starve the ring, while the output thread always gets a block on time.
    unsafe {
        let id = crate::sys::sceKernelGetThreadId();
        crate::sys::sceKernelChangeThreadPriority(id, 0x50);
    }
    let mut pool: Vec<Vec<i16>> = (0..RING).map(|_| vec![0i16; BLOCK_FRAMES * 2]).collect();
    let mut mix = start;
    let (mut blocks, mut sum_us, mut max_us) = (0u64, 0u64, 0u64);
    while !shared.is_closed() {
        let mut buf = match pool.pop() {
            Some(buf) => buf,
            None => match recycle.recv() {
                Ok(buf) => buf,
                Err(_) => break,
            },
        };
        mix = shared.latest(mix);
        let t0 = unsafe { crate::sys::sceKernelGetSystemTimeWide() };
        synth.render(mix, &mut buf);
        let us = unsafe { crate::sys::sceKernelGetSystemTimeWide() } - t0;
        blocks += 1;
        sum_us += us;
        max_us = max_us.max(us);
        if blocks % 512 == 0 {
            crate::log!("[NFSMW-VITA] audio stats: render avg {} us max {} us", sum_us / blocks, max_us);
        }
        if ready.send(buf).is_err() {
            break;
        }
        while let Ok(buf) = recycle.try_recv() {
            pool.push(buf);
        }
    }
}

fn run_output(shared: Arc<Shared>, ready: Receiver<Vec<i16>>, recycle: SyncSender<Vec<i16>>) {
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
    // The main render thread runs at 0x60; audio must wake up for every block on time.
    let priority = unsafe {
        let id = crate::sys::sceKernelGetThreadId();
        crate::sys::sceKernelChangeThreadPriority(id, 0x40)
    };
    crate::log!(
        "[NFSMW-VITA] audio: port {port}, {BLOCK_FRAMES} frames at {SAMPLE_RATE} Hz, worker priority {} (set {priority})",
        unsafe { crate::sys::sceKernelGetThreadCurrentPriority() }
    );
    let (mut blocks, mut sum_us, mut max_us) = (0u64, 0u64, 0u64);
    loop {
        let Ok(buf) = ready.recv() else { break };
        let t0 = unsafe { crate::sys::sceKernelGetSystemTimeWide() };
        let res = unsafe { crate::sys::sceAudioOutOutput(port, buf.as_ptr().cast()) };
        let us = unsafe { crate::sys::sceKernelGetSystemTimeWide() } - t0;
        if res < 0 {
            crate::log!("[NFSMW-VITA] audio: sceAudioOutOutput failed: {res:#x}");
            break;
        }
        blocks += 1;
        sum_us += us;
        max_us = max_us.max(us);
        if blocks % 256 == 0 {
            crate::log!("[NFSMW-VITA] audio stats: output avg {} us max {} us", sum_us / blocks, max_us);
        }
        if recycle.send(buf).is_err() {
            break;
        }
        if shared.is_closed() {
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
