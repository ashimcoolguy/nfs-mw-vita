//! Appends the game log to `ux0:data/nfsmw/nfsmw.log`: on a real console stdout is
//! invisible without debug plugins, so everything the game reports goes to the memory
//! card as well. Vita3K reads the same file, keeping both worlds on one code path.

use std::fs::File;
use std::io::Write;
use std::sync::{Mutex, PoisonError};

/// Lines queue here between flushes: one card write costs ~20 ms, and a line per
/// flush (the streaming start's bursts of one line per texture) stretched whole
/// frames by itself. The queue flushes as one write every 2 s.
static SINK: Mutex<Sink> = Mutex::new(Sink::None);

enum Sink {
    None,
    Buffering { file: File, queue: String, last_flush: std::time::Instant },
}

/// Opens the log file for appending. `ux0:data/nfsmw` must exist (the runtime creates
/// it before this runs); without it there is nowhere to log, and stdout still carries
/// the output on the emulator.
pub fn open() {
    let file = std::fs::OpenOptions::new().create(true).append(true).open("ux0:data/nfsmw/nfsmw.log");
    let sink = match file {
        Ok(file) => Sink::Buffering { file, queue: String::new(), last_flush: std::time::Instant::now() },
        Err(_) => Sink::None,
    };
    *SINK.lock().unwrap_or_else(PoisonError::into_inner) = sink;
}

const FLUSH_EVERY: std::time::Duration = std::time::Duration::from_secs(2);
/// The hard cap on the queue: a streaming burst (a line per texture) must not grow it
/// unbounded between time checks.
const QUEUE_CAP: usize = 256 * 1024;

pub fn line(text: &str) {
    println!("{text}");
    let Ok(mut sink) = SINK.lock() else { return };
    let Sink::Buffering { file, queue, last_flush } = &mut *sink else { return };
    queue.push_str(text);
    queue.push('\n');
    if last_flush.elapsed() < FLUSH_EVERY && queue.len() < QUEUE_CAP {
        return;
    }
    let _ = file.write_all(queue.as_bytes());
    queue.clear();
    *last_flush = std::time::Instant::now();
}

/// Logs a formatted line to stdout and the memory-card file.
#[macro_export]
macro_rules! log {
    ($($arg:tt)*) => { $crate::log::line(&format!($($arg)*)) };
}
