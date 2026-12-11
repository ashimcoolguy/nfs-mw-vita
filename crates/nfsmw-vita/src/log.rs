//! Appends the game log to `ux0:data/nfsmw/nfsmw.log`: on a real console stdout is
//! invisible without debug plugins, so everything the game reports goes to the memory
//! card as well. Vita3K reads the same file, keeping both worlds on one code path.

use std::fs::File;
use std::io::Write;
use std::sync::{Mutex, PoisonError};

static SINK: Mutex<Option<File>> = Mutex::new(None);

/// Opens the log file for appending. `ux0:data/nfsmw` must exist (the runtime creates
/// it before this runs); without it there is nowhere to log, and stdout still carries
/// the output on the emulator.
pub fn open() {
    let file = std::fs::OpenOptions::new().create(true).append(true).open("ux0:data/nfsmw/nfsmw.log");
    *SINK.lock().unwrap_or_else(PoisonError::into_inner) = file.ok();
}

pub fn line(text: &str) {
    println!("{text}");
    let Ok(mut sink) = SINK.lock() else { return };
    if let Some(file) = sink.as_mut() {
        let _ = writeln!(file, "{text}");
        let _ = file.flush();
    }
}

/// Logs a formatted line to stdout and the memory-card file.
#[macro_export]
macro_rules! log {
    ($($arg:tt)*) => { $crate::log::line(&format!($($arg)*)) };
}
