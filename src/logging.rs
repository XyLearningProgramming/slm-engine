//! The engine logs through the `log` facade, as vLLM's modules log through `vllm.logger`:
//! the only lines are the engine's own, gated on `Config::log_level`, so a default engine
//! stays silent even under a host that logs debug. The program that runs it decides where
//! the lines go.

use log::LevelFilter;
use log::Log;
use log::Metadata;
use log::Record;
use std::io::Write;

/// Installs a logger that writes to standard error, unless the program installed its own, and
/// sets the level. A program calls it once, before it builds an engine.
pub fn init(level: LevelFilter) {
    if log::set_boxed_logger(Box::new(Stderr)).is_ok() {
        log::set_max_level(level);
    }
}

/// Raises the level the process logs at when an engine starts. It never lowers the level, so a
/// program that logs more keeps its own.
pub(crate) fn raise_level(level: LevelFilter) {
    if level > log::max_level() {
        log::set_max_level(level);
    }
}

struct Stderr;

impl Log for Stderr {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record) {
        // As vLLM configures only its own loggers, the lines of other libraries are left out.
        if self.enabled(record.metadata()) && record.target().starts_with("slm_engine") {
            let _ = writeln!(
                std::io::stderr(),
                "{} {}: {}",
                record.level(),
                record.target(),
                record.args()
            );
        }
    }

    fn flush(&self) {}
}
