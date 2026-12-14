//! `ROSEMARY_FRAME_STATS`: a file a launcher reads to show the frame rate.
//!
//! About once a second the file is replaced whole with three lines about the
//! second just past: `frames <count>`, `seconds <length>` and `worst_ms
//! <longest gap between two presents>`. Nothing is written while nothing is
//! presented, so a launcher takes a file older than a second or two as a stall.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(super) const ENV: &str = "ROSEMARY_FRAME_STATS";

/// How long one report covers.
const PERIOD: Duration = Duration::from_secs(1);

struct Period {
    start: Instant,
    last: Instant,
    frames: u32,
    worst: Duration,
}

impl Period {
    fn new(now: Instant) -> Self {
        Self {
            start: now,
            last: now,
            frames: 0,
            worst: Duration::ZERO,
        }
    }

    /// Count a present at `now`, and give the report once the period is over.
    fn presented(&mut self, now: Instant) -> Option<String> {
        self.frames += 1;
        self.worst = self.worst.max(now - self.last);
        self.last = now;
        let length = now - self.start;
        if length < PERIOD {
            return None;
        }
        let report = format!(
            "frames {}\nseconds {:.3}\nworst_ms {:.2}\n",
            self.frames,
            length.as_secs_f64(),
            self.worst.as_secs_f64() * 1000.0
        );
        *self = Self::new(now);
        Some(report)
    }
}

static PERIOD_NOW: Mutex<Option<Period>> = Mutex::new(None);

fn path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        std::env::var_os(ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    })
    .as_deref()
}

/// Note that a frame reached the presentation engine.
pub(super) fn presented() {
    let Some(path) = path() else {
        return;
    };
    let now = Instant::now();
    let report = {
        let mut period = PERIOD_NOW.lock().unwrap_or_else(|e| e.into_inner());
        period
            .get_or_insert_with(|| Period::new(now))
            .presented(now)
    };
    if let Some(report) = report {
        // Renamed into place, so a reader never sees half a report.
        let partial = path.with_extension("part");
        if std::fs::write(&partial, report).is_ok() {
            let _ = std::fs::rename(&partial, path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_covers_the_period_with_its_longest_gap() {
        let start = Instant::now();
        let mut period = Period::new(start);
        let at = |ms| start + Duration::from_millis(ms);
        assert_eq!(period.presented(at(10)), None);
        assert_eq!(period.presented(at(60)), None);
        assert_eq!(
            period.presented(at(1000)).as_deref(),
            Some("frames 3\nseconds 1.000\nworst_ms 940.00\n")
        );
        assert_eq!(period.frames, 0);
        assert_eq!(period.presented(at(1005)), None);
        assert_eq!(period.worst, Duration::from_millis(5));
    }
}
