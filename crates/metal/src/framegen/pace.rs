//! When to show each frame, so real and made frames are evenly apart.
//!
//! Every frame gets a time after the last one shown, and making a frame
//! counts within its own wait. The waits add up to a little less than the
//! interval they come from: waiting the whole interval would keep a program
//! at whatever pace it once slowed down to.

use std::time::{Duration, Instant};

/// How much of the interval between real frames the waits fill.
const SHARE: f64 = 0.95;

/// How quickly the interval follows a change.
const WEIGHT: f64 = 0.25;

/// A gap this many intervals long is a stall, not the program's new pace.
const STALL: u32 = 2;

/// The longest a frame waits.
const LONGEST_WAIT: Duration = Duration::from_millis(50);

#[derive(Default)]
pub(super) struct Pace {
    interval: Option<Duration>,
    arrived: Option<Instant>,
    shown: Option<Instant>,
}

impl Pace {
    /// The program's next real frame is here.
    pub(super) fn arrived(&mut self, now: Instant) {
        let Some(gap) = self.arrived.replace(now).map(|last| now - last) else {
            return;
        };
        self.interval = Some(self.interval.map_or(gap, |interval| {
            interval.mul_f64(1.0 - WEIGHT) + gap.min(interval * STALL).mul_f64(WEIGHT)
        }));
    }

    /// How long from `now` until the next frame is due, with `made` frames
    /// between each two real ones.
    pub(super) fn wait(&self, now: Instant, made: u32) -> Duration {
        let (Some(interval), Some(shown)) = (self.interval, self.shown) else {
            return Duration::ZERO;
        };
        let spacing = interval.mul_f64(SHARE) / (made + 1);
        (shown + spacing)
            .saturating_duration_since(now)
            .min(LONGEST_WAIT)
    }

    pub(super) fn shown(&mut self, now: Instant) {
        self.shown = Some(now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MILLISECOND: Duration = Duration::from_millis(1);

    /// Run a program that draws a frame each `natural`, with `made` frames
    /// each taking `cost` to make, from a start as slow as `slow`. Returns
    /// the last interval between real frames and the gaps between the last
    /// frames shown.
    fn run(
        natural: Duration,
        cost: Duration,
        made: u32,
        slow: Duration,
    ) -> (Duration, Vec<Duration>) {
        let mut pace = Pace::default();
        let mut now = Instant::now();
        let (mut arrival, mut shown) = (now, now);
        let (mut interval, mut gaps) = (slow, Vec::new());
        for frame in 0..1000 {
            let ready = arrival + if frame < 20 { slow } else { natural };
            now = now.max(ready);
            interval = now - arrival;
            arrival = now;
            pace.arrived(now);
            gaps.clear();
            for index in 0..=made {
                if index < made {
                    now += cost;
                }
                now += pace.wait(now, made);
                pace.shown(now);
                gaps.push(now - shown);
                shown = now;
            }
        }
        (interval, gaps)
    }

    #[test]
    fn the_program_gets_its_own_pace_back_after_a_slow_start() {
        for made in 1..=3 {
            let (interval, _) = run(9 * MILLISECOND, MILLISECOND, made, 40 * MILLISECOND);
            assert!(
                interval < 9 * MILLISECOND + MILLISECOND / 10,
                "{made}: {interval:?}"
            );
        }
    }

    #[test]
    fn frames_are_shown_evenly_apart() {
        for made in 1..=3 {
            let natural = 9 * MILLISECOND;
            let (_, gaps) = run(natural, MILLISECOND, made, natural);
            let even = natural / (made + 1);
            for gap in gaps {
                assert!(
                    gap > even.mul_f64(0.9) && gap < even.mul_f64(1.2),
                    "{made}: {gap:?}"
                );
            }
        }
    }

    #[test]
    fn a_stall_is_not_waited_out() {
        let mut pace = Pace::default();
        let start = Instant::now();
        pace.arrived(start);
        pace.arrived(start + 10 * MILLISECOND);
        pace.arrived(start + 1010 * MILLISECOND);
        pace.shown(start + 1010 * MILLISECOND);
        assert!(pace.wait(start + 1010 * MILLISECOND, 1) < 7 * MILLISECOND);
    }
}
