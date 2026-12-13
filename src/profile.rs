//! Cycle-count profiler for the leapex step (cargo feature `profile`; a no-op otherwise).
//!
//! Code marks a section with `let _s = profile::scope(Sec::X);`. With the feature on, each scope
//! reads the time-stamp counter on entry and exit and charges the cycles since the last reading to
//! the innermost open section, so every section's total is *exclusive* of the sections nested in
//! it and the totals add up to the time spent inside `run_steps`. Without the feature, `scope`
//! returns a zero-sized value with no `Drop`, and the compiler removes it.
//!
//! The readings themselves cost cycles; [`report`] estimates that cost with a calibration loop and
//! subtracts it (per entry from the section entered, per child entry from its parent).

/// The profiled sections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Sec {
    /// Outside `run_steps` (not reported).
    Outside,
    /// `leapex_step` itself: the direct-mode decision and dispatch.
    Step,
    /// Batch-length controller (`prepare_batch` without the bounds).
    Controller,
    /// Propensity bounds `l_r`, `u_r` (`Crn::compute_bounds`).
    Bounds,
    /// Multibatch: classifying hard reactions.
    ClassifyHard,
    /// Gillespie steps in direct-method mode.
    DirectGillespie,
    /// Gillespie steps after an exceptional attempt with no reaction (single batches).
    NoReactionGillespie,
    /// Single batch: the geometric number of attempts.
    Geometric,
    /// Erlang time of the last attempt (and the binomial at `t_end`).
    Erlang,
    /// Multinomial over the typical attempts and applying its counts.
    Multinomial,
    /// Exceptional attempt: choosing its reaction (categorical over `D`), and for single batches the
    /// exact acceptance test and applying the reaction.
    Exceptional,
    /// Multibatch: the geometric gaps between exceptional slots.
    SlotGaps,
    /// Multibatch: deciding an exceptional attempt by slot lookups (without drawing typical slots).
    Lookups,
    /// Multibatch: drawing the reaction of a typical slot hit by a lookup.
    Reveal,
    /// Multibatch: exact decision of an exceptional attempt for a hard reaction (its settling is
    /// charged to `Multinomial` and `SettleApply`).
    HardDecision,
    /// Multibatch: applying the known slots when settling.
    SettleApply,
    /// Calibration only.
    CalibrationOuter,
    CalibrationInner,
}

pub const NUM_SECTIONS: usize = Sec::CalibrationInner as usize + 1;

pub const NAMES: [&str; NUM_SECTIONS] = [
    "outside",
    "step dispatch",
    "controller",
    "bounds",
    "classify hard",
    "direct-mode Gillespie",
    "no-reaction Gillespie",
    "geometric",
    "erlang",
    "multinomial",
    "exceptional (choose r, test)",
    "slot gaps",
    "lookups",
    "reveal typical slot",
    "hard decision",
    "settle apply",
    "calibration outer",
    "calibration inner",
];

#[cfg(not(feature = "profile"))]
pub struct Scope;

#[cfg(not(feature = "profile"))]
#[inline(always)]
pub fn scope(_: Sec) -> Scope {
    Scope
}

#[cfg(feature = "profile")]
pub use enabled::*;

#[cfg(feature = "profile")]
mod enabled {
    use super::{Sec, NAMES, NUM_SECTIONS};
    use std::cell::RefCell;
    use std::time::Instant;

    #[inline(always)]
    fn tsc() -> u64 {
        // SAFETY: rdtsc is available on every x86_64 CPU.
        unsafe { core::arch::x86_64::_rdtsc() }
    }

    struct Prof {
        cur: usize,
        last: u64,
        stack: Vec<usize>,
        cycles: [u64; NUM_SECTIONS],
        entries: [u64; NUM_SECTIONS],
        child_entries: [u64; NUM_SECTIONS],
        start: Option<(Instant, u64)>,
    }

    thread_local! {
        static PROF: RefCell<Prof> = const { RefCell::new(Prof {
            cur: 0,
            last: 0,
            stack: Vec::new(),
            cycles: [0; NUM_SECTIONS],
            entries: [0; NUM_SECTIONS],
            child_entries: [0; NUM_SECTIONS],
            start: None,
        }) };
    }

    pub struct Scope;

    impl Drop for Scope {
        #[inline(always)]
        fn drop(&mut self) {
            PROF.with_borrow_mut(|p| {
                let t = tsc();
                p.cycles[p.cur] += t.wrapping_sub(p.last);
                p.cur = p.stack.pop().unwrap_or(0);
                p.last = t;
            });
        }
    }

    #[inline(always)]
    pub fn scope(s: Sec) -> Scope {
        PROF.with_borrow_mut(|p| {
            let t = tsc();
            if p.start.is_none() {
                p.start = Some((Instant::now(), t));
            }
            p.cycles[p.cur] += t.wrapping_sub(p.last);
            p.entries[s as usize] += 1;
            p.child_entries[p.cur] += 1;
            let cur = p.cur;
            p.stack.push(cur);
            p.cur = s as usize;
            p.last = t;
        });
        Scope
    }

    /// Clears all counters.
    pub fn reset() {
        PROF.with_borrow_mut(|p| {
            p.cycles = [0; NUM_SECTIONS];
            p.entries = [0; NUM_SECTIONS];
            p.child_entries = [0; NUM_SECTIONS];
            p.start = None;
        });
    }

    /// Cycles charged per scope to the section entered (`inner`) and to its parent (`outer`).
    fn calibrate() -> (f64, f64) {
        const REPS: u64 = 1_000_000;
        let saved = PROF.with_borrow(|p| (p.cycles, p.entries, p.child_entries));
        let before = PROF.with_borrow(|p| (p.cycles[Sec::CalibrationOuter as usize], p.cycles[Sec::CalibrationInner as usize]));
        {
            let _o = scope(Sec::CalibrationOuter);
            for _ in 0..REPS {
                let _i = scope(Sec::CalibrationInner);
                std::hint::black_box(());
            }
        }
        let after = PROF.with_borrow(|p| (p.cycles[Sec::CalibrationOuter as usize], p.cycles[Sec::CalibrationInner as usize]));
        PROF.with_borrow_mut(|p| (p.cycles, p.entries, p.child_entries) = saved);
        ((after.1 - before.1) as f64 / REPS as f64, (after.0 - before.0) as f64 / REPS as f64)
    }

    /// Per section: (name, nanoseconds corrected for the profiler's own cost, raw nanoseconds,
    /// entries), plus the counter frequency in Hz and the per-scope costs in ns (inner, outer).
    pub fn report() -> (Vec<(&'static str, f64, f64, u64)>, f64, (f64, f64)) {
        let (inner, outer) = calibrate();
        PROF.with_borrow(|p| {
            let hz = match p.start {
                Some((t0, c0)) => {
                    let secs = t0.elapsed().as_secs_f64();
                    if secs > 0.0 { (tsc() - c0) as f64 / secs } else { f64::NAN }
                }
                None => f64::NAN,
            };
            let ns = 1e9 / hz;
            let rows = (1..Sec::CalibrationOuter as usize)
                .map(|s| {
                    let raw = p.cycles[s] as f64;
                    let corrected = raw - p.entries[s] as f64 * inner - p.child_entries[s] as f64 * outer;
                    (NAMES[s], corrected.max(0.0) * ns, raw * ns, p.entries[s])
                })
                .collect();
            (rows, hz, (inner * ns, outer * ns))
        })
    }
}
