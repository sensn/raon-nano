//! Optional stage profiling for the decode path.
//!
//! Enabled with `RAON_STAGE=1`. Each stage is a `StageGuard` on the decode path, and the computed
//! values are read back once per `STAGE_WINDOW` calls so the only cost outside a profiled run is
//! one branch per guarded scope.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// How many guarded entries form one measurement window.
pub const WINDOW: u64 = 24;

/// 18 stage slots, enough for every site of one layer plus the model-level stages.
pub static NS: [AtomicU64; 18] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0),
];
pub static COUNT: [AtomicU64; 18] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0),
];
static WINDOW_N: AtomicU64 = AtomicU64::new(0);
static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

/// Reads `RAON_STAGE` once per process. Called from the chat entry points.
pub fn init_from_env() {
    let on = std::env::var("RAON_STAGE").map(|v| v == "1" || v == "true").unwrap_or(false);
    ENABLED.store(on, Relaxed);
}

/// The accumulators plus the per-call figure, for a flushed window.
pub fn flush() {
    use std::sync::atomic::AtomicU64 as A;
    let _ = A::new(0);
    let win = WINDOW_N.fetch_add(1, Relaxed) + 1;
    if win < WINDOW {
        return;
    }
    let names = [
        "mhc_route", "chart", "agg_norm", "rda_head", "conv_v", "rda_v", "mla_qb",
        "mlaqa", "mlakva", "mlakvb", "mix_sum", "input_gate", "ple", "head",
        "embed", "lm_head", "conv_q", "conv_k",
    ];
    let mut total = 0u64;
    for i in 0..18usize {
        total += NS[i].load(Relaxed);
    }
    println!("--- stage window ({} calls) ---", win);
    for i in 0..18usize {
        let ns = NS[i].swap(0, Relaxed);
        let c = COUNT[i].swap(0, Relaxed);
        if ns == 0 && c == 0 {
            continue;
        }
        let per = if c > 0 { ns as f64 / c as f64 } else { 0.0 };
        let share = if total > 0 { 100.0 * ns as f64 / total as f64 } else { 0.0 };
        println!(
            "  {:<16} {:>9.2} ms/call  x{:<3} = {:>8.2} ms  {:>5.1}%",
            names[i],
            per / 1e6,
            c,
            ns as f64 / 1e6,
            share
        );
    }
    println!("  {:<16} {:>26.2} ms", "TOTAL", total as f64 / 1e6);
    WINDOW_N.store(0, Relaxed);
}

/// One guarded scope. The addition is one relaxed atomic per stage, which the device work dwarfs.
pub struct StageGuard {
    stage: usize,
    t0: Instant,
}

impl StageGuard {
    #[inline]
    pub fn new(stage: usize) -> Self {
        Self { stage, t0: clock() }
    }
}

impl Drop for StageGuard {
    #[inline]
    fn drop(&mut self) {
        NS[self.stage].fetch_add(self.t0.elapsed().as_nanos() as u64, Relaxed);
        COUNT[self.stage].fetch_add(1, Relaxed);
    }
}

fn clock() -> Instant {
    Instant::now()
}