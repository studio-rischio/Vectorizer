//! Progress reporting and cooperative cancellation.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Preprocess,
    Classify,
    Palette,
    Segment,
    Trace,
    Smooth,
    Fit,
    Export,
}

/// Implemented by callers (CLI, FFI). `report` returns `false` to request cancellation.
pub trait Progress: Sync {
    fn report(&self, stage: Stage, fraction: f32) -> bool;
}

pub struct NoProgress;
impl Progress for NoProgress {
    fn report(&self, _stage: Stage, _fraction: f32) -> bool {
        true
    }
}
