//! vectorizer-core — the raster-to-vector engine.
//!
//! Pipeline: preprocess → palette → (classify) → segment → trace → smooth → fit → export.
//! Stages talk only through the types in [`types`]; parameters come from [`params`] (presets)
//! and user intent from [`settings`].
#![allow(dead_code, unused_variables)]

pub mod error;
pub mod params;
pub mod progress;
pub mod settings;
pub mod types;

pub mod classify;
pub mod export;
pub mod fit;
pub mod io;
pub mod palette;
pub mod pipeline;
pub mod preprocess;
pub mod segment;
pub mod smooth;
pub mod trace;

pub use error::{Error, Result};
pub use progress::{NoProgress, Progress, Stage};
