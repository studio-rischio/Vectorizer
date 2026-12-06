//! Stage 3: segmentation.
//!
//! [`run`] selects one of three paths:
//!
//! * crisp, flexible palette: quadtree + annealed merge/swap over-segmentation, then either
//!   `generate_palette_from_segments` (`use_over_seg_diag_extr` off) or the 8-connected pass +
//!   diagonal extrusion + `cluster_colors_and_generate_palette` + `update_statistics`;
//! * crisp, fixed palette: nearest-palette labels → diagonal extrusion → connected components
//!   carrying the palette index;
//! * anti-aliased: plain over-segmentation, then the sub-pixel segmenter (behind
//!   [`subpixel_execute`]);
//!
//! and always finishes with `enforce_min_num_pixels`.
pub mod pixel;
pub mod pixel_map;
pub mod segmentation;
pub mod subpixel;
pub mod weights;

pub use subpixel::{BeachMode, SubPixelOptions};

use crate::params::EngineParams;
use crate::progress::Stage;
use crate::types::{Palette, Region, RgbaImage, Segmentation};
use crate::{Error, Progress, Result};

pub use pixel::PixelSegmenter;
pub use segmentation::PixelSegmentation;

/// Switches that select the segmentation path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentConfig {
    pub anti_aliased: bool,
    /// A fixed palette was supplied (labels are palette indices).
    pub fixed_palette: bool,
    /// Reject anti-aliasing artefacts (shadow segments). AA path only.
    pub aa_rejection: bool,
    /// Cluster segment colours into a palette. AA path only.
    pub cluster_colors: bool,
    /// Classification run: keep per-segment records, skip region building.
    pub for_classification: bool,
}

/// Run the segmentation stage.
///
/// `palette` is required when `cfg.fixed_palette` is set and ignored otherwise (the flexible
/// path generates its own palette, returned in [`Segmentation::palette`]). The returned
/// segmentation always carries the per-segment records; `cfg.for_classification` does not
/// change the result.
pub fn run(img: &RgbaImage, palette: Option<&Palette>, params: &EngineParams, cfg: &SegmentConfig, progress: &dyn Progress) -> Result<Segmentation> {
    run_with(img, palette, params, cfg, &SubPixelOptions::default(), progress)
}

/// [`run`] with explicit [`SubPixelOptions`] (input file type, beach mode) for the
/// anti-aliased path; the options are ignored on the crisp path.
pub fn run_with(
    img: &RgbaImage,
    palette: Option<&Palette>,
    params: &EngineParams,
    cfg: &SegmentConfig,
    opts: &SubPixelOptions,
    progress: &dyn Progress,
) -> Result<Segmentation> {
    let (w, h) = (img.width as usize, img.height as usize);
    if img.pixels.len() != w * h {
        return Err(Error::InvalidParameter(format!("image has {} pixels, expected {}x{}", img.pixels.len(), w, h)));
    }
    let fixed = if cfg.fixed_palette {
        match palette {
            Some(p) if !p.is_empty() => Some(p),
            _ => return Err(Error::InvalidParameter("fixed-palette segmentation needs a non-empty palette".into())),
        }
    } else {
        None
    };
    report(progress, 0.0)?;
    let mut seg = PixelSegmentation::new(&img.pixels, w, h);
    let mut ps = PixelSegmenter::new(params);
    ps.initialize(&mut seg);
    if w * h == 0 {
        return Ok(seg.to_segmentation());
    }

    if !cfg.anti_aliased {
        match fixed {
            None if !params.use_over_seg_diag_extr => {
                ps.over_segmentation(&mut seg, false, progress)?;
                seg.generate_palette_from_segments();
            }
            None => {
                ps.over_segmentation(&mut seg, true, progress)?;
                ps.cluster_colors_and_generate_palette(&mut seg);
                seg.update_statistics();
            }
            Some(pal) => fixed_palette_segmentation(&mut seg, pal),
        }
    } else {
        ps.over_segmentation(&mut seg, false, progress)?;
        subpixel::execute_with(&mut seg, img, fixed, params, cfg, opts, progress)?;
    }

    report(progress, 0.95)?;
    ps.enforce_min_num_pixels(&mut seg);
    seg.compact();
    report(progress, 1.0)?;
    Ok(seg.to_segmentation())
}

/// Fixed palette, crisp: nearest-palette labelling → diagonal extrusion → palette indices →
/// `update_statistics`.
///
/// The map is sized directly to the palette, which leaves the labels and the redirect table
/// in the right state for the extrusion pass.
fn fixed_palette_segmentation(seg: &mut PixelSegmentation, palette: &Palette) {
    seg.palette = palette.clone();
    pixel::assign_nearest_palette(seg, palette);
    seg.map.reset_redirects();
    seg.update_max_id(palette.len() as i32 - 1);
    seg.perform_diagonal_extrusions();
    seg.assign_palette_indices_from_map();
    seg.update_statistics();
}

fn report(progress: &dyn Progress, frac: f32) -> Result<()> {
    if progress.report(Stage::Segment, frac) { Ok(()) } else { Err(Error::Cancelled) }
}

impl Segmentation {
    /// One [`Region`] per segment id with
    /// `color` = the segment colour (palette colour if `palette_index >= 0`, else the mean rounded
    /// half-up), `num_pixels` and `palette_index`. Loops and curves are left for the tracer.
    pub fn build_regions_input(&self) -> Vec<Region> {
        (0..self.segments.len())
            .map(|id| {
                let s = &self.segments[id];
                let color = if s.palette_index >= 0 {
                    let c = self.palette.colors[s.palette_index as usize];
                    let q = |v: f32| ((v * 255.0 + 0.5) as i32).clamp(0, 255) as u8;
                    [q(c.r), q(c.g), q(c.b), q(c.a)]
                } else if s.num_pixels == 0 {
                    [0; 4]
                } else {
                    // color_sum = Σ bytes / 255: recover the integer byte sums, then round
                    // the mean half-up exactly.
                    let n = i64::from(s.num_pixels);
                    s.color_sum.map(|v| {
                        let sum = (v * 255.0).round() as i64;
                        ((2 * sum + n) / (2 * n)).clamp(0, 255) as u8
                    })
                };
                Region { color, num_pixels: s.num_pixels, palette_index: s.palette_index, ..Default::default() }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
