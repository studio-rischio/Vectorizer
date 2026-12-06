//! Raster export via tiny-skia.
//!
//! Renders the same [`ExportPlan`] the SVG writer serialises: shapes in write order, each
//! filled with its colour and alpha under the nonzero rule, anti-aliased, source-over onto a
//! transparent canvas of `round(W·scale) × round(H·scale)` pixels. With
//! [`ExportOptions::stroke_shapes`] each shape is also stroked in its own colour at
//! [`STROKE_WIDTH`] graph units. The result is straight (un-premultiplied) RGBA.
use super::{ExportOptions, ExportPlan, MIN_ALPHA_SVG_PDF, STROKE_WIDTH, Segment};
use crate::types::{RgbaImage, VectorGraph};
use crate::{Error, Result};
use tiny_skia::{FillRule, Paint, PathBuilder, Pixmap, Stroke, Transform};

/// Render `graph` at `scale` output pixels per graph unit.
pub fn render(graph: &VectorGraph, opts: &ExportOptions, scale: f64) -> Result<RgbaImage> {
    render_plan(&super::plan(graph, opts), opts, scale)
}

/// Render an already computed [`ExportPlan`].
pub fn render_plan(plan: &ExportPlan, opts: &ExportOptions, scale: f64) -> Result<RgbaImage> {
    if !(scale.is_finite() && scale > 0.0) {
        return Err(Error::InvalidParameter(format!("png scale must be positive, got {scale}")));
    }
    let w = (plan.width as f64 * scale).round().max(1.0) as u32;
    let h = (plan.height as f64 * scale).round().max(1.0) as u32;
    let mut pixmap =
        Pixmap::new(w, h).ok_or_else(|| Error::InvalidParameter(format!("cannot allocate a {w}x{h} raster")))?;
    let transform = Transform::from_scale(scale as f32, scale as f32);
    let stroke = Stroke { width: STROKE_WIDTH as f32, ..Default::default() };

    for g in plan.visible_groups(MIN_ALPHA_SVG_PDF) {
        for s in &g.shapes {
            let Some(path) = build_path(&s.subpaths) else { continue };
            let mut paint = Paint::default();
            paint.set_color_rgba8(s.color[0], s.color[1], s.color[2], s.color[3]);
            paint.anti_alias = true;
            pixmap.fill_path(&path, &paint, FillRule::Winding, transform, None);
            if opts.stroke_shapes {
                pixmap.stroke_path(&path, &paint, &stroke, transform, None);
            }
        }
    }

    let pixels = pixmap
        .pixels()
        .iter()
        .map(|p| {
            let c = p.demultiply();
            [c.red(), c.green(), c.blue(), c.alpha()]
        })
        .collect();
    Ok(RgbaImage { width: w, height: h, pixels })
}

/// The compound path as the SVG writes it: one moveto per subpath, a single close
/// at the end.
fn build_path(subpaths: &[Vec<Segment>]) -> Option<tiny_skia::Path> {
    let mut pb = PathBuilder::new();
    let f = |v: f64| v as f32;
    for sub in subpaths {
        let Some(first) = sub.first() else { continue };
        let p = first.start();
        pb.move_to(f(p.x), f(p.y));
        for s in sub {
            match *s {
                Segment::Line { p1, .. } => pb.line_to(f(p1.x), f(p1.y)),
                Segment::Cubic { c1, c2, p3, .. } => {
                    pb.cubic_to(f(c1.x), f(c1.y), f(c2.x), f(c2.y), f(p3.x), f(p3.y))
                }
            }
        }
    }
    pb.close();
    pb.finish()
}
