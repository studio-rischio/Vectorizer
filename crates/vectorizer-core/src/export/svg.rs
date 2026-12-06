//! SVG writer.
//!
//! ```text
//! <?xml version="1.0" encoding="UTF-8" ?>
//! <!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">
//! <svg width="800pt" height="800pt" viewBox="0 0 800 800" version="1.1" xmlns="http://www.w3.org/2000/svg">
//! <g id="#rrggbbaa">
//! <path fill="#rrggbb" opacity="1.00" d=" M x y C x1 y1 x2 y2 x y L x y M ... Z" />
//! </g>
//! </svg>
//! ```
//!
//! Coordinates are raw pixels (no y-flip) printed with `%.2f`; one trailing ` Z` closes the
//! whole compound path (hole subpaths start with ` M` and have no `Z` of their own); no
//! `fill-rule` (nonzero), no `<defs>`.
use super::{ExportOptions, ExportPlan, MIN_ALPHA_SVG_PDF, STROKE_WIDTH, Segment};
use crate::Result;
use crate::types::{Rgba8, Vec2, VectorGraph};
use std::fmt::Write as _;

/// Write `graph` as SVG text.
pub fn write(graph: &VectorGraph, opts: &ExportOptions) -> Result<String> {
    Ok(write_plan(&super::plan(graph, opts), opts))
}

/// Serialise an already computed [`ExportPlan`].
pub fn write_plan(plan: &ExportPlan, opts: &ExportOptions) -> String {
    let mut w = SvgWriter::new(plan.width, plan.height);
    for g in plan.visible_groups(MIN_ALPHA_SVG_PDF) {
        if g.grouped {
            w.start_group(g.color);
        }
        for s in &g.shapes {
            w.start_shape(s.color, opts.stroke_shapes);
            for sub in &s.subpaths {
                w.subpath(sub);
            }
            w.end_shape();
        }
        if g.grouped {
            w.end_group();
        }
    }
    w.finish()
}

/// Low-level emitter (`begin`, group and shape start/end, path elements, `finish`). Every
/// piece of text is a fixed template.
#[derive(Debug)]
pub struct SvgWriter {
    out: String,
}

impl SvgWriter {
    /// `begin`: XML header, DOCTYPE and the `<svg>` start tag (no newline after it).
    /// Canvas and point sizes are equal (the scale is 1).
    pub fn new(width: u32, height: u32) -> Self {
        let mut out = String::with_capacity(4096);
        out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\" ?>\n");
        out.push_str(
            "<!DOCTYPE svg PUBLIC \"-//W3C//DTD SVG 1.1//EN\" \"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd\">\n",
        );
        let _ = write!(
            out,
            "<svg width=\"{width}pt\" height=\"{height}pt\" viewBox=\"0 0 {width} {height}\" version=\"1.1\" xmlns=\"http://www.w3.org/2000/svg\">"
        );
        Self { out }
    }

    /// `\n<g id="#rrggbbaa">`.
    pub fn start_group(&mut self, c: Rgba8) {
        let _ = write!(self.out, "\n<g id=\"#{:02x}{:02x}{:02x}{:02x}\">", c[0], c[1], c[2], c[3]);
    }

    /// `\n</g>`.
    pub fn end_group(&mut self) {
        self.out.push_str("\n</g>");
    }

    /// `\n<path fill="#rrggbb"` [stroke] ` opacity="a.aa" d="`.
    pub fn start_shape(&mut self, c: Rgba8, stroke: bool) {
        let _ = write!(self.out, "\n<path fill=\"#{:02x}{:02x}{:02x}\"", c[0], c[1], c[2]);
        if stroke {
            let _ = write!(self.out, " stroke=\"#{:02x}{:02x}{:02x}\" stroke-width=\"{STROKE_WIDTH}\"", c[0], c[1], c[2]);
        }
        let _ = write!(self.out, " opacity=\"{}\" d=\"", opacity(c[3]));
    }

    /// ` M x y`.
    pub fn move_to(&mut self, p: Vec2) {
        let _ = write!(self.out, " M {:.2} {:.2}", p.x, p.y);
    }

    /// ` L x y`.
    pub fn line_to(&mut self, p: Vec2) {
        let _ = write!(self.out, " L {:.2} {:.2}", p.x, p.y);
    }

    /// ` C x1 y1 x2 y2 x y`.
    pub fn cubic_to(&mut self, c1: Vec2, c2: Vec2, p: Vec2) {
        let _ = write!(self.out, " C {:.2} {:.2} {:.2} {:.2} {:.2} {:.2}", c1.x, c1.y, c2.x, c2.y, p.x, p.y);
    }

    /// One subpath: a moveto to the first segment's start, then every segment.
    pub fn subpath(&mut self, segs: &[Segment]) {
        let Some(first) = segs.first() else { return };
        self.move_to(first.start());
        for s in segs {
            match *s {
                Segment::Line { p1, .. } => self.line_to(p1),
                Segment::Cubic { c1, c2, p3, .. } => self.cubic_to(c1, c2, p3),
            }
        }
    }

    /// ` Z" />`.
    pub fn end_shape(&mut self) {
        self.out.push_str(" Z\" />");
    }

    /// `\n</svg>\n`; returns the document.
    pub fn finish(mut self) -> String {
        self.out.push_str("\n</svg>\n");
        self.out
    }
}

/// `opacity` attribute: `"1.00"` when alpha ≥ 251, else `%0.2f` of alpha / 255.
fn opacity(a: u8) -> String {
    if a >= 251 { "1.00".to_owned() } else { format!("{:.2}", a as f64 / 255.0) }
}
