//! PDF 1.4 writer (uncompressed).
//!
//! File layout (objects appear in the order 5, 6, 4, 3, 1, 7, 8, 2):
//! content stream (5) with its length object (6), page (4), pages (3), catalog (1), the
//! base ExtGState `R7` (7), the ExtGState resource dictionary with one `/GS<a>` entry per
//! alpha value used (8), and the info dictionary (2); then a classic xref table.
//!
//! Content: `0.09375 w`, then per shape `r g b RG` / `r g b rg` (colour fractions `%.3f` of
//! `byte · (float)1/255`), `/GS<a> gs` when the alpha changes (initially 255), the path as
//! `x y m` / `x y l` / `x1 y1 x2 y2 x3 y3 c` in a y-up frame (`y' = H − y`, `%.2f`), and `f`
//! (or `b` when stroking). In grouped mode the whole colour group is one compound path with a
//! single paint operator.
//!
//! Colour and gstate operators are written only outside a path object (a group's members
//! share one colour, so it is set once before the path). No paint operator is written for a
//! group with no visible member; the trailer `/Size` is 9; the `/Producer` names this
//! program.
use super::{ExportOptions, ExportPlan, MIN_ALPHA_SVG_PDF, STROKE_WIDTH, Segment};
use crate::Result;
use crate::types::{Rgba8, Vec2, VectorGraph};
use std::fmt::Write as _;

/// Write `graph` as a PDF file.
pub fn write(graph: &VectorGraph, opts: &ExportOptions) -> Result<Vec<u8>> {
    Ok(write_plan(&super::plan(graph, opts), opts))
}

/// Serialise an already computed [`ExportPlan`].
pub fn write_plan(plan: &ExportPlan, opts: &ExportOptions) -> Vec<u8> {
    let mut c = Content::new(plan.width, plan.height, opts.stroke_shapes);
    for g in plan.visible_groups(MIN_ALPHA_SVG_PDF) {
        for s in &g.shapes {
            c.start_shape(s.color);
            for sub in &s.subpaths {
                c.subpath(sub);
            }
            if !g.grouped {
                c.paint();
            }
        }
        if g.grouped {
            c.paint();
        }
    }
    assemble(plan.width, plan.height, &c.text, &c.used_alpha)
}

/// Content-stream builder.
struct Content {
    text: String,
    im: (f64, f64),
    stroke: bool,
    path_open: bool,
    alpha: u8,
    used_alpha: [bool; 256],
}

/// Colour conversion: `byte * 0.003921569f`, printed with 3 decimals.
fn frac(b: u8) -> f64 {
    (b as f32 * 0.003_921_569_f32) as f64
}

impl Content {
    fn new(w: u32, h: u32, stroke: bool) -> Self {
        Self {
            text: format!("{STROKE_WIDTH} w\n"),
            im: (w as f64, h as f64),
            stroke,
            path_open: false,
            alpha: 255,
            used_alpha: [false; 256],
        }
    }

    /// Output coordinates: `ptW·x/imW`, `ptH·(imH − y)/imH` (pt == px, so this is `(x, H − y)`).
    fn map(&self, p: Vec2) -> (f64, f64) {
        let (w, h) = self.im;
        let x = if w > 0.0 { w * p.x / w } else { p.x };
        let y = if h > 0.0 { h * (h - p.y) / h } else { -p.y };
        (x, y)
    }

    fn start_shape(&mut self, c: Rgba8) {
        if self.path_open {
            return;
        }
        let (r, g, b) = (frac(c[0]), frac(c[1]), frac(c[2]));
        let _ = writeln!(self.text, "{r:.3} {g:.3} {b:.3} RG");
        let _ = writeln!(self.text, "{r:.3} {g:.3} {b:.3} rg");
        if c[3] != self.alpha {
            let _ = writeln!(self.text, "/GS{} gs", c[3]);
            self.alpha = c[3];
            self.used_alpha[c[3] as usize] = true;
        }
    }

    fn subpath(&mut self, segs: &[Segment]) {
        let Some(first) = segs.first() else { return };
        self.path_open = true;
        let (x, y) = self.map(first.start());
        let _ = writeln!(self.text, "{x:.2} {y:.2} m");
        for s in segs {
            match *s {
                Segment::Line { p1, .. } => {
                    let (x, y) = self.map(p1);
                    let _ = writeln!(self.text, "{x:.2} {y:.2} l");
                }
                Segment::Cubic { c1, c2, p3, .. } => {
                    let ((x1, y1), (x2, y2), (x3, y3)) = (self.map(c1), self.map(c2), self.map(p3));
                    let _ = writeln!(self.text, "{x1:.2} {y1:.2} {x2:.2} {y2:.2} {x3:.2} {y3:.2} c");
                }
            }
        }
    }

    /// `f` (or `b` when stroking) for the open path, if any.
    fn paint(&mut self) {
        if self.path_open {
            self.text.push_str(if self.stroke { "b\n" } else { "f\n" });
            self.path_open = false;
        }
    }
}

/// Lays out the eight objects, the xref table and the trailer.
fn assemble(w: u32, h: u32, content: &str, used_alpha: &[bool; 256]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(content.len() + 1024);
    let mut offsets = [0usize; 9];
    out.extend_from_slice(b"%PDF-1.4\n%");
    out.extend_from_slice(&[0xC3, 0x87, 0xC3, 0xAC, 0xC2, 0x8F, 0xC2, 0xA2]);
    out.push(b'\n');

    let mut obj = |out: &mut Vec<u8>, id: usize, body: &str| {
        offsets[id] = out.len();
        out.extend_from_slice(body.as_bytes());
    };
    // The stream data excludes the end-of-line marker before `endstream`.
    let length = content.len().saturating_sub(usize::from(content.ends_with('\n')));
    obj(&mut out, 5, &format!("5 0 obj\n<</Length 6 0 R>>\nstream\n{content}endstream\nendobj\n"));
    obj(&mut out, 6, &format!("6 0 obj\n{length}\nendobj\n"));
    obj(
        &mut out,
        4,
        &format!(
            "4 0 obj\n<</Type/Page/MediaBox [0 0 {w} {h}]\n/Parent 3 0 R\n/Resources<</ProcSet[/PDF]\n/ExtGState 8 0 R\n>>\n/Contents 5 0 R\n>>\nendobj\n"
        ),
    );
    obj(&mut out, 3, "3 0 obj\n<< /Type /Pages /Kids [\n4 0 R\n] /Count 1\n>>\nendobj\n");
    obj(&mut out, 1, "1 0 obj\n<</Type /Catalog /Pages 3 0 R\n>>\nendobj\n");
    obj(&mut out, 7, "7 0 obj\n<</Type/ExtGState\n/OPM 1>>endobj\n");
    let mut gs = String::from("8 0 obj\n<</R7\n7 0 R\n");
    for a in (0..256).filter(|&a| used_alpha[a]) {
        let f = (a as f32 * 0.003_921_569_f32) as f64;
        let _ = writeln!(gs, "/GS{a} <</CA {f:.3} /ca {f:.3} >>");
    }
    gs.push_str(">>endobj\n");
    obj(&mut out, 8, &gs);
    obj(&mut out, 2, "2 0 obj\n<</Producer(Vectorizer)\n>>\nendobj\n");

    let xref = out.len();
    let mut tail = String::from("xref\n0 9\n0000000000 65535 f \n");
    for off in &offsets[1..] {
        let _ = writeln!(tail, "{off:010} 00000 n ");
    }
    let _ = writeln!(tail, "trailer\n<< /Size 9 /Root 1 0 R /Info 2 0 R\n>>\nstartxref\n{xref}\n%%EOF");
    out.extend_from_slice(tail.as_bytes());
    out
}
