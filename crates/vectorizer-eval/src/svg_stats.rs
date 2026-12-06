//! Structural statistics of the SVGs this engine writes.
//!
//! The exporter writes a very regular document:
//!
//! ```text
//! <svg width="800pt" height="800pt" viewBox="0 0 800 800" ...>
//! <g id="#rrggbbaa">
//! <path fill="#rrggbb" opacity="1.00" d=" M x y C ... L x y Z" />
//! </g>
//! </svg>
//! ```
//!
//! [`svg_stats()`] scans that structure without a full XML parser: it walks the
//! `<…>` tags, tracks `<g>` nesting, and parses each `d` attribute itself. The path-data
//! parser accepts the full absolute/relative `M L H V C Z` subset (with implicit command
//! repetition, comma or whitespace separators and exponents) so that SVGs written by our
//! own exporter can be measured the same way; any other command is an error.

use serde::{Deserialize, Serialize};

/// Number of line segments each cubic is flattened into for length and bbox.
pub const CUBIC_FLATTEN_SEGMENTS: usize = 16;

/// Errors from [`svg_stats()`] / [`parse_path_data`].
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum StatsError {
    /// A path command outside the supported `M L H V C Z` subset.
    #[error("unsupported path command '{0}'")]
    UnsupportedCommand(char),
    /// Coordinates were expected but not found (or a number was malformed).
    #[error("malformed path data near byte {0}")]
    Malformed(usize),
    /// A drawing command appeared before any `M`.
    #[error("path data does not start with a moveto")]
    NoMoveTo,
    /// A tag was opened but never closed with `>`.
    #[error("unterminated tag at byte {0}")]
    UnterminatedTag(usize),
}

/// Per-command segment counts. Implicit repetitions count once per segment
/// (`L 1 2 3 4` counts two `L`; the coordinate pairs after an `M` count as `L`).
/// `H`/`V` are counted as `L`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandCounts {
    #[serde(rename = "M")]
    pub m: usize,
    #[serde(rename = "L")]
    pub l: usize,
    #[serde(rename = "C")]
    pub c: usize,
    #[serde(rename = "Z")]
    pub z: usize,
}

impl CommandCounts {
    fn add(&mut self, o: &CommandCounts) {
        self.m += o.m;
        self.l += o.l;
        self.c += o.c;
        self.z += o.z;
    }
}

/// Axis-aligned bounding box `[min_x, min_y, max_x, max_y]` in user units.
pub type BBox = [f64; 4];

fn bbox_union(a: Option<BBox>, b: Option<BBox>) -> Option<BBox> {
    match (a, b) {
        (Some(a), Some(b)) => Some([
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ]),
        (x, None) | (None, x) => x,
    }
}

/// Geometry summary of one `d` attribute.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PathGeometry {
    pub commands: CommandCounts,
    /// Sum of segment lengths; cubics flattened into [`CUBIC_FLATTEN_SEGMENTS`] chords,
    /// `Z` contributes the closing chord.
    pub length: f64,
    /// Bounding box of the flattened outline (end points plus cubic samples).
    pub bbox: Option<BBox>,
}

/// One `<g>` element (or the implicit top-level group for paths outside any `<g>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroupStats {
    /// The raw `id` attribute (`"#rrggbbaa"` in our output), if any.
    pub id: Option<String>,
    /// RGBA decoded from an `id` of the form `#rrggbbaa` / `#rrggbb`.
    pub color: Option<[u8; 4]>,
    /// `fill` of the first path in the group (`"#rrggbb"`).
    pub fill: Option<String>,
    /// `opacity` of the first path in the group (1.0 when absent).
    pub opacity: f64,
    pub path_count: usize,
    pub commands: CommandCounts,
    pub length: f64,
}

/// Structure of a whole SVG document; see [`svg_stats()`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SvgStats {
    /// `viewBox` as `[min_x, min_y, width, height]`.
    pub view_box: Option<[f64; 4]>,
    /// Groups in document order. Paths outside any `<g>` go into a group with `id: None`.
    pub groups: Vec<GroupStats>,
    pub path_count: usize,
    pub command_counts: CommandCounts,
    pub total_path_length: f64,
    pub bbox: Option<BBox>,
}

impl SvgStats {
    /// Distinct path fill colours in first-seen order (opaque RGB).
    pub fn fill_palette(&self) -> Vec<[u8; 3]> {
        let mut out: Vec<[u8; 3]> = Vec::new();
        for g in &self.groups {
            let c = g.fill.as_deref().and_then(parse_hex_color).or(g.color);
            if let Some(c) = c {
                let rgb = [c[0], c[1], c[2]];
                if !out.contains(&rgb) {
                    out.push(rgb);
                }
            }
        }
        out
    }
}

/// Parses `#rgb`, `#rrggbb` or `#rrggbbaa` into RGBA (alpha 255 when absent).
pub fn parse_hex_color(s: &str) -> Option<[u8; 4]> {
    let h = s.trim().strip_prefix('#')?;
    if !h.is_ascii() {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok();
    match h.len() {
        3 => {
            let n = |i: usize| u8::from_str_radix(&h[i..i + 1], 16).ok().map(|v| v * 17);
            Some([n(0)?, n(1)?, n(2)?, 255])
        }
        6 => Some([byte(0)?, byte(2)?, byte(4)?, 255]),
        8 => Some([byte(0)?, byte(2)?, byte(4)?, byte(6)?]),
        _ => None,
    }
}

/// Formats RGB as `#rrggbb`.
pub fn hex_rgb(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

// ---------------------------------------------------------------- tag scanning

/// A start, end or self-closing tag with its raw attribute text.
struct Tag<'a> {
    name: &'a str,
    attrs: &'a str,
    closing: bool,
    self_closing: bool,
}

/// Iterates over element tags, skipping comments, `<?…?>`, `<!…>` and CDATA.
fn tags(text: &str) -> impl Iterator<Item = Result<Tag<'_>, StatsError>> {
    let mut pos = 0;
    std::iter::from_fn(move || {
        loop {
            let start = pos + text[pos..].find('<')?;
            let rest = &text[start..];
            let (skip_to, is_special) = if rest.starts_with("<!--") {
                (rest.find("-->").map(|e| e + 3), true)
            } else if rest.starts_with("<![CDATA[") {
                (rest.find("]]>").map(|e| e + 3), true)
            } else {
                (
                    rest.find('>').map(|e| e + 1),
                    rest.starts_with("<?") || rest.starts_with("<!"),
                )
            };
            let Some(len) = skip_to else {
                pos = text.len();
                return Some(Err(StatsError::UnterminatedTag(start)));
            };
            pos = start + len;
            if is_special {
                continue;
            }
            let inner = &rest[1..len - 1];
            let (closing, inner) = match inner.strip_prefix('/') {
                Some(i) => (true, i),
                None => (false, inner),
            };
            let (self_closing, inner) = match inner.trim_end().strip_suffix('/') {
                Some(i) => (true, i),
                None => (false, inner),
            };
            let name_end = inner
                .find(|c: char| c.is_whitespace())
                .unwrap_or(inner.len());
            return Some(Ok(Tag {
                name: &inner[..name_end],
                attrs: &inner[name_end..],
                closing,
                self_closing,
            }));
        }
    })
}

/// Value of attribute `key` in raw attribute text (quotes `"` or `'`).
fn attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    let bytes = attrs.as_bytes();
    let mut search = 0;
    while let Some(off) = attrs[search..].find(key) {
        let i = search + off;
        search = i + key.len();
        let preceded_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
        let after = attrs[i + key.len()..].trim_start();
        if !preceded_ok || !after.starts_with('=') {
            continue;
        }
        let after = after[1..].trim_start();
        let quote = after.chars().next()?;
        if quote != '"' && quote != '\'' {
            return None;
        }
        let body = &after[1..];
        return body.find(quote).map(|e| &body[..e]);
    }
    None
}

// ---------------------------------------------------------------- path data

struct PathLexer<'a> {
    s: &'a [u8],
    i: usize,
}

impl PathLexer<'_> {
    fn skip_sep(&mut self) {
        while self.i < self.s.len()
            && (self.s[self.i].is_ascii_whitespace() || self.s[self.i] == b',')
        {
            self.i += 1;
        }
    }

    /// Next command letter, if the next token is one.
    fn command(&mut self) -> Option<u8> {
        self.skip_sep();
        let c = *self.s.get(self.i)?;
        if c.is_ascii_alphabetic() && c != b'e' && c != b'E' {
            self.i += 1;
            Some(c)
        } else {
            None
        }
    }

    fn at_number(&mut self) -> bool {
        self.skip_sep();
        matches!(self.s.get(self.i), Some(c) if c.is_ascii_digit() || matches!(c, b'-' | b'+' | b'.'))
    }

    fn number(&mut self) -> Result<f64, StatsError> {
        self.skip_sep();
        let start = self.i;
        let s = self.s;
        let mut j = self.i;
        if j < s.len() && matches!(s[j], b'+' | b'-') {
            j += 1;
        }
        let mut digits = 0;
        while j < s.len() && s[j].is_ascii_digit() {
            j += 1;
            digits += 1;
        }
        if j < s.len() && s[j] == b'.' {
            j += 1;
            while j < s.len() && s[j].is_ascii_digit() {
                j += 1;
                digits += 1;
            }
        }
        if digits == 0 {
            return Err(StatsError::Malformed(start));
        }
        if j < s.len() && matches!(s[j], b'e' | b'E') {
            let mut k = j + 1;
            if k < s.len() && matches!(s[k], b'+' | b'-') {
                k += 1;
            }
            if k < s.len() && s[k].is_ascii_digit() {
                while k < s.len() && s[k].is_ascii_digit() {
                    k += 1;
                }
                j = k;
            }
        }
        self.i = j;
        // The slice is ASCII by construction.
        std::str::from_utf8(&s[start..j])
            .ok()
            .and_then(|t| t.parse().ok())
            .ok_or(StatsError::Malformed(start))
    }

    fn pair(&mut self) -> Result<(f64, f64), StatsError> {
        Ok((self.number()?, self.number()?))
    }
}

/// Accumulates length and bbox while walking segments.
struct Walker {
    geom: PathGeometry,
}

impl Walker {
    fn touch(&mut self, (x, y): (f64, f64)) {
        self.geom.bbox = bbox_union(self.geom.bbox, Some([x, y, x, y]));
    }
    fn line(&mut self, a: (f64, f64), b: (f64, f64)) {
        self.geom.length += (b.0 - a.0).hypot(b.1 - a.1);
        self.touch(b);
    }
    fn cubic(&mut self, p0: (f64, f64), p1: (f64, f64), p2: (f64, f64), p3: (f64, f64)) {
        let mut prev = p0;
        for k in 1..=CUBIC_FLATTEN_SEGMENTS {
            let t = k as f64 / CUBIC_FLATTEN_SEGMENTS as f64;
            let u = 1.0 - t;
            let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            let p = (
                a * p0.0 + b * p1.0 + c * p2.0 + d * p3.0,
                a * p0.1 + b * p1.1 + c * p2.1 + d * p3.1,
            );
            self.line(prev, p);
            prev = p;
        }
    }
}

/// Parses one `d` attribute and measures it.
pub fn parse_path_data(d: &str) -> Result<PathGeometry, StatsError> {
    let mut lx = PathLexer {
        s: d.as_bytes(),
        i: 0,
    };
    let mut w = Walker {
        geom: PathGeometry::default(),
    };
    let mut cur = (0.0, 0.0);
    let mut start: Option<(f64, f64)> = None;
    let mut cmd: Option<u8> = None;
    loop {
        let c = match lx.command() {
            Some(c) => c,
            None => {
                lx.skip_sep();
                if lx.i >= lx.s.len() {
                    break;
                }
                // Implicit repetition; after M/m the repeats are L/l.
                match cmd {
                    Some(b'M') => b'L',
                    Some(b'm') => b'l',
                    Some(b'Z' | b'z') | None => return Err(StatsError::Malformed(lx.i)),
                    Some(c) if lx.at_number() => c,
                    Some(_) => return Err(StatsError::Malformed(lx.i)),
                }
            }
        };
        let rel = c.is_ascii_lowercase();
        let off = |p: (f64, f64), cur: (f64, f64)| if rel { (p.0 + cur.0, p.1 + cur.1) } else { p };
        match c.to_ascii_uppercase() {
            b'M' => {
                let p = off(lx.pair()?, cur);
                cur = p;
                start = Some(p);
                w.geom.commands.m += 1;
                w.touch(p);
            }
            b'L' | b'H' | b'V' => {
                if start.is_none() {
                    return Err(StatsError::NoMoveTo);
                }
                let p = match c.to_ascii_uppercase() {
                    b'L' => off(lx.pair()?, cur),
                    b'H' => {
                        let x = lx.number()?;
                        (if rel { cur.0 + x } else { x }, cur.1)
                    }
                    _ => {
                        let y = lx.number()?;
                        (cur.0, if rel { cur.1 + y } else { y })
                    }
                };
                w.line(cur, p);
                cur = p;
                w.geom.commands.l += 1;
            }
            b'C' => {
                if start.is_none() {
                    return Err(StatsError::NoMoveTo);
                }
                let p1 = off(lx.pair()?, cur);
                let p2 = off(lx.pair()?, cur);
                let p3 = off(lx.pair()?, cur);
                w.cubic(cur, p1, p2, p3);
                cur = p3;
                w.geom.commands.c += 1;
            }
            b'Z' => {
                let s = start.ok_or(StatsError::NoMoveTo)?;
                w.line(cur, s);
                cur = s;
                w.geom.commands.z += 1;
            }
            _ => return Err(StatsError::UnsupportedCommand(c as char)),
        }
        // Normalise so implicit repetition after M/m is recognised above.
        cmd = Some(c);
    }
    Ok(w.geom)
}

// ---------------------------------------------------------------- document

/// Parses an SVG's group/path structure and measures every path.
///
/// Group nesting is tracked, but each path is attributed to its innermost `<g>`;
/// groups without paths are kept (with `path_count == 0`).
pub fn svg_stats(svg_text: &str) -> Result<SvgStats, StatsError> {
    let mut view_box = None;
    let mut groups: Vec<GroupStats> = Vec::new();
    let mut stack: Vec<usize> = Vec::new(); // indices into `groups`
    let mut loose: Option<usize> = None; // implicit group for paths outside any <g>
    let mut bbox = None;

    let new_group = |id: Option<&str>| GroupStats {
        id: id.map(str::to_owned),
        color: id.and_then(parse_hex_color),
        fill: None,
        opacity: 1.0,
        path_count: 0,
        commands: CommandCounts::default(),
        length: 0.0,
    };

    for tag in tags(svg_text) {
        let tag = tag?;
        match (tag.name, tag.closing) {
            ("svg", false) if view_box.is_none() => {
                view_box = attr(tag.attrs, "viewBox").and_then(|v| {
                    let n: Vec<f64> = v
                        .split(|c: char| c.is_whitespace() || c == ',')
                        .filter(|t| !t.is_empty())
                        .filter_map(|t| t.parse().ok())
                        .collect();
                    <[f64; 4]>::try_from(n).ok()
                });
            }
            ("g", false) => {
                groups.push(new_group(attr(tag.attrs, "id")));
                if !tag.self_closing {
                    stack.push(groups.len() - 1);
                }
            }
            ("g", true) => {
                stack.pop();
            }
            ("path", false) => {
                let gi = match stack.last() {
                    Some(&i) => i,
                    None => *loose.get_or_insert_with(|| {
                        groups.push(new_group(None));
                        groups.len() - 1
                    }),
                };
                let geom = parse_path_data(attr(tag.attrs, "d").unwrap_or(""))?;
                let g = &mut groups[gi];
                if g.path_count == 0 {
                    g.fill = attr(tag.attrs, "fill").map(str::to_owned);
                    g.opacity = attr(tag.attrs, "opacity")
                        .and_then(|o| o.trim().parse().ok())
                        .unwrap_or(1.0);
                }
                g.path_count += 1;
                g.commands.add(&geom.commands);
                g.length += geom.length;
                bbox = bbox_union(bbox, geom.bbox);
            }
            _ => {}
        }
    }

    let mut command_counts = CommandCounts::default();
    for g in &groups {
        command_counts.add(&g.commands);
    }
    Ok(SvgStats {
        view_box,
        path_count: groups.iter().map(|g| g.path_count).sum(),
        total_path_length: groups.iter().map(|g| g.length).sum(),
        command_counts,
        groups,
        bbox,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_implicit_repeats() {
        let g = parse_path_data("M0,0 10 0 l0-10e0 h-10 z").unwrap();
        assert_eq!(
            g.commands,
            CommandCounts {
                m: 1,
                l: 3,
                c: 0,
                z: 1
            }
        );
        assert!((g.length - 40.0).abs() < 1e-12);
        assert_eq!(g.bbox, Some([0.0, -10.0, 10.0, 0.0]));
    }

    #[test]
    fn rejects_unknown_commands() {
        assert_eq!(
            parse_path_data("M 0 0 Q 1 1 2 2"),
            Err(StatsError::UnsupportedCommand('Q'))
        );
        assert_eq!(parse_path_data("L 1 1"), Err(StatsError::NoMoveTo));
    }

    #[test]
    fn hex_colors() {
        assert_eq!(parse_hex_color("#cae5f1ff"), Some([0xca, 0xe5, 0xf1, 0xff]));
        assert_eq!(parse_hex_color("#abc"), Some([0xaa, 0xbb, 0xcc, 0xff]));
        assert_eq!(parse_hex_color("red"), None);
    }
}
