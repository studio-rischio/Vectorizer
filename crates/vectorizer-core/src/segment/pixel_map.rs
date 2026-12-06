//! `PixelMap` (label image + union–find redirects) and the boundary mask.
//!
//! The label image stores one `i32` id per pixel. Merging two segments does not touch the
//! pixels; it records `redirects[gone] = keep` and lets [`PixelMap::id_of`] resolve (and
//! path-compress) lazily.

/// 4-neighbour offsets in the order E, S, W, N.
pub const N4: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];

/// 8-neighbour offsets in the order E, S, W, N, SW, NE, NW, SE.
pub const N8: [(i32, i32); 8] = [(1, 0), (0, 1), (-1, 0), (0, -1), (-1, 1), (1, -1), (-1, -1), (1, 1)];

/// Segment-id image with union–find redirects (`PixelMap`).
#[derive(Clone, Debug)]
pub struct PixelMap {
    pub width: usize,
    pub height: usize,
    /// Raw id per pixel, row-major. May be stale (non-canonical) while redirects are dirty.
    pub labels: Vec<i32>,
    /// `redirects[id] = -1` when `id` is canonical, else the id it was merged into.
    redirects: Vec<i32>,
    dirty: bool,
    max_id: i32,
    num_segments: i32,
}

impl PixelMap {
    /// A `width × height` map with every label `-1`, `max_id = -1`.
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height, labels: vec![-1; width * height], redirects: Vec::new(), dirty: false, max_id: -1, num_segments: 0 }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    #[inline]
    pub fn index_of(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    /// Highest valid segment id.
    pub fn max_id(&self) -> i32 {
        self.max_id
    }

    /// Live segment count (decremented by merges and by swaps that empty a segment).
    pub fn num_segments(&self) -> i32 {
        self.num_segments
    }

    /// Decrement the live segment count when a pixel swap empties a segment.
    pub fn note_segment_emptied(&mut self) {
        self.num_segments -= 1;
    }

    /// Resolve the redirect chain of pixel `k`, compressing one level and writing
    /// the root back into the pixel.
    #[inline]
    pub fn id_of(&mut self, k: usize) -> i32 {
        let id = self.labels[k];
        match self.redirects.get(id as usize) {
            Some(&r) if id >= 0 && r >= 0 => {
                let mut root = r;
                while let Some(&next) = self.redirects.get(root as usize) {
                    if next < 0 {
                        break;
                    }
                    root = next;
                }
                self.redirects[id as usize] = root;
                self.labels[k] = root;
                root
            }
            _ => id,
        }
    }

    /// Id at `(x, y)` with signed coordinates: `-1` outside the image.
    #[inline]
    pub fn id_at(&mut self, x: i64, y: i64) -> i32 {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            -1
        } else {
            let k = self.index_of(x as usize, y as usize);
            self.id_of(k)
        }
    }

    /// Record that `gone` was merged into `keep`.
    pub fn redirect(&mut self, keep: i32, gone: i32) {
        let g = gone as usize;
        if self.redirects.len() <= g {
            self.redirects.resize(g + 1, -1);
        }
        self.redirects[g] = keep;
        self.dirty = true;
        self.num_segments -= 1;
    }

    /// Make every id canonical again (labels untouched).
    pub fn reset_redirects(&mut self) {
        self.redirects.fill(-1);
        self.dirty = false;
    }

    /// Rewrite every label to its canonical id, then reset.
    pub fn flush_redirects_if_dirty(&mut self) {
        if !self.dirty {
            return;
        }
        for k in 0..self.labels.len() {
            self.id_of(k);
        }
        self.reset_redirects();
    }

    /// Set the highest id: `num_segments = m + 1`; grows (and clears) the redirect table when needed.
    pub fn set_max_id(&mut self, m: i32) {
        self.max_id = m;
        self.num_segments = m + 1;
        let need = (m + 1).max(0) as usize;
        if self.redirects.len() < need {
            self.redirects = vec![-1; need];
            self.dirty = false;
        }
    }

    /// Trim the redirect table to exactly `max_id + 1` entries.
    pub fn compact(&mut self) {
        self.redirects.resize((self.max_id + 1).max(0) as usize, -1);
    }

    /// With `a = id(x,y)`, `b = id(x,y+dy)`,
    /// `c = id(x+dx,y)`, `d = id(x+dx,y+dy)`, true iff `a == b && a == c && a != d`
    /// (the pixel is an inner corner of its own segment).
    pub fn would_change_topology(&mut self, x: i64, y: i64, dx: i64, dy: i64) -> bool {
        let a = self.id_at(x, y);
        let b = self.id_at(x, y + dy);
        let c = self.id_at(x + dx, y);
        let d = self.id_at(x + dx, y + dy);
        a != d && a == c && a == b
    }

    /// 4-connected scanline fill over **raw** labels replacing
    /// `old` by `new`, starting at pixel `k` (which must hold `old`).
    pub fn flood_fill(&mut self, old: i32, new: i32, k: usize, stack: &mut Vec<usize>) {
        debug_assert!(old != new && self.labels[k] == old, "flood_fill: seed must hold the old label");
        let w = self.width;
        let h = self.height;
        stack.clear();
        stack.push(k);
        while let Some(seed) = stack.pop() {
            if self.labels[seed] != old {
                continue;
            }
            let y = seed / w;
            let row = y * w;
            let mut xl = seed - row;
            while xl > 0 && self.labels[row + xl - 1] == old {
                xl -= 1;
            }
            let mut xr = seed - row;
            while xr + 1 < w && self.labels[row + xr + 1] == old {
                xr += 1;
            }
            self.labels[row + xl..=row + xr].fill(new);
            for ny in [y.wrapping_sub(1), y + 1] {
                if ny >= h {
                    continue;
                }
                let nrow = ny * w;
                let mut in_run = false;
                for x in xl..=xr {
                    if self.labels[nrow + x] == old {
                        if !in_run {
                            stack.push(nrow + x);
                            in_run = true;
                        }
                    } else {
                        in_run = false;
                    }
                }
            }
        }
    }
}

/// Boundary mask of `levels` rings over the **raw** labels (callers flush redirects first).
///
/// Cells of every 2×2 block whose four labels are not all equal get `levels`; then for
/// `v = levels-1 .. 1` every zero cell of a 2×2 block containing a value `> v` gets `v`.
pub fn boundary_mask_update8(map: &PixelMap, levels: i8) -> Vec<i8> {
    let (w, h) = (map.width, map.height);
    let mut mask = vec![0i8; w * h];
    if w < 2 || h < 2 {
        return mask;
    }
    let l = &map.labels;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let k = y * w + x;
            let a = l[k];
            if !(a == l[k + 1] && a == l[k + w] && a == l[k + w + 1]) {
                for c in [k, k + 1, k + w, k + w + 1] {
                    mask[c] = levels;
                }
            }
        }
    }
    for v in (1..levels).rev() {
        for y in 0..h - 1 {
            for x in 0..w - 1 {
                let k = y * w + x;
                let cells = [k, k + 1, k + w, k + w + 1];
                if cells.iter().any(|&c| mask[c] > v) {
                    for c in cells {
                        if mask[c] == 0 {
                            mask[c] = v;
                        }
                    }
                }
            }
        }
    }
    mask
}

// Read-only accessors for the sub-pixel segmenter (`segment::subpixel`), which resolves
// ids inside parallel per-pixel cost evaluations and tests liveness (`redirect[id] < 0`),
// neither of which may path-compress.
impl PixelMap {
    /// Id of pixel `k` without path compression: the same id [`PixelMap::id_of`] returns, but the
    /// map is not modified (usable from shared references).
    #[inline]
    pub(crate) fn resolve(&self, k: usize) -> i32 {
        let mut id = self.labels[k];
        while id >= 0 {
            match self.redirects.get(id as usize) {
                Some(&r) if r >= 0 => id = r,
                _ => break,
            }
        }
        id
    }

    /// `redirect[id] < 0`: the id has not been merged into another segment.
    #[inline]
    pub(crate) fn is_canonical(&self, id: i32) -> bool {
        id >= 0 && self.redirects.get(id as usize).is_none_or(|&r| r < 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redirect_and_flush_resolve_chains() {
        let mut m = PixelMap::new(4, 1);
        m.labels = vec![0, 1, 2, 3];
        m.set_max_id(3);
        m.redirect(1, 2);
        m.redirect(0, 1);
        assert_eq!(m.num_segments(), 2);
        assert_eq!(m.id_of(2), 0);
        m.flush_redirects_if_dirty();
        assert_eq!(m.labels, vec![0, 0, 0, 3]);
    }

    #[test]
    fn flood_fill_is_4_connected() {
        // 1 1 0
        // 0 1 0
        // 1 0 1   (diagonal 1s are not 4-connected to the top group)
        let mut m = PixelMap::new(3, 3);
        m.labels = vec![1, 1, 0, 0, 1, 0, 1, 0, 1];
        let mut st = Vec::new();
        m.flood_fill(1, 7, 0, &mut st);
        assert_eq!(m.labels, vec![7, 7, 0, 0, 7, 0, 1, 0, 1]);
    }

    #[test]
    fn would_change_topology_detects_inner_corner() {
        // a a
        // a b   → (0,0) with (dx,dy)=(1,1): a==b(0,1), a==c(1,0), a!=d(1,1)
        let mut m = PixelMap::new(2, 2);
        m.labels = vec![0, 0, 0, 1];
        m.set_max_id(1);
        assert!(m.would_change_topology(0, 0, 1, 1));
        assert!(!m.would_change_topology(1, 1, -1, -1));
    }

    #[test]
    fn boundary_mask_rings() {
        let mut m = PixelMap::new(6, 1 + 5);
        m.labels = vec![0; 36];
        m.labels[0] = 1;
        let mask = boundary_mask_update8(&m, 2);
        assert_eq!(&mask[0..3], &[2, 2, 1]);
        assert_eq!(&mask[6..9], &[2, 2, 1]);
        assert_eq!(mask[14], 1);
        assert_eq!(mask[15], 0);
    }
}
