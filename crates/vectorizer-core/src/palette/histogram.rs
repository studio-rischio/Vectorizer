//! The RGBA colour histogram and its peak finder.

use super::samples::ColorTable;
use crate::types::Rgba8;

/// One histogram peak: the bin centre colour (incl. alpha) and the bin weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Peak {
    pub color: Rgba8,
    pub weight: f64,
}

/// 4-D RGBA histogram, `n⁴` bins with R the fastest index. Shared by the palette finder
/// and the classifier's palette features (colour zeroing, total weight).
#[derive(Clone, Debug, PartialEq)]
pub struct ColorHistogram {
    n: usize,
    shift: u32,
    data: Vec<f64>,
}

/// A bin needs at least this weight to be a peak candidate.
const PEAK_MIN_WEIGHT: f64 = 2.0;

impl ColorHistogram {
    /// 16 bins (shift 4) or 8 bins (shift 5).
    pub fn new(num_bins: usize) -> Self {
        assert!(num_bins == 16 || num_bins == 8, "ColorHistogram: num_bins must be 8 or 16");
        let shift = if num_bins == 16 { 4 } else { 5 };
        Self { n: num_bins, shift, data: vec![0.0; num_bins.pow(4)] }
    }

    /// Every pixel adds 1 (non-AA) or its edge weight (AA) to its RGBA bin.
    /// Built from the distinct-colour table; per-colour weights were summed in raster order.
    pub(crate) fn from_table(table: &ColorTable, num_bins: usize) -> Self {
        let mut h = Self::new(num_bins);
        for (b, &w) in table.bytes.iter().zip(&table.hist_weight) {
            let i = h.index_of_color(*b);
            h.data[i] += w;
        }
        h
    }

    #[inline]
    fn index(&self, i0: usize, i1: usize, i2: usize, i3: usize) -> usize {
        ((i3 * self.n + i2) * self.n + i1) * self.n + i0
    }

    #[inline]
    fn index_of_color(&self, c: Rgba8) -> usize {
        let s = self.shift;
        self.index((c[0] >> s) as usize, (c[1] >> s) as usize, (c[2] >> s) as usize, (c[3] >> s) as usize)
    }

    /// Add weight `w` to the bin of colour `c`.
    pub fn add(&mut self, c: Rgba8, w: f64) {
        let i = self.index_of_color(c);
        self.data[i] += w;
    }

    /// Sum of all bins.
    pub fn total(&self) -> f64 {
        self.data.iter().sum()
    }

    /// Zero the bin of `c`, or its in-bounds 3×3×3×3 neighbourhood.
    pub fn zero_out(&mut self, c: Rgba8, wide: bool) {
        let s = self.shift;
        let b = c.map(|v| (v >> s) as isize);
        if !wide {
            let i = self.index_of_color(c);
            self.data[i] = 0.0;
            return;
        }
        let n = self.n as isize;
        for d3 in -1..=1isize {
            for d2 in -1..=1isize {
                for d1 in -1..=1isize {
                    for d0 in -1..=1isize {
                        let nb = [b[0] + d0, b[1] + d1, b[2] + d2, b[3] + d3];
                        if nb.iter().all(|&v| (0..n).contains(&v)) {
                            let i = self.index(nb[0] as usize, nb[1] as usize, nb[2] as usize, nb[3] as usize);
                            self.data[i] = 0.0;
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn center(&self, bin: usize) -> u8 {
        ((bin << self.shift) + (1 << (self.shift - 1))) as u8
    }

    /// Bins with weight ≥ 2 that have no strictly heavier neighbour (plateaus are
    /// all peaks). `use26` checks all 80 neighbours in 4-D; otherwise only the 8 at Manhattan
    /// distance 1. Sorted by descending `(weight, r, g, b, a)`.
    pub fn find_peaks(&self, use26: bool) -> Vec<Peak> {
        let n = self.n as isize;
        let mut peaks = Vec::new();
        for i3 in 0..n {
            for i2 in 0..n {
                for i1 in 0..n {
                    for i0 in 0..n {
                        let v = self.data[self.index(i0 as usize, i1 as usize, i2 as usize, i3 as usize)];
                        if v < PEAK_MIN_WEIGHT {
                            continue;
                        }
                        if self.is_peak(v, [i0, i1, i2, i3], use26) {
                            let color = [
                                self.center(i0 as usize),
                                self.center(i1 as usize),
                                self.center(i2 as usize),
                                self.center(i3 as usize),
                            ];
                            peaks.push(Peak { color, weight: v });
                        }
                    }
                }
            }
        }
        // Weight, then r, g, b, a, all descending.
        peaks.sort_by(|a, b| b.weight.total_cmp(&a.weight).then_with(|| b.color.cmp(&a.color)));
        peaks
    }

    fn is_peak(&self, v: f64, i: [isize; 4], use26: bool) -> bool {
        let n = self.n as isize;
        for d3 in -1..=1isize {
            for d2 in -1..=1isize {
                for d1 in -1..=1isize {
                    for d0 in -1..=1isize {
                        let m = d1.abs() + d2.abs() + d3.abs();
                        let check = use26 || (m == 0 && d0 != 0) || (m == 1 && d0 == 0);
                        if !check || (m == 0 && d0 == 0) {
                            continue;
                        }
                        let nb = [i[0] + d0, i[1] + d1, i[2] + d2, i[3] + d3];
                        if nb.iter().any(|&c| c < 0 || c >= n) {
                            continue;
                        }
                        let w = self.data[self.index(nb[0] as usize, nb[1] as usize, nb[2] as usize, nb[3] as usize)];
                        if v < w {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}
