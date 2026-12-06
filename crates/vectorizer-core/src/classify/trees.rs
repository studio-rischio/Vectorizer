//! The five hard-coded decision trees.
//!
//! Every split `t < x || x == t` is written `x >= t`; `x <= t && x != t` is
//! written `x < t`. Both are false for NaN, so a NaN
//! feature always takes the "else" side of a `>=` split and the "else" side of a `<` split.
//! Constants are 6-significant-digit literals, parsed in the precision of the
//! feature vector (`f32` for the 20-vector, `f64` for the others).
//!
//! Splits whose two subtrees yield the same leaf are collapsed (noted inline);
//! that cannot change any output.

/// One comparison taken while walking a tree (for diagnostics and golden reports).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Split {
    /// Feature index, or [`EXT_FEATURE`] for the extension-table test of the image-type tree.
    pub feature: usize,
    /// The feature value that was compared.
    pub value: f64,
    /// The split constant.
    pub threshold: f64,
    /// `true` when `value >= threshold` (the "then" branch was taken).
    pub ge: bool,
}

/// Pseudo feature index used in a [`Split`] for "extension is in the image-type table"
/// (value 1.0 / 0.0, threshold 0.5).
pub const EXT_FEATURE: usize = usize::MAX;

/// Extensions tested by the image-type tree (`.bmp`, `.jpeg`, `.png`, `.tiff`). The extension
/// must already have been through the alias map (`.jpg` → `.jpeg`, `.tif` → `.tiff`), see
/// [`super::canonical_extension`].
pub const IMAGE_TYPE_EXTENSIONS: [&str; 4] = [".bmp", ".jpeg", ".png", ".tiff"];

/// Records the comparisons of one tree walk.
struct Walk<'a> {
    path: &'a mut Vec<Split>,
}

impl Walk<'_> {
    #[inline]
    fn ge32(&mut self, f: &[f32; 20], i: usize, t: f32) -> bool {
        let ge = f[i] >= t;
        self.path.push(Split { feature: i, value: f64::from(f[i]), threshold: f64::from(t), ge });
        ge
    }
    #[inline]
    fn ge64(&mut self, f: &[f64; 62], i: usize, t: f64) -> bool {
        let ge = f[i] >= t;
        self.path.push(Split { feature: i, value: f[i], threshold: t, ge });
        ge
    }
}

// ---------------------------------------------------------------- 3.1 image type

/// The image-type tree over the 20-feature vector, with the path recorded. `ext` must already be
/// canonical (leading dot, aliases applied). Returns one of `"photo 1"`, `"logo_aa 0"`,
/// `"logo_aa 1"`, `"logo_aa 2"`, `"logo 2"` (the only labels the tree can emit).
#[allow(clippy::if_same_then_else)] // sibling leaves may coincide
pub fn image_type_traced(f: &[f32; 20], ext: &str, path: &mut Vec<Split>) -> &'static str {
    let mut w = Walk { path };
    if w.ge32(f, 18, 0.0134977) {
        if w.ge32(f, 5, 0.867741) {
            if w.ge32(f, 2, 0.0124402) {
                if w.ge32(f, 0, 0.241446) {
                    if w.ge32(f, 3, 0.132534) { "logo_aa 2" } else { "photo 1" }
                } else if w.ge32(f, 3, 0.183605) {
                    if w.ge32(f, 7, 0.00268996) {
                        if w.ge32(f, 15, 1.19829) { "photo 1" } else { "logo_aa 1" }
                    } else {
                        "photo 1" // f16 >= 2.17581 tested; both "photo 1"
                    }
                } else if w.ge32(f, 2, 0.0225216) {
                    // f15 >= 0.327859 / f7 >= 0.00476543 / f12 >= 5.11064 tested on the else side.
                    if w.ge32(f, 2, 0.103327) { "logo_aa 1" } else { "photo 1" }
                } else if w.ge32(f, 5, 0.915114) {
                    if w.ge32(f, 4, 0.649337) {
                        if w.ge32(f, 13, 80543.5) { "logo_aa 2" } else { "photo 1" }
                    } else {
                        "logo_aa 2"
                    }
                } else {
                    "photo 1"
                }
            } else if w.ge32(f, 4, 0.984352) {
                "logo 2"
            } else if w.ge32(f, 3, 0.091711) {
                "logo_aa 2"
            } else if w.ge32(f, 7, 0.00301763) {
                "photo 1"
            } else {
                "logo_aa 2"
            }
        } else if w.ge32(f, 2, 0.0649332) {
            if w.ge32(f, 0, 0.20806) {
                if w.ge32(f, 0, 0.928628) { "logo_aa 0" } else { "photo 1" }
            } else if w.ge32(f, 15, 0.158062) {
                "photo 1" // f12 >= 7.34716, f13 >= 76973.0, f15 >= 0.390865 tested; all "photo 1"
            } else if w.ge32(f, 4, 0.619184) {
                "photo 1"
            } else if w.ge32(f, 7, 0.00190362) {
                "photo 1"
            } else if w.ge32(f, 1, 2.355e-05) {
                "photo 1"
            } else {
                "logo_aa 2"
            }
        } else if w.ge32(f, 15, 0.0323685) {
            if w.ge32(f, 10, 9497.5) { "logo_aa 1" } else { "photo 1" }
        } else {
            "logo_aa 2"
        }
    } else if w.ge32(f, 4, 0.960049) {
        if w.ge32(f, 18, 5.16e-07) {
            if w.ge32(f, 0, 0.380912) {
                "logo_aa 1"
            } else if w.ge32(f, 2, 0.00114401) {
                "logo_aa 1"
            } else {
                "logo_aa 2"
            }
        } else if w.ge32(f, 2, 0.00130897) {
            "logo_aa 2"
        } else {
            "logo 2" // f16 >= 1.23214 tested; both "logo 2"
        }
    } else if w.ge32(f, 2, 0.0197072) {
        if w.ge32(f, 18, 0.00291393) {
            if w.ge32(f, 12, 2.63168) {
                if w.ge32(f, 2, 0.0380126) {
                    "logo_aa 1"
                } else if w.ge32(f, 0, 0.400423) {
                    "logo_aa 1"
                } else if w.ge32(f, 3, 0.136656) {
                    "logo_aa 1"
                } else if w.ge32(f, 8, 0.000193388) {
                    "logo_aa 2"
                } else {
                    "photo 1"
                }
            } else if w.ge32(f, 2, 0.0540923) {
                "logo_aa 1"
            } else {
                "photo 1"
            }
        } else if w.ge32(f, 2, 0.0285461) {
            "logo_aa 1" // f5 >= 0.998571, f1 >= 0.00193523 tested; all "logo_aa 1"
        } else if w.ge32(f, 4, 0.674069) {
            if w.ge32(f, 18, 0.00132773) {
                "logo_aa 2"
            } else {
                let in_table = IMAGE_TYPE_EXTENSIONS.contains(&ext);
                w.path.push(Split { feature: EXT_FEATURE, value: if in_table { 1.0 } else { 0.0 }, threshold: 0.5, ge: in_table });
                if in_table { "logo_aa 1" } else { "logo_aa 2" }
            }
        } else if w.ge32(f, 2, 0.0238979) {
            "logo_aa 1"
        } else {
            "logo_aa 2"
        }
    } else if w.ge32(f, 18, 0.00219943) {
        if w.ge32(f, 0, 0.406237) {
            "logo_aa 2" // f4 >= 0.863632 tested; both "logo_aa 2"
        } else if w.ge32(f, 2, 0.0162755) {
            "photo 1"
        } else {
            "logo_aa 2"
        }
    } else if w.ge32(f, 3, 0.0923396) {
        if w.ge32(f, 2, 0.0111265) {
            if w.ge32(f, 8, 0.000665414) {
                "logo_aa 1"
            } else if w.ge32(f, 9, 400368.0) {
                if w.ge32(f, 19, 3.515e-07) { "logo_aa 2" } else { "logo_aa 1" }
            } else {
                "logo_aa 2"
            }
        } else {
            "logo_aa 2" // f0 >= 0.588894, f9 >= 829496.0 tested; all "logo_aa 2"
        }
    } else if w.ge32(f, 16, 0.111529) {
        if w.ge32(f, 11, 0.00792502) {
            "logo_aa 2" // f6 >= 0.00258916, f1 >= 0.00644939 tested; all "logo_aa 2"
        } else if w.ge32(f, 13, 57.5) {
            "logo_aa 1"
        } else {
            "logo_aa 0"
        }
    } else {
        "logo_aa 2"
    }
}

/// The image-type tree without the path. `ext` must be canonical (see [`image_type_traced`]).
pub fn image_type(f: &[f32; 20], ext: &str) -> &'static str {
    image_type_traced(f, ext, &mut Vec::new())
}

// ---------------------------------------------------------------- 3.2 palette mode

/// The palette-mode tree over the 62-feature vector, with the path recorded. Returns the palette code:
/// 2 = two colours, 3..=9 = fixed palette of that size, 13 = flexible (the tree never emits
/// 10..=12). The type-name string argument only matters in a subtree whose leaves are all
/// `"13"`, so it is not taken.
#[allow(clippy::if_same_then_else)] // sibling leaves may coincide
pub fn palette_mode_traced(f: &[f64; 62], path: &mut Vec<Split>) -> u8 {
    let mut w = Walk { path };
    if w.ge64(f, 50, 2.69034) {
        if w.ge64(f, 40, 0.288933) {
            if w.ge64(f, 13, 2.04511) {
                if w.ge64(f, 36, 7.5) {
                    13 // f23 >= 4.5, f12 >= 2.48991 tested; all "13"
                } else if w.ge64(f, 50, 3.56775) {
                    // f60 >= 22.1353 tested on the "13" side; both "13"
                    if w.ge64(f, 41, 0.160751) { 13 } else { 5 }
                } else if w.ge64(f, 51, 3296.27) {
                    2
                } else {
                    13 // f50 >= 2.95226 tested; both "13"
                }
            } else if w.ge64(f, 15, 7.5) {
                if w.ge64(f, 36, 5.5) {
                    if w.ge64(f, 3, 8.5) {
                        if w.ge64(f, 44, 0.129347) { 9 } else { 8 }
                    } else if w.ge64(f, 16, 6.5) {
                        if w.ge64(f, 42, 0.313304) { 7 } else { 6 }
                    } else {
                        13
                    }
                } else if w.ge64(f, 41, 0.136787) {
                    4 // f39 >= 0.82129 tested; both "4"
                } else {
                    5
                }
            } else if w.ge64(f, 51, 2004.84) {
                if w.ge64(f, 0, 986.0) { 3 } else { 2 }
            } else if w.ge64(f, 36, 6.5) {
                if w.ge64(f, 10, 1.24186) { 13 } else { 8 }
            } else {
                13 // type name vs "logo_aa 0/1/2" and f11 >= 1.82331 tested; all "13"
            }
        } else if w.ge64(f, 39, 0.333629) {
            if w.ge64(f, 15, 6.5) {
                4 // f40 >= 0.140562 tested; both "4"
            } else if w.ge64(f, 12, 2.2514) {
                13
            } else if w.ge64(f, 36, 3.5) {
                if w.ge64(f, 39, 0.413465) { 4 } else { 3 }
            } else {
                3
            }
        } else {
            3 // f39 >= 0.160295 tested; both "3"
        }
    } else if w.ge64(f, 50, 1.73555) {
        if w.ge64(f, 51, 995.704) {
            2 // f50 >= 2.35779, f15 >= 2.5 tested; all "2"
        } else if w.ge64(f, 36, 2.5) {
            if w.ge64(f, 39, 0.351533) {
                if w.ge64(f, 13, 0.938407) {
                    13
                } else if w.ge64(f, 50, 2.52056) {
                    4
                } else {
                    13
                }
            } else {
                3
            }
        } else {
            2
        }
    } else if w.ge64(f, 51, 217.677) {
        2 // f2 >= 3.5 tested; both "2"
    } else if w.ge64(f, 37, 35.25) {
        2
    } else {
        3
    }
}

/// The palette-mode tree without the path.
pub fn palette_mode(f: &[f64; 62]) -> u8 {
    palette_mode_traced(f, &mut Vec::new())
}

// ---------------------------------------------------------------- 3.3 – 3.5 boolean trees

/// Shadow-segment tree over the 42-feature vector. `file_type` is accepted for signature
/// symmetry with [`not_false_positive`] and is ignored.
pub fn shadowing_segment(f: &[f64; 42], _file_type: i32) -> bool {
    if f[23] >= 0.00402429 {
        if f[23] >= 0.0241458 {
            return false;
        }
        if f[5] >= 0.0473801 {
            return false;
        }
        if f[22] >= 0.0138127 {
            return true;
        }
        return f[39] >= 0.0102382;
    }
    if f[18] >= 1.5 {
        if f[20] < 0.5 {
            return false;
        }
        if f[19] < 0.5 {
            return f[1] < 0.0112894;
        }
        if f[41] >= 0.449972 {
            return false;
        }
        if f[21] < 0.118876 {
            return f[0] < 41.535;
        }
        return f[11] < 5.5;
    }
    if f[14] < 1.5 {
        return false;
    }
    if f[5] < 0.0491163 {
        return f[20] < 1.5;
    }
    f[22] >= 0.196468
}

/// False-positive tree over the 42-feature vector. `file_type` is the [`super::file_type_code`]
/// of the input (`.gif` 0, `.jpg`/`.jpeg` 1, `.png` 2, else −1).
pub fn not_false_positive(f: &[f64; 42], file_type: i32) -> bool {
    if f[37] >= 3.57554 {
        return f[35] < 0.00258463;
    }
    if f[28] >= 0.0442212 {
        if file_type == 0 {
            return true;
        }
        if f[34] >= 0.694472 {
            return false;
        }
        return f[0] >= 3.09081;
    }
    // `(file_type - 1) as u32 > 1`: true for every code except 1 and 2 (−1 and 0 included).
    if (file_type.wrapping_sub(1) as u32) > 1 && f[39] < 0.00627504 {
        return f[4] >= 0.934367;
    }
    true
}

/// Corner-puncturing tree over the 21-feature vector.
pub fn punctured_node(f: &[f64; 21]) -> bool {
    if f[6] >= 0.611194 {
        if f[15] < 0.5 {
            return f[6] >= 1.72002;
        }
        if f[16] >= 0.097537 {
            return false;
        }
        if f[6] >= 1.42496 {
            return true;
        }
        if f[2] < 0.122841 {
            return true;
        }
        if f[0] < 0.445642 {
            return true;
        }
        return f[8] < 0.0046405;
    }
    if f[6] < 0.282594 {
        return false;
    }
    if f[0] >= 0.322933 {
        return false;
    }
    if f[6] >= 0.483023 {
        return true;
    }
    if f[0] < 0.0286571 {
        return true;
    }
    f[2] < 0.00209524
}
