//! Corner puncturing: the 21 window features. The
//! decision tree for punctured nodes lives in [`crate::classify`] with the other trees.

use super::{ELEM_PUNCTURED, ELEM_WINDOW_MAX};
use crate::classify::is_probably_punctured_node;
use crate::types::{NodeKind, Vec2, VectorGraph};

/// Number of corner features.
pub const NUM_FEATURES: usize = 21;
/// Loops need more than this many nodes to be examined (window of 7).
const MIN_LOOP_LEN: usize = 6;

/// Population standard deviation `sqrt(mean(x²) − mean²)`.
fn pop_std(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let m2 = v.iter().map(|x| x * x).sum::<f64>() / n;
    (m2 - m * m).max(0.0).sqrt()
}

/// The 21 features of a 7-node window `w` (centre `w[3]`).
pub fn corner_features(w: &[Vec2; 7]) -> [f64; NUM_FEATURES] {
    let mut len = [0.0; 6];
    let mut dir = [Vec2::ZERO; 6];
    for k in 0..6 {
        let d = w[k + 1] - w[k];
        len[k] = d.norm();
        dir[k] = if len[k] == 0.0 { Vec2::ZERO } else { d / len[k] };
    }
    let mut t = [0.0; 5];
    for k in 0..5 {
        t[k] = 2.0 - 2.0 * dir[k].dot(dir[k + 1]);
    }
    let small = t[1] <= t[3];
    let mut f = [0.0; NUM_FEATURES];
    f[4] = if small { t[0] } else { t[4] };
    f[5] = if small { t[1] } else { t[3] };
    f[7] = if small { t[3] } else { t[1] };
    f[8] = if small { t[4] } else { t[0] };
    f[0] = t[0] + t[1] + t[3] + t[4];
    f[1] = t[1] + t[3];
    f[2] = f[4] + f[5] + f[8];
    f[3] = f[4] + f[5];
    f[6] = t[2];
    f[9..15].copy_from_slice(&len);
    let tmax = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    f[15] = if t[2] == tmax { 1.0 } else { 0.0 };
    let mut nb = [t[0], t[1], t[3], t[4]];
    nb.sort_by(f64::total_cmp);
    f[16] = nb[0];
    f[17] = nb[1];
    f[18] = pop_std(&nb);
    let mut side = [f[4], f[5], f[8]];
    side.sort_by(f64::total_cmp);
    f[19] = side[1];
    f[20] = pop_std(&side);
    f
}

/// For every loop with more than 6 nodes and every position, set
/// `ELEM_WINDOW_MAX` when the centre is the window's turning maximum, and on a positive
/// tree decision set `ELEM_PUNCTURED` and make an `Interior` node `Hard`. Positions are
/// not changed. Returns the number of newly punctured elements.
pub fn puncture_corners(graph: &mut VectorGraph) -> usize {
    let mut count = 0;
    for r in 0..graph.regions.len() {
        let n = graph.regions[r].loop_nodes.len();
        if n <= MIN_LOOP_LEN {
            continue;
        }
        for i in 0..n {
            let region = &graph.regions[r];
            let w: [Vec2; 7] = std::array::from_fn(|k| graph.nodes[region.loop_nodes[(i + n + k - 3) % n] as usize].pos);
            let f = corner_features(&w);
            let centre = region.loop_nodes[i] as usize;
            let punctured = is_probably_punctured_node(&f);
            let elem = &mut graph.regions[r].elements[i];
            if f[15] == 1.0 {
                elem.flags |= ELEM_WINDOW_MAX;
            }
            if punctured {
                if elem.flags & ELEM_PUNCTURED == 0 {
                    count += 1;
                }
                elem.flags |= ELEM_PUNCTURED;
                let node = &mut graph.nodes[centre];
                if node.kind == NodeKind::Interior {
                    node.kind = NodeKind::Hard;
                }
            }
        }
    }
    count
}
