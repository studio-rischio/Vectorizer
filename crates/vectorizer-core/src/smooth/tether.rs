//! Measurement types 0 and 2: tether every node to its traced position.

use super::Measurement;
use crate::types::{Vec2, VectorGraph};

/// Radius of the free zone of the type-2 hinge (`0.7` px).
pub const HINGE_RADIUS: f64 = 0.7;

/// Tether to `Node.pos0`, applied to every node (border nodes included; their constrained
/// components are zeroed afterwards by the smoother).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tether {
    /// Type 0: `U = Σ |p − p0|²`, `∂U/∂p = 2(p − p0)`.
    Quadratic,
    /// Type 2: `U = Σ max(0, |p − p0| − 0.7)²`, `∂U/∂p = 2(1 − 0.7/|m|)·m` when `|m| > 0.7`.
    Hinge,
}

impl Measurement for Tether {
    fn potential(&mut self, graph: &VectorGraph) -> f64 {
        let mut u = 0.0;
        for n in &graph.nodes {
            let m = n.pos - n.pos0;
            u += match self {
                Tether::Quadratic => m.norm2(),
                Tether::Hinge => {
                    let e = (m.norm() - HINGE_RADIUS).max(0.0);
                    e * e
                }
            };
        }
        u
    }

    fn add_gradient(&mut self, graph: &VectorGraph, grad: &mut [Vec2]) {
        for (g, n) in grad.iter_mut().zip(&graph.nodes) {
            let m = n.pos - n.pos0;
            match self {
                Tether::Quadratic => *g += m * 2.0,
                Tether::Hinge => {
                    let l = m.norm();
                    if l > HINGE_RADIUS {
                        *g += m * (2.0 * (1.0 - HINGE_RADIUS / l));
                    }
                }
            }
        }
    }
}
