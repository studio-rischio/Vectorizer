//! Smoothness priors of the contour smoother.
//!
//! Every prior is a function of three consecutive contour nodes `a → b → c` and of the
//! `ce_step` (lattice span) of the two edges meeting at `b`: `ce1` for `a → b` (the element
//! ending at `b`) and `ce2` for `b → c`. The gradient functions return the partial
//! derivatives with respect to `a` and `c`; by translation invariance the derivative with
//! respect to `b` is `-(ga + gc)`.

use crate::types::Vec2;
use crate::{Error, Result};

/// Regulariser inside the angular prior's square root (`sqrt(2 − 2cs + 0.001)`).
pub const ANGULAR_EPS: f64 = 0.001;

/// Prior selected by the preset's per-phase prior type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PriorKind {
    /// Code 0: squared second difference of the span-normalised edge vectors.
    Quadratic,
    /// Code 3: unit-tangent chord plus the edge-length-difference penalty `L`.
    Angular { length_weight: f64 },
}

impl PriorKind {
    /// Map a preset code to a prior. Code 1 (sqrt) ignores `ce_step` and is
    /// unsupported; every other code but 0 and 3 is invalid; both are errors.
    pub fn from_code(code: i32, length_weight: f64) -> Result<Self> {
        match code {
            0 => Ok(PriorKind::Quadratic),
            3 => Ok(PriorKind::Angular { length_weight }),
            1 => Err(Error::InvalidParameter(
                "prior type 1 (sqrt) is unsupported (it ignores ce_step)".into(),
            )),
            n => Err(Error::InvalidParameter(format!("{n} is not a valid prior code"))),
        }
    }

    /// Potential of this prior at `(a, b, c)`.
    #[inline]
    pub fn potential(self, pa: Vec2, pb: Vec2, pc: Vec2, ce1: f64, ce2: f64) -> f64 {
        match self {
            PriorKind::Quadratic => quadratic_potential(pa, pb, pc, ce1, ce2),
            PriorKind::Angular { length_weight } => angular_potential(pa, pb, pc, ce1, ce2, length_weight),
        }
    }

    /// `(∂/∂a, ∂/∂c)` of this prior at `(a, b, c)`.
    #[inline]
    pub fn gradient(self, pa: Vec2, pb: Vec2, pc: Vec2, ce1: f64, ce2: f64) -> (Vec2, Vec2) {
        match self {
            PriorKind::Quadratic => quadratic_gradient(pa, pb, pc, ce1, ce2),
            PriorKind::Angular { length_weight } => angular_gradient(pa, pb, pc, ce1, ce2, length_weight),
        }
    }
}

/// `D = d2/ce2 − d1/ce1` with `d1 = b − a`, `d2 = c − b`.
#[inline]
fn second_difference(pa: Vec2, pb: Vec2, pc: Vec2, ce1: f64, ce2: f64) -> Vec2 {
    (pc - pb) / ce2 - (pb - pa) / ce1
}

/// Quadratic prior `|d2/ce2 − d1/ce1|²`.
#[inline]
pub fn quadratic_potential(pa: Vec2, pb: Vec2, pc: Vec2, ce1: f64, ce2: f64) -> f64 {
    second_difference(pa, pb, pc, ce1, ce2).norm2()
}

/// `(2D/ce1, 2D/ce2)`.
#[inline]
pub fn quadratic_gradient(pa: Vec2, pb: Vec2, pc: Vec2, ce1: f64, ce2: f64) -> (Vec2, Vec2) {
    let d = second_difference(pa, pb, pc, ce1, ce2);
    (d * (2.0 / ce1), d * (2.0 / ce2))
}

/// Unit vector and length; a zero-length edge gives the zero vector (avoiding NaN).
#[inline]
fn unit(d: Vec2) -> (Vec2, f64) {
    let l = d.norm();
    if l > 0.0 { (d / l, l) } else { (Vec2::ZERO, 0.0) }
}

/// Angular prior `L·(l2/ce2 − l1/ce1)² + sqrt(2 − 2·u1·u2 + 0.001)`.
#[inline]
pub fn angular_potential(pa: Vec2, pb: Vec2, pc: Vec2, ce1: f64, ce2: f64, length_weight: f64) -> f64 {
    let (u1, l1) = unit(pb - pa);
    let (u2, l2) = unit(pc - pb);
    let cs = u1.dot(u2);
    let dl = l2 / ce2 - l1 / ce1;
    length_weight * dl * dl + (2.0 - 2.0 * cs + ANGULAR_EPS).sqrt()
}

/// `(∂/∂a, ∂/∂c)` of [`angular_potential`].
///
/// With a zero-length edge the angular part contributes no gradient (its unit vector is
/// taken as zero), so the result stays finite.
#[inline]
pub fn angular_gradient(pa: Vec2, pb: Vec2, pc: Vec2, ce1: f64, ce2: f64, length_weight: f64) -> (Vec2, Vec2) {
    let (u1, l1) = unit(pb - pa);
    let (u2, l2) = unit(pc - pb);
    let cs = u1.dot(u2);
    let ang = (2.0 - 2.0 * cs + ANGULAR_EPS).sqrt();
    let dl = l2 / ce2 - l1 / ce1;
    let k = 2.0 * length_weight * dl;
    let mut ga = u1 * (k / ce1);
    let mut gc = u2 * (k / ce2);
    if l1 > 0.0 && l2 > 0.0 {
        ga += (u2 - u1 * cs) * (1.0 / l1) / ang;
        gc += (u1 - u2 * cs) * (-1.0 / l2) / ang;
    }
    (ga, gc)
}
