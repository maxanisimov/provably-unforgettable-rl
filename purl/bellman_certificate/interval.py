"""Sound interval arithmetic on float64 numpy arrays.

Every function returns an enclosure ``[lo, hi]`` of the exact real-arithmetic result for
all real inputs inside the input intervals. Directed rounding is emulated with
``np.nextafter``: an IEEE-754 round-to-nearest result lies within half an ulp of the exact
value, so stepping one ulp outwards gives a valid bound.

Because IEEE rounding is monotone, the same enclosures also contain the result of the
corresponding float64 computation (e.g. ``fl(a + b)``) whenever the float inputs lie in
the input intervals. This is what lets us bound the Gymnasium float64 dynamics as well as
the real-arithmetic ones.

Assumption (documented in the README): the platform ``cos``/``sin``/``exp`` are accurate
to within one ulp. We widen their results by two ulps.
"""

from __future__ import annotations

import numpy as np

U64 = 2.0**-53  # unit roundoff, binary64
U32 = 2.0**-24  # unit roundoff, binary32
TINY = 1e-300  # absolute slack that covers underflow in error bounds

PI_LO = np.float64(np.pi)  # np.pi < pi
PI_HI = np.nextafter(PI_LO, np.inf)


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


def down2(x):
    return down(down(x))


def up2(x):
    return up(up(x))


def gamma(n: int, u: float = U64) -> float:
    """Higham's gamma_n = n u / (1 - n u), rounded up generously."""
    nu = n * u
    return float(up2(nu / (1.0 - nu)) * (1.0 + 1e-6))


# ----------------------------------------------------------------------------- basic ops


def add(alo, ahi, blo, bhi):
    return down(alo + blo), up(ahi + bhi)


def sub(alo, ahi, blo, bhi):
    return down(alo - bhi), up(ahi - blo)


def mul(alo, ahi, blo, bhi):
    p = np.stack(np.broadcast_arrays(alo * blo, alo * bhi, ahi * blo, ahi * bhi))
    return down(p.min(axis=0)), up(p.max(axis=0))


def scale(alo, ahi, c: float):
    """Multiply an interval by a float constant c."""
    if c >= 0:
        return down(alo * c), up(ahi * c)
    return down(ahi * c), up(alo * c)


def clip(alo, ahi, lower: float, upper: float):
    """Clipping is monotone and exact in floating point."""
    return np.clip(alo, lower, upper), np.clip(ahi, lower, upper)


def hull_with(alo, ahi, value: float, mask):
    """Hull of [alo, ahi] with the point `value` where `mask` is true."""
    lo = np.where(mask, np.minimum(alo, value), alo)
    hi = np.where(mask, np.maximum(ahi, value), ahi)
    return lo, hi


# ---------------------------------------------------------------------- trig functions


def _contains_multiple(tlo, thi, offset_lo, offset_hi, period_mult: float):
    """True where [tlo, thi] may contain offset + k * period_mult * pi for an integer k.

    The point offset + k*m*pi is enclosed by [offset_lo + k*m*PI_LO, offset_hi + k*m*PI_HI]
    (for k >= 0; reversed for k < 0). We check all k that can possibly matter.
    """
    tlo = np.asarray(tlo, dtype=np.float64)
    thi = np.asarray(thi, dtype=np.float64)
    out = np.zeros(np.broadcast(tlo, thi).shape, dtype=bool)
    if out.size == 0:
        return out
    kmin = int(np.floor((np.min(tlo) - 2.0) / (period_mult * PI_LO))) - 1
    kmax = int(np.ceil((np.max(thi) + 2.0) / (period_mult * PI_LO))) + 1
    for k in range(kmin, kmax + 1):
        a = k * period_mult * PI_LO
        b = k * period_mult * PI_HI
        plo = down2(offset_lo + min(a, b))
        phi = up2(offset_hi + max(a, b))
        out |= (tlo <= phi) & (thi >= plo)
    return out


def cos_interval(tlo, thi):
    """Enclosure of {cos t : t in [tlo, thi]}."""
    clo_end = np.cos(tlo)
    chi_end = np.cos(thi)
    lo = down2(np.minimum(clo_end, chi_end))
    hi = up2(np.maximum(clo_end, chi_end))
    has_max = _contains_multiple(tlo, thi, 0.0, 0.0, 2.0)  # t = 2k pi
    has_min = _contains_multiple(tlo, thi, PI_LO, PI_HI, 2.0)  # t = pi + 2k pi
    hi = np.where(has_max, 1.0, hi)
    lo = np.where(has_min, -1.0, lo)
    return np.clip(lo, -1.0, 1.0), np.clip(hi, -1.0, 1.0)


def sin_interval(tlo, thi):
    """Enclosure of {sin t : t in [tlo, thi]}."""
    slo_end = np.sin(tlo)
    shi_end = np.sin(thi)
    lo = down2(np.minimum(slo_end, shi_end))
    hi = up2(np.maximum(slo_end, shi_end))
    half_lo, half_hi = PI_LO / 2.0, PI_HI / 2.0  # exact halving
    has_max = _contains_multiple(tlo, thi, half_lo, half_hi, 2.0)  # pi/2 + 2k pi
    has_min = _contains_multiple(tlo, thi, -half_hi, -half_lo, 2.0)  # -pi/2 + 2k pi
    hi = np.where(has_max, 1.0, hi)
    lo = np.where(has_min, -1.0, lo)
    return np.clip(lo, -1.0, 1.0), np.clip(hi, -1.0, 1.0)


def exp_lo(x):
    return np.maximum(down2(np.exp(x)), 0.0)


def exp_hi(x):
    return up2(np.exp(x))


# ------------------------------------------------------------------- affine operations


def affine_error(abs_sum, n_terms: int, u: float = U64):
    """Bound on |fl(sum of n products) - exact| given an (approximate) sum of |terms|.

    Higham: |fl(sum x_i y_i) - sum x_i y_i| <= gamma_n sum |x_i y_i| for any summation
    order (FMA only helps). The factor 2 covers the rounding of `abs_sum` itself.
    """
    return up(abs_sum * (2.0 * gamma(n_terms + 2, u))) + TINY


def interval_affine(lo, hi, wlo, whi, blo, bhi, nonneg_input: bool):
    """Enclose {W x + b : x in [lo, hi], W in [wlo, whi], b in [blo, bhi]}.

    lo, hi: (N, n_in). wlo, whi: (n_out, n_in). blo, bhi: (n_out,).
    The bound is the exact interval product (no midpoint-radius overestimation) plus a
    rigorous rounding-error term.
    """
    n_in = lo.shape[-1]
    if nonneg_input:
        # x >= 0: min_w w*x is attained at w = wlo, min over x then picks lo or hi by sign.
        wlo_p, wlo_n = np.maximum(wlo, 0.0), np.minimum(wlo, 0.0)
        whi_p, whi_n = np.maximum(whi, 0.0), np.minimum(whi, 0.0)
        s_lo = lo @ wlo_p.T + hi @ wlo_n.T + blo
        s_hi = hi @ whi_p.T + lo @ whi_n.T + bhi
        a_lo = lo @ wlo_p.T - hi @ wlo_n.T + np.abs(blo)
        a_hi = hi @ whi_p.T - lo @ whi_n.T + np.abs(bhi)
        n_terms = 2 * n_in + 1
    else:
        # general sign: exact product range from the four endpoint products, per term.
        x_lo = lo[:, None, :]
        x_hi = hi[:, None, :]
        p = np.stack(
            [wlo * x_lo, wlo * x_hi, whi * x_lo, whi * x_hi], axis=0
        )  # (4, N, n_out, n_in)
        pmin = p.min(axis=0)
        pmax = p.max(axis=0)
        s_lo = pmin.sum(axis=-1) + blo
        s_hi = pmax.sum(axis=-1) + bhi
        a_lo = np.abs(pmin).sum(axis=-1) + np.abs(blo)
        a_hi = np.abs(pmax).sum(axis=-1) + np.abs(bhi)
        n_terms = n_in + 1
    out_lo = down(s_lo - affine_error(a_lo, n_terms))
    out_hi = up(s_hi + affine_error(a_hi, n_terms))
    return out_lo, out_hi


def point_affine(lo, hi, w, b, nonneg_input: bool):
    return interval_affine(lo, hi, w, w, b, b, nonneg_input)


def float32_affine_widening(lo, hi, wabs_max, babs_max):
    """Extra width that covers evaluating an affine layer in float32 arithmetic.

    If h_fl is the float32 input (enclosed by [lo, hi]) then
    |fl32(W h_fl + b) - (W h_fl + b)| <= gamma_{n+1}^{(32)} (|W| |h_fl| + |b|).
    """
    n_in = lo.shape[-1]
    hmax = np.maximum(np.abs(lo), np.abs(hi))
    a = hmax @ wabs_max.T + babs_max
    return up(a * (2.0 * gamma(n_in + 2, U32))) + TINY
