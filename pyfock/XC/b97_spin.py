"""
The functionals of ``b97_series.py`` at any spin polarization, one grid point at a time, with analytic derivatives:
wB97 (LibXC 463), wB97X (464), wB97X-D (471), wB97X-D3 (399), wB97X-V (466), B97M-V (254) and wB97M-V (531). The
references are given there.

Exchange and the correlation of the parallel spins are sums over the two spins. The correlation of the opposite spins is
that of the uniform gas times a factor of the averages u((x_a^2 + x_b^2) / 2) and w((t_a + t_b) / 2).

The functions take rho_a, rho_b, sigma_aa, sigma_bb, tau_a, tau_b and return the energy per volume and its derivatives with
respect to rho_a, rho_b, sigma_aa, sigma_bb, tau_a and tau_b.
"""
from numba import njit

from .b97_series import (_CF2, _GAMMA_OS, _GAMMA_SS, _GAMMA_X, _b97m_v_factors, _series5, _u_of_x2, _uniform_energies,
                         _wb97m_v_factors)
from .lda_c_spin import PW92, PW92_ROUNDED
from .mgga_c_spin import RHO_SPIN_MIN, SIGMA_SPIN_MIN, TAU_SPIN_MIN, opposite_spin_energy, spin_variables
from .mgga_helpers import (PW92_POLARIZED, PW92_POLARIZED_ROUNDED, PW92_UNPOLARIZED, PW92_UNPOLARIZED_ROUNDED)
from .pointwise_helpers import _NB, _NBI, _cbrt

__all__ = ['gga_xc_wb97_spin', 'mgga_xc_b97m_spin']


@njit(**_NBI)
def _wb97_one_spin(r, s, params):
    """Exchange and parallel-spin correlation of one spin: e, de/dr, de/ds, and the uniform gas u, du/dr."""
    omega, cx, css, _ = params
    x2, _, x_r, x_s, _, _ = spin_variables(r, max(s, SIGMA_SPIN_MIN), TAU_SPIN_MIN)
    ex, dex, ess, dess, _, _ = _uniform_energies(_cbrt(2.0 * r), omega, PW92_POLARIZED_ROUNDED, PW92_UNPOLARIZED_ROUNDED)
    u, du = _u_of_x2(x2, _GAMMA_X)
    gx, dgx = _series5(u, cx)
    dgx *= du
    u, du = _u_of_x2(x2, _GAMMA_SS)
    gs, dgs = _series5(u, css)
    dgs *= du
    d = r * (ex * dgx + ess * dgs)
    return (r * (ex * gx + ess * gs), (ex + dex) * gx + (ess + dess) * gs + d * x_r, d * x_s, r * ess, ess + dess)


@njit(**_NBI)
def gga_xc_wb97_spin(ra, rb, saa, sbb, params):
    """The semilocal part of a member of the wB97 family (an entry of ``WB97_SERIES``)."""
    ea = va = vaa = ua = ua_r = 0.0
    eb = vb = vbb = ub = ub_r = 0.0
    if ra > RHO_SPIN_MIN:
        ea, va, vaa, ua, ua_r = _wb97_one_spin(ra, saa, params)
    if rb > RHO_SPIN_MIN:
        eb, vb, vbb, ub, ub_r = _wb97_one_spin(rb, sbb, params)
    e = ea + eb
    if ra > RHO_SPIN_MIN and rb > RHO_SPIN_MIN:
        xa, _, xa_r, xa_s, _, _ = spin_variables(ra, max(saa, SIGMA_SPIN_MIN), TAU_SPIN_MIN)
        xb, _, xb_r, xb_s, _, _ = spin_variables(rb, max(sbb, SIGMA_SPIN_MIN), TAU_SPIN_MIN)
        u, du = _u_of_x2(0.5 * (xa + xb), _GAMMA_OS)
        g, dg = _series5(u, params[3])
        c, c_a, c_b = opposite_spin_energy(ra, rb, ua, ua_r, ub, ub_r, PW92_ROUNDED)
        d = 0.5 * c * dg * du
        e += c * g
        va += c_a * g + d * xa_r
        vb += c_b * g + d * xb_r
        vaa += d * xa_s
        vbb += d * xb_s
    return e, va, vb, vaa, vbb, 0.0, 0.0


@njit(**_NBI)
def _b97m_factors(range_separated, w, ux, us, uo):
    if range_separated:
        return _wb97m_v_factors(w, ux, us, uo)
    return _b97m_v_factors(w, ux, us, uo)


@njit(**_NBI)
def _b97m_one_spin(r, s, t, omega, range_separated):
    x2, y, x_r, x_s, y_r, y_t = spin_variables(r, max(s, SIGMA_SPIN_MIN), max(t, TAU_SPIN_MIN))
    ex, dex, ess, dess, _, _ = _uniform_energies(_cbrt(2.0 * r), omega, PW92_POLARIZED, PW92_UNPOLARIZED)
    v = 1.0 / (_CF2 + y)
    w = (_CF2 - y) * v
    w_y = -2.0 * _CF2 * v * v
    ux, dux = _u_of_x2(x2, _GAMMA_X)
    us, dus = _u_of_x2(x2, _GAMMA_SS)
    gx, gx_w, gx_u, gs, gs_w, gs_u, _, _, _ = _b97m_factors(range_separated, w, ux, us, 0.0)
    d = r * (ex * gx_u * dux + ess * gs_u * dus)
    dy = r * (ex * gx_w + ess * gs_w) * w_y
    return (r * (ex * gx + ess * gs), (ex + dex) * gx + (ess + dess) * gs + d * x_r + dy * y_r, d * x_s, dy * y_t,
            r * ess, ess + dess)


@njit(**_NB)
def mgga_xc_b97m_spin(range_separated, ra, rb, saa, sbb, ta, tb):
    """The semilocal part of B97M-V, or of wB97M-V if ``range_separated``."""
    omega = 0.3 if range_separated else 0.0
    ea = va = vaa = vta = ua = ua_r = 0.0
    eb = vb = vbb = vtb = ub = ub_r = 0.0
    if ra > RHO_SPIN_MIN:
        ea, va, vaa, vta, ua, ua_r = _b97m_one_spin(ra, saa, ta, omega, range_separated)
    if rb > RHO_SPIN_MIN:
        eb, vb, vbb, vtb, ub, ub_r = _b97m_one_spin(rb, sbb, tb, omega, range_separated)
    e = ea + eb
    if ra > RHO_SPIN_MIN and rb > RHO_SPIN_MIN:
        xa, ya, xa_r, xa_s, ya_r, ya_t = spin_variables(ra, max(saa, SIGMA_SPIN_MIN), max(ta, TAU_SPIN_MIN))
        xb, yb, xb_r, xb_s, yb_r, yb_t = spin_variables(rb, max(sbb, SIGMA_SPIN_MIN), max(tb, TAU_SPIN_MIN))
        u, du = _u_of_x2(0.5 * (xa + xb), _GAMMA_OS)
        # t = CF2 / y of each spin and their average
        t = 0.5 * _CF2 * (1.0 / ya + 1.0 / yb)
        v = 1.0 / (t + 1.0)
        w = (t - 1.0) * v
        w_t = 2.0 * v * v
        _, _, _, _, _, _, g, g_w, g_u = _b97m_factors(range_separated, w, 0.0, 0.0, u)
        c, c_a, c_b = opposite_spin_energy(ra, rb, ua, ua_r, ub, ub_r, PW92)
        d = 0.5 * c * g_u * du
        k = -0.5 * c * g_w * w_t * _CF2
        dya = k / (ya * ya)
        dyb = k / (yb * yb)
        e += c * g
        va += c_a * g + d * xa_r + dya * ya_r
        vb += c_b * g + d * xb_r + dyb * yb_r
        vaa += d * xa_s
        vbb += d * xb_s
        vta += dya * ya_t
        vtb += dyb * yb_t
    return e, va, vb, vaa, vbb, vta, vtb
