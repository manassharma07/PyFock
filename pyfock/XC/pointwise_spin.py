"""
The native functionals at any spin polarization.

Exchange follows from the unpolarized functionals by the exact spin scaling

    E_x[rho_a, rho_b] = (E_x[2 rho_a] + E_x[2 rho_b]) / 2

(G. L. Oliver and J. P. Perdew, Phys. Rev. A 20, 397 (1979)), so it needs no kernels of its own: ``EXCHANGE_IDS`` lists
the functionals this holds for. Correlation has the scalar kernels of ``lda_c_spin.py``, ``gga_c_spin.py`` and
``mgga_c_spin.py``, listed in ``CORRELATION_IDS`` together with the B97 family of ``b97_spin.py``, whose exchange and
correlation are one functional; :func:`correlation_spin_point` selects one of them.

A functional outside the two lists has no native spin-polarized version yet and is evaluated by pylibxc
(:func:`pyfock.Integrals.eval_xc_3_spin`).
"""
import numpy as np
from numba import njit

from .b97_series import WB97_SERIES
from .b97_spin import gga_xc_wb97_spin, mgga_xc_b97m_spin
from .gga_c_spin import (PBE_SOL_SPIN, PBE_SPIN, gga_c_lyp_spin, gga_c_p86_spin, gga_c_pbe_spin, gga_c_pw91_spin)
from .lda_c_spin import (PW92, PW92_ROUNDED, PZ81, PZ81_CONTINUOUS, lda_c_pw92_spin, lda_c_pz81_spin, lda_c_vwn5_spin,
                         lda_c_vwn_rpa_spin)
from .mgga_c_spin import mgga_c_m06_l_spin, mgga_c_r2scan_spin, mgga_c_scan_spin, mgga_c_tpss_spin
from .pointwise import SR_B88_033
from .pointwise_helpers import _NB, _NBI, _cbrt, _finite, RHO_MIN
from .xcfunc_handler import get_functional_citation, get_hybrid_components, is_pyfock_only

__all__ = ['EXCHANGE_IDS', 'CORRELATION_IDS', 'correlation_spin_point', 'has_native_spin_kernel', 'spin_components']

EXCHANGE_IDS = frozenset((1, 101, 106, 109, 116, 117, 144, SR_B88_033, 202, 203, 263, 497, 707))
"""Exchange functionals that are evaluated for the two spins by the spin scaling."""

CORRELATION_IDS = frozenset((7, 8, 9, 10, 12, 13, 130, 131, 132, 133, 134, 231, 233, 254, 267, 498, 531)) | frozenset(WB97_SERIES)
"""Correlation functionals, and exchange-correlation functionals of the B97 family, with a kernel for any spin polarization."""

_WB97_463 = WB97_SERIES[463]
_WB97_464 = WB97_SERIES[464]
_WB97_471 = WB97_SERIES[471]
_WB97_399 = WB97_SERIES[399]
_WB97_466 = WB97_SERIES[466]


def has_native_spin_kernel(fid):
    """Whether the functional ``fid`` (one component, not a sum) has a native spin-polarized version."""
    return int(fid) in EXCHANGE_IDS or int(fid) in CORRELATION_IDS


def spin_components(funcids):
    """
    The components of the functionals ``funcids`` (hybrids and sums expanded, without the exact exchange) as three
    lists of ``(coefficient, ID)``: exchange and correlation with a native spin-polarized version, and the rest, which
    only LibXC provides. Raises NotImplementedError for a component that neither of the two has.
    """
    exchange, correlation, rest = [], [], []
    for funcid in funcids:
        for coef, fid in get_hybrid_components(int(funcid)):
            fid = int(fid)
            if fid in EXCHANGE_IDS:
                exchange.append((float(coef), fid))
            elif fid in CORRELATION_IDS:
                correlation.append((float(coef), fid))
            elif is_pyfock_only(fid):
                raise NotImplementedError('No spin-polarized version of this functional is available:\n'
                                          + get_functional_citation(fid))
            else:
                rest.append((float(coef), fid))
    return exchange, correlation, rest


@njit(**_NBI)
def _correlation_energy(fid, rho, rs, up, down, sigma):
    """e, de/dr_s, de/dzeta, de/dsigma, de/drho (at fixed r_s) of a functional of the total gradient."""
    if fid == 130:
        return gga_c_pbe_spin(rho, rs, up, down, sigma, PBE_SPIN)
    if fid == 133:
        return gga_c_pbe_spin(rho, rs, up, down, sigma, PBE_SOL_SPIN)
    if fid == 134:
        return gga_c_pw91_spin(rho, rs, up, down, sigma)
    if fid == 132:
        return gga_c_p86_spin(rho, rs, up, down, sigma)
    if fid == 7:
        e, e_rs, e_z = lda_c_vwn5_spin(rs, up, down)
    elif fid == 8:
        e, e_rs, e_z = lda_c_vwn_rpa_spin(rs, up, down)
    elif fid == 9:
        e, e_rs, e_z = lda_c_pz81_spin(rs, up, down, PZ81)
    elif fid == 10:
        e, e_rs, e_z = lda_c_pz81_spin(rs, up, down, PZ81_CONTINUOUS)
    elif fid == 12:
        e, e_rs, e_z = lda_c_pw92_spin(rs, up, down, PW92_ROUNDED)
    elif fid == 13:
        e, e_rs, e_z = lda_c_pw92_spin(rs, up, down, PW92)
    else:
        e, e_rs, e_z = 0.0, 0.0, 0.0
    return e, e_rs, e_z, 0.0, 0.0


@njit(**_NB)
def _wb97_family(fid, ra, rb, saa, sbb):
    if fid == 463:
        return gga_xc_wb97_spin(ra, rb, saa, sbb, _WB97_463)
    if fid == 464:
        return gga_xc_wb97_spin(ra, rb, saa, sbb, _WB97_464)
    if fid == 471:
        return gga_xc_wb97_spin(ra, rb, saa, sbb, _WB97_471)
    if fid == 399:
        return gga_xc_wb97_spin(ra, rb, saa, sbb, _WB97_399)
    return gga_xc_wb97_spin(ra, rb, saa, sbb, _WB97_466)


@njit(**_NB)
def _general_spin_point(fid, ra, rb, saa, sab, sbb, ta, tb):
    """The functionals that return all derivatives themselves, before the check for finite numbers."""
    if fid == 131:
        e, va, vb, vaa, vab, vbb = gga_c_lyp_spin(ra, rb, saa, sab, sbb)
        return e, va, vb, vaa, vab, vbb, 0.0, 0.0
    if fid == 231:
        return mgga_c_tpss_spin(ra, rb, saa, sab, sbb, ta, tb)
    if fid == 233:
        return mgga_c_m06_l_spin(ra, rb, saa, sab, sbb, ta, tb)
    if fid == 267:
        return mgga_c_scan_spin(ra, rb, saa, sab, sbb, ta, tb)
    if fid == 498:
        return mgga_c_r2scan_spin(ra, rb, saa, sab, sbb, ta, tb)
    if fid == 254 or fid == 531:
        e, va, vb, vaa, vbb, vta, vtb = mgga_xc_b97m_spin(fid == 531, ra, rb, saa, sbb, ta, tb)
    else:
        e, va, vb, vaa, vbb, vta, vtb = _wb97_family(fid, ra, rb, saa, sbb)
    return e, va, vb, vaa, 0.0, vbb, vta, vtb


@njit(**_NB)
def correlation_spin_point(fid, ra, rb, saa, sab, sbb, ta, tb):
    """
    Energy per volume of the functional ``fid`` (one of ``CORRELATION_IDS``) at one point and its derivatives with
    respect to rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, tau_a and tau_b.
    """
    ra = max(ra, 0.0)
    rb = max(rb, 0.0)
    rho = ra + rb
    if rho < RHO_MIN:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if fid == 131 or fid >= 231:
        e, va, vb, vaa, vab, vbb, vta, vtb = _general_spin_point(fid, ra, rb, saa, sab, sbb, ta, tb)
        return (_finite(e), _finite(va), _finite(vb), _finite(vaa), _finite(vab), _finite(vbb), _finite(vta),
                _finite(vtb))
    up = 2.0 * ra / rho
    down = 2.0 * rb / rho
    rs = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / _cbrt(rho)
    sigma = max(saa + 2.0 * sab + sbb, 0.0)
    e, e_rs, e_z, e_s, e_r = _correlation_energy(fid, rho, rs, up, down, sigma)
    v = e - e_rs * rs / 3.0 + rho * e_r
    vs = _finite(rho * e_s)
    # rho dzeta/drho_a = 1 - zeta, rho dzeta/drho_b = -(1 + zeta)
    return _finite(rho * e), _finite(v + e_z * down), _finite(v - e_z * up), vs, 2.0 * vs, vs, 0.0, 0.0
