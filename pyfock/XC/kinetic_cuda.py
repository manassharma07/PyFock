"""
Kinetic-energy density functionals on the GPU: CUDA device functions with the arithmetic of the
Numba CPU functions of :mod:`pyfock.XC.kinetic` (the same enhancement factors, cutoffs and
guards), for the GPU grid kernels of the embedding modules
(:mod:`pyfock.Integrals.eval_xc_emb_cupy`), and :func:`kedf_compute_cupy`, the array interface
on CuPy arrays.

The functionals are given as the tables of :func:`pyfock.XC.kinetic.kedf_tables` (``forms (n,)``,
``params (n, 8)``) and coefficients ``coefs (n,)``; :func:`kedf_sum` is the coefficient-weighted
sum at one point, the device counterpart of :func:`pyfock.XC.kinetic.eval_kedf`.
"""
import math

import numpy as np
from numba import cuda
from numba.cuda import libdevice

from .kinetic import (C_TF, S_PREF, X2S, K_FACTOR_C, CBRT2_5, RHO_MIN, SIGMA_MIN, resolve_kedf, kedf_tables)

try:
    import cupy as cp
except Exception:                       # pragma: no cover - CPU-only install
    cp = None

__all__ = ['kedf_enhancement', 'kedf_point', 'kedf_sum', 'kedf_compute_cupy', 'KEDFTables']


@cuda.jit(device=True, cache=True)
def kedf_enhancement(form, par, s):
    """Enhancement factor ``F(s)`` and ``dF/ds`` (see :func:`pyfock.XC.kinetic.kedf_enhancement`)."""
    s2 = s * s
    if form == 0:      # Thomas-Fermi
        return 1.0, 0.0
    if form == 1:      # gamma + lambda * 5/3 s^2
        return par[0] + par[1] * (5.0 / 3.0) * s2, par[1] * (10.0 / 3.0) * s
    if form == 2:      # PBE form
        kappa = par[0]
        mu = par[1]
        den = 1.0 + mu * s2 / kappa
        return 1.0 + kappa - kappa / den, 2.0 * mu * s / (den * den)
    if form == 3:      # PW91 form
        a = par[0]
        b = par[1]
        c = par[2]
        d = par[3]
        f = par[4]
        alpha = par[5]
        expo = par[6]
        ex = math.exp(-alpha * s2)
        ash = math.asinh(b * s)
        if expo == 4.0:
            spow = s2 * s2
            dspow = 4.0 * s2 * s
        else:
            spow = s ** expo
            dspow = expo * s ** (expo - 1.0)
        num = (c + d * ex) * s2 - f * spow
        den = 1.0 + s * a * ash + f * spow
        dnum = 2.0 * (c + d * ex) * s - 2.0 * alpha * d * ex * s * s2 - f * dspow
        dden = a * ash + a * b * s / math.sqrt(1.0 + b * b * s2) + f * dspow
        return 1.0 + num / den, (dnum * den - num * dden) / (den * den)
    if form == 4:      # B88 form in x
        x = s / X2S
        ash = math.asinh(x)
        den = 1.0 + par[1] * x * ash
        dden = par[1] * (ash + x / math.sqrt(1.0 + x * x))
        F = 1.0 + par[0] * x * x / den
        dF = par[0] * (2.0 * x * den - x * x * dden) / (den * den)
        return F, dF / X2S
    if form == 5:      # Thakkar
        x = s / X2S
        ash = math.asinh(x)
        den = 1.0 + par[1] * x * ash
        dden = par[1] * (ash + x / math.sqrt(1.0 + x * x))
        den2 = 1.0 + CBRT2_5 * x
        F = 1.0 + par[0] * x * x / den - par[2] * x / den2
        dF = par[0] * (2.0 * x * den - x * x * dden) / (den * den) - par[2] / (den2 * den2)
        return F, dF / X2S
    if form == 6:      # Ou-Yang and Levy 1
        x = s / X2S
        return 1.0 + (x * x / 72.0 + par[0] * x) / K_FACTOR_C, (x / 36.0 + par[0]) / (K_FACTOR_C * X2S)
    if form == 7:      # Ou-Yang and Levy 2
        x = s / X2S
        den2 = 1.0 + CBRT2_5 * x
        return (1.0 + (x * x / 72.0 + par[0] * x / den2) / K_FACTOR_C,
                (x / 36.0 + par[0] / (den2 * den2)) / (K_FACTOR_C * X2S))
    if form == 8:      # Ernzerhof
        num = 135.0 + 28.0 * s2 + 5.0 * s2 * s2
        den = 135.0 + 3.0 * s2
        return num / den, ((56.0 * s + 20.0 * s * s2) * den - num * 6.0 * s) / (den * den)
    if form == 9:      # Perdew 1992
        num = 1.0 + 88.3960 * s2 + 16.3683 * s2 * s2
        den = 1.0 + 88.2108 * s2
        return num / den, ((176.792 * s + 65.4732 * s * s2) * den - num * 176.4216 * s) / (den * den)
    if form == 10:     # PW86 form
        p = 1.0 + par[0] * s2 + par[1] * s2 * s2 + par[2] * s2 * s2 * s2
        dp = 2.0 * par[0] * s + 4.0 * par[1] * s * s2 + 6.0 * par[2] * s * s2 * s2
        F = p ** (1.0 / 15.0)
        return F, F * dp / (15.0 * p)
    if form == 11:     # Pearson
        s6 = s2 * s2 * s2
        den = 1.0 + s6
        return 1.0 + (5.0 / 27.0) * s2 / den, (5.0 / 27.0) * (2.0 * s * den - s2 * 6.0 * s * s2 * s2) / (den * den)
    if form == 12:     # LKT
        a = par[0]
        t = a * s
        if t > 200.0:
            sech = 0.0
        else:
            sech = 1.0 / math.cosh(t)
        return sech + (5.0 / 3.0) * s2, -a * sech * math.tanh(t) + (10.0 / 3.0) * s
    if form == 13:     # PG1
        ex = math.exp(-par[0] * s2)
        return ex + (5.0 / 3.0) * s2, -2.0 * par[0] * s * ex + (10.0 / 3.0) * s
    # form 14: PBE-N
    a = par[0]
    den = 1.0 + a * s2
    y = s2 / den
    dy = 2.0 * s / (den * den)
    return (1.0 + par[1] * y + par[2] * y * y + par[3] * y * y * y,
            (par[1] + 2.0 * par[2] * y + 3.0 * par[3] * y * y) * dy)


@cuda.jit(device=True, cache=True)
def kedf_point(form, par, rho, sigma):
    """Energy per particle, ``vrho`` and ``vsigma`` of one functional at one point
    (see :func:`pyfock.XC.kinetic.kedf_point`)."""
    if rho <= RHO_MIN:
        return 0.0, 0.0, 0.0
    r13 = libdevice.cbrt(rho)
    r23 = r13 * r13
    if form == 0:
        e = C_TF * r23
        return e, (5.0 / 3.0) * e, 0.0
    if sigma < SIGMA_MIN:
        sigma = SIGMA_MIN
    s = S_PREF * math.sqrt(sigma) / (rho * r13)
    F, dF = kedf_enhancement(form, par, s)
    e = C_TF * r23 * F
    vrho = C_TF * r23 * ((5.0 / 3.0) * F - (4.0 / 3.0) * s * dF)
    vsigma = C_TF * rho * r23 * dF * s / (2.0 * sigma)
    return e, vrho, vsigma


@cuda.jit(device=True, cache=True)
def kedf_sum(forms, params, coefs, rho, sigma):
    """Coefficient-weighted sum of the functionals of the tables at one point: ``(e, vrho, vsigma)``
    (zero at densities at or below ``RHO_MIN``), as :func:`pyfock.XC.kinetic.eval_kedf`."""
    e = 0.0
    vr = 0.0
    vs = 0.0
    if rho > RHO_MIN:
        for f in range(forms.shape[0]):
            a, b, d = kedf_point(forms[f], params[f], rho, sigma)
            c = coefs[f]
            e += c * a
            vr += c * b
            vs += c * d
    return e, vr, vs


@cuda.jit(cache=True)
def _kedf_kernel(forms, params, coefs, rho, sigma, e, vrho, vsigma):
    i = cuda.grid(1)
    if i < rho.shape[0]:
        a, b, d = kedf_sum(forms, params, coefs, rho[i], sigma[i])
        e[i] = a
        vrho[i] = b
        vsigma[i] = d


class KEDFTables:
    """The tables of a list of kinetic-energy functionals on the device (``forms``, ``params``,
    ``coefs`` as CuPy arrays and their Numba views ``nb``); ``n`` is the number of functionals (0:
    no kinetic functional; the device arrays then hold one unused row)."""

    def __init__(self, forms, params, coefs, n):
        self.n = int(n)
        self.forms = cp.asarray(np.ascontiguousarray(forms, dtype=np.int64))
        self.params = cp.asarray(np.ascontiguousarray(params, dtype=np.float64))
        self.coefs = cp.asarray(np.ascontiguousarray(coefs, dtype=np.float64))
        if self.n == 0:
            self.coefs[:] = 0.0
        self.nb = (cuda.as_cuda_array(self.forms, sync=False), cuda.as_cuda_array(self.params, sync=False),
                   cuda.as_cuda_array(self.coefs, sync=False))


def kedf_compute_cupy(kedf, rho, sigma=None):
    """
    Kinetic-energy functional(s) on CuPy arrays, the GPU counterpart of
    :func:`pyfock.XC.kinetic.kedf_compute`: ``(e, vrho, vsigma)`` (CuPy float64).
    """
    if cp is None:
        raise RuntimeError('CuPy is required for kedf_compute_cupy.')
    fids = resolve_kedf(kedf)
    forms, params = kedf_tables(fids)
    tab = KEDFTables(forms, params, np.ones(len(fids)), len(fids))
    rho = cp.ascontiguousarray(cp.asarray(rho, dtype=cp.float64).ravel())
    sigma = cp.zeros_like(rho) if sigma is None else cp.ascontiguousarray(cp.asarray(sigma, dtype=cp.float64).ravel())
    e = cp.empty_like(rho)
    vrho = cp.empty_like(rho)
    vsigma = cp.empty_like(rho)
    n = rho.shape[0]
    if n:
        stream = cuda.external_stream(cp.cuda.get_current_stream().ptr)
        v = lambda a: cuda.as_cuda_array(a, sync=False)  # noqa: E731
        _kedf_kernel[(n + 127) // 128, 128, stream](*tab.nb, v(rho), v(sigma), v(e), v(vrho), v(vsigma))
    return e, vrho, vsigma
