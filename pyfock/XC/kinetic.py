"""
Kinetic-energy density functionals (KEDFs) for the non-additive kinetic term of
frozen-density embedding (:mod:`pyfock.FDE`) and subsystem DFT (:mod:`pyfock.sDFT`).

Every functional is an approximation ``T_s[rho] = int t(rho, sigma) dr`` to the
non-interacting kinetic energy as an explicit functional of the (spin-unpolarized)
density, written through an enhancement factor of the Thomas-Fermi functional,

    t(rho, sigma) = C_TF rho^(5/3) F(s),     s = |grad rho| / (2 (3 pi^2)^(1/3) rho^(4/3)),

with ``C_TF = 3/10 (3 pi^2)^(2/3)`` and ``sigma = |grad rho|^2``.  The functionals are
identified by their LibXC IDs and return the same quantities as the exchange-correlation
functionals of :mod:`pyfock.XC`: the energy per particle ``e = t / rho`` and the
derivatives ``vrho = dt/drho`` and ``vsigma = dt/dsigma`` (tested against LibXC in
``tests/test_kedf.py``).

Implemented (ID, name, enhancement factor; ``x = s / X2S`` is the spin-scaled reduced
gradient ``2^(1/3) |grad rho| / rho^(4/3)``):

==== ============== ==========================================================================
ID   name           F
==== ============== ==========================================================================
50   LDA_K_TF       1                                               (Thomas-Fermi)
52   GGA_K_TFVW     1 + 5/3 s^2                                     (TF + von Weizsaecker)
500  GGA_K_VW       5/3 s^2                                         (von Weizsaecker)
501  GGA_K_GE2      1 + 1/9 * 5/3 s^2                               (second-order gradient expansion)
502  GGA_K_GOLDEN   1 + 13/45 * 5/3 s^2
503  GGA_K_YT65     1 + 1/5 * 5/3 s^2
504  GGA_K_BALTIN   1 + 5/9 * 5/3 s^2
505  GGA_K_LIEB     1 + 0.185909191 * 5/3 s^2
185  GGA_K_APBE     1 + kappa - kappa / (1 + mu s^2 / kappa)        (PBE form)
55   GGA_K_REVAPBE  PBE form
187  GGA_K_TW1      PBE form
188  GGA_K_TW2      PBE form
189  GGA_K_TW3      PBE form                                        (TW02)
190  GGA_K_TW4      PBE form
616  GGA_K_PBE2     PBE form
595  GGA_K_PBE3     1 + C1 y + C2 y^2,  y = s^2 / (1 + a s^2)
596  GGA_K_PBE4     1 + C1 y + C2 y^2 + C3 y^3
521  GGA_K_LC94     PW91 form (the 'PW91k' functional of the embedding literature)
522  GGA_K_LLP      1 + b x^2 / (1 + c x asinh(x))                  (B88 form)
514  GGA_K_FR_B88   B88 form
523  GGA_K_THAKKAR  1 + 0.0055 x^2 / (1 + 0.0253 x asinh(x)) - 0.072 x / (1 + 2^(5/3) x)
512  GGA_K_OL1      1 + (x^2 / 72 + c x) / K
513  GGA_K_OL2      1 + (x^2 / 72 + c x / (1 + 2^(5/3) x)) / K
515  GGA_K_FR_PW86  (1 + a s^2 + b s^4 + c s^6)^(1/15)
517  GGA_K_PERDEW   (1 + 88.396 s^2 + 16.3683 s^4) / (1 + 88.2108 s^2)
520  GGA_K_ERNZERHOF (135 + 28 s^2 + 5 s^4) / (135 + 3 s^2)
511  GGA_K_PEARSON  1 + 5/27 s^2 / (1 + s^6)
613  GGA_K_LKT      1 / cosh(a s) + 5/3 s^2
219  GGA_K_PG1      exp(-mu s^2) + 5/3 s^2
==== ============== ==========================================================================

The scalar kernels are Numba functions, so that the grid kernels of the embedding modules
evaluate them point by point inside their parallel regions (:func:`eval_kedf`);
:func:`kedf_compute` is the array interface.
"""
import math

import numpy as np
from numba import njit

__all__ = ['KEDF_IDS', 'kedf_compute', 'eval_kedf', 'resolve_kedf', 'get_kedf_id', 'get_kedf_name',
           'get_kedf_family', 'get_kedf_citation', 'kedf_family', 'kedf_tables', 'kedf_enhancement']

# No fastmath: the guards for vanishing densities and gradients must see exact IEEE results.
_NB = dict(cache=True, nogil=True, error_model='numpy')

PI = math.pi
C_TF = 0.3 * (3.0 * PI * PI) ** (2.0 / 3.0)
"""Thomas-Fermi constant 3/10 (3 pi^2)^(2/3)."""
S_PREF = 1.0 / (2.0 * (3.0 * PI * PI) ** (1.0 / 3.0))
"""s = S_PREF |grad rho| / rho^(4/3)."""
X2S = 1.0 / (2.0 * (6.0 * PI * PI) ** (1.0 / 3.0))
"""s = X2S x with the spin-scaled reduced gradient x = 2^(1/3) |grad rho| / rho^(4/3)."""
K_FACTOR_C = 0.3 * (6.0 * PI * PI) ** (2.0 / 3.0)
"""Thomas-Fermi constant of one spin channel, 3/10 (6 pi^2)^(2/3)."""
CBRT2_5 = 2.0 ** (5.0 / 3.0)

RHO_MIN = 1.0e-15
"""Densities at or below this value give zero energy and potential."""
SIGMA_MIN = 1.0e-40
"""Lower bound applied to sigma before the reduced gradient is formed."""

# Forms of the enhancement factor
_TF, _TFVW, _PBE, _PW91, _B88, _THAKKAR, _OL1, _OL2, _E00, _P92, _PW86, _PEARSON, _LKT, _PG1, _PBEN = range(15)

# LibXC ID -> (name, family (1 LDA, 2 GGA), form, parameters, citation)
_KEDF = {
    50: ('LDA_K_TF', 1, _TF, (),
         'L. H. Thomas, Math. Proc. Cambridge Philos. Soc. 23, 542 (1927); E. Fermi, Rend. Accad. Naz. Lincei 6, 602 (1927).'),
    52: ('GGA_K_TFVW', 2, _TFVW, (1.0, 1.0),
         'C. F. von Weizsaecker, Z. Phys. 96, 431 (1935).'),
    500: ('GGA_K_VW', 2, _TFVW, (0.0, 1.0),
          'C. F. von Weizsaecker, Z. Phys. 96, 431 (1935).'),
    501: ('GGA_K_GE2', 2, _TFVW, (1.0, 1.0 / 9.0),
          'A. S. Kompaneets and E. S. Pavlovskii, Sov. Phys. JETP 4, 328 (1957); '
          'D. A. Kirzhnits, Sov. Phys. JETP 5, 64 (1957).'),
    502: ('GGA_K_GOLDEN', 2, _TFVW, (1.0, 13.0 / 45.0),
          'S. Golden, Phys. Rev. 105, 604 (1957).'),
    503: ('GGA_K_YT65', 2, _TFVW, (1.0, 1.0 / 5.0),
          'K. Yonei and Y. Tomishima, J. Phys. Soc. Jpn. 20, 1051 (1965).'),
    504: ('GGA_K_BALTIN', 2, _TFVW, (1.0, 5.0 / 9.0),
          'R. Baltin, Z. Naturforsch. A 27, 1176 (1972).'),
    505: ('GGA_K_LIEB', 2, _TFVW, (1.0, 0.185909191),
          'E. H. Lieb, Rev. Mod. Phys. 53, 603 (1981).'),
    185: ('GGA_K_APBE', 2, _PBE, (0.8040, 0.23889),
          'L. A. Constantin, E. Fabiano, S. Laricchia, and F. Della Sala, Phys. Rev. Lett. 106, 186406 (2011).'),
    55: ('GGA_K_REVAPBE', 2, _PBE, (1.245, 0.23889),
         'L. A. Constantin, E. Fabiano, S. Laricchia, and F. Della Sala, Phys. Rev. Lett. 106, 186406 (2011).'),
    187: ('GGA_K_TW1', 2, _PBE, (0.8209, 0.2335),
          'F. Tran and T. A. Wesolowski, Int. J. Quantum Chem. 89, 441 (2002).'),
    188: ('GGA_K_TW2', 2, _PBE, (0.6774, 0.2371),
          'F. Tran and T. A. Wesolowski, Int. J. Quantum Chem. 89, 441 (2002).'),
    189: ('GGA_K_TW3', 2, _PBE, (0.8438, 0.2319),
          'F. Tran and T. A. Wesolowski, Int. J. Quantum Chem. 89, 441 (2002).'),
    190: ('GGA_K_TW4', 2, _PBE, (0.8589, 0.2309),
          'F. Tran and T. A. Wesolowski, Int. J. Quantum Chem. 89, 441 (2002).'),
    616: ('GGA_K_PBE2', 2, _PBE, (2.0309 / 0.2942, 2.0309),
          'V. V. Karasiev, S. B. Trickey, and F. E. Harris, J. Comput.-Aided Mater. Des. 13, 111 (2006).'),
    595: ('GGA_K_PBE3', 2, _PBEN, (4.1355, -3.7425, 50.258, 0.0),
          'V. V. Karasiev, S. B. Trickey, and F. E. Harris, J. Comput.-Aided Mater. Des. 13, 111 (2006).'),
    596: ('GGA_K_PBE4', 2, _PBEN, (1.7107, -7.2333, 61.645, -93.683),
          'V. V. Karasiev, S. B. Trickey, and F. E. Harris, J. Comput.-Aided Mater. Des. 13, 111 (2006).'),
    521: ('GGA_K_LC94', 2, _PW91, (0.093907, 76.320, 0.26608, -0.0809615, 0.000057767, 100.0, 4.0),
          'A. Lembarki and H. Chermette, Phys. Rev. A 50, 5328 (1994).'),
    522: ('GGA_K_LLP', 2, _B88, (0.0044188, 0.0253),
          'H. Lee, C. Lee, and R. G. Parr, Phys. Rev. A 44, 768 (1991).'),
    514: ('GGA_K_FR_B88', 2, _B88, (0.004596, 0.02774),
          'P. Fuentealba and O. Reyes, Chem. Phys. Lett. 232, 31 (1995).'),
    523: ('GGA_K_THAKKAR', 2, _THAKKAR, (0.0055, 0.0253, 0.072),
          'A. J. Thakkar, Phys. Rev. A 46, 6920 (1992).'),
    512: ('GGA_K_OL1', 2, _OL1, (0.00677 * 2.0 ** (1.0 / 3.0),),
          'H. Ou-Yang and M. Levy, Int. J. Quantum Chem. 40, 379 (1991).'),
    513: ('GGA_K_OL2', 2, _OL2, (0.0887 * 2.0 ** (1.0 / 3.0),),
          'H. Ou-Yang and M. Levy, Int. J. Quantum Chem. 40, 379 (1991).'),
    515: ('GGA_K_FR_PW86', 2, _PW86, (2.208, 9.27, 0.2),
          'P. Fuentealba and O. Reyes, Chem. Phys. Lett. 232, 31 (1995).'),
    517: ('GGA_K_PERDEW', 2, _P92, (),
          'J. P. Perdew, Phys. Lett. A 165, 79 (1992).'),
    520: ('GGA_K_ERNZERHOF', 2, _E00, (),
          'M. Ernzerhof, J. Mol. Struct.: THEOCHEM 501-502, 59 (2000).'),
    511: ('GGA_K_PEARSON', 2, _PEARSON, (),
          'D. J. Lacks and R. G. Gordon, J. Chem. Phys. 100, 4446 (1994); E. W. Pearson and R. G. Gordon, '
          'J. Chem. Phys. 82, 881 (1985).'),
    613: ('GGA_K_LKT', 2, _LKT, (1.3,),
          'K. Luo, V. V. Karasiev, and S. B. Trickey, Phys. Rev. B 98, 041111(R) (2018).'),
    219: ('GGA_K_PG1', 2, _PG1, (1.0,),
          'L. A. Constantin, E. Fabiano, and F. Della Sala, J. Phys. Chem. Lett. 9, 4385 (2018).'),
}

KEDF_IDS = frozenset(_KEDF)
"""LibXC IDs of the implemented kinetic-energy functionals."""

_NAME_TO_ID = {name: fid for fid, (name, _, _, _, _) in _KEDF.items()}
_ALIASES = {
    'TF': 50, 'THOMAS-FERMI': 50, 'THOMASFERMI': 50,
    'VW': 500, 'WEIZSAECKER': 500,
    'TFVW': 52, 'TFW': 52,
    'GE2': 501, 'TF9W': 501, 'TFW9': 501,
    'LC94': 521, 'PW91K': 521,
    'LLP': 522, 'LLP91': 522,
    'THAKKAR': 523, 'THAKKAR92': 523, 'T92': 523,
    'APBEK': 185, 'APBE': 185,
    'REVAPBEK': 55, 'REVAPBE': 55,
    'TW02': 189, 'TW1': 187, 'TW2': 188, 'TW3': 189, 'TW4': 190,
    'PBE2': 616, 'PBE3': 595, 'PBE4': 596,
    'OL1': 512, 'OL2': 513,
    'PW86K': 515, 'FR_PW86': 515,
    'B88K': 514, 'FR_B88': 514,
    'P92': 517, 'PERDEW92': 517,
    'E00': 520, 'ERNZERHOF': 520,
    'PEARSON': 511,
    'LKT': 613, 'PG1': 219,
    'GOLDEN': 502, 'YT65': 503, 'TF5W': 503, 'BALTIN': 504, 'LIEB': 505,
}


def get_kedf_id(name):
    """LibXC ID of a kinetic-energy functional given by name (``'LC94'``, ``'GGA_K_LC94'``, ``'TF'``, ...)."""
    key = str(name).strip().upper()
    if key in _ALIASES:
        return _ALIASES[key]
    if key in _NAME_TO_ID:
        return _NAME_TO_ID[key]
    raise KeyError(f"Unknown kinetic-energy functional '{name}'. Known names: "
                   f"{sorted(_ALIASES)} and the LibXC names {sorted(_NAME_TO_ID)}.")


def resolve_kedf(kedf):
    """
    Turn a kinetic-energy functional specification into a list of LibXC IDs.

    ``kedf`` may be a name (``'LC94'``), a LibXC ID (``521``), or a list of names and IDs,
    which are summed (``['TF', 'VW']`` is the same as ``'TFVW'``).
    """
    if isinstance(kedf, (str, int, np.integer)):
        kedf = [kedf]
    ids = []
    for item in kedf:
        fid = get_kedf_id(item) if isinstance(item, str) else int(item)
        if fid not in _KEDF:
            raise KeyError(f'The kinetic-energy functional with the LibXC ID {fid} is not implemented. '
                           f'Implemented IDs: {sorted(_KEDF)}.')
        ids.append(fid)
    if not ids:
        raise ValueError('At least one kinetic-energy functional is needed.')
    return ids


def get_kedf_name(fid):
    """LibXC name of the kinetic-energy functional ``fid``."""
    return _KEDF[int(fid)][0]


def get_kedf_family(fid):
    """1 (LDA) or 2 (GGA)."""
    return _KEDF[int(fid)][1]


def kedf_family(fids):
    """Highest family (1 LDA, 2 GGA) among the functionals ``fids``."""
    return max(get_kedf_family(fid) for fid in fids)


def get_kedf_citation(fid):
    """Literature reference of the kinetic-energy functional ``fid``."""
    return _KEDF[int(fid)][4]


_NPAR = 8


def kedf_tables(fids):
    """
    The functionals ``fids`` packed for the Numba kernels: ``forms (n,)`` and ``params (n, 8)``.
    """
    fids = [int(f) for f in fids]
    forms = np.zeros(len(fids), dtype=np.int64)
    params = np.zeros((len(fids), _NPAR), dtype=np.float64)
    for i, fid in enumerate(fids):
        _, _, form, par, _ = _KEDF[fid]
        forms[i] = form
        params[i, :len(par)] = par
    return forms, params


@njit(**_NB)
def kedf_enhancement(form, par, s):
    """Enhancement factor ``F(s)`` of the form ``form`` with the parameters ``par`` and its derivative ``dF/ds``."""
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


@njit(**_NB)
def kedf_point(form, par, rho, sigma):
    """Energy per particle, ``vrho`` and ``vsigma`` of one functional at one point."""
    if rho <= RHO_MIN:
        return 0.0, 0.0, 0.0
    r13 = np.cbrt(rho)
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


@njit(**_NB)
def eval_kedf(forms, params, coefs, rho, sigma, e, vrho, vsigma):
    """
    Energy per particle and derivatives of the coefficient-weighted sum of kinetic-energy
    functionals at the points ``rho``/``sigma`` (the arrays ``e``, ``vrho`` and ``vsigma`` are
    overwritten).  ``forms`` and ``params`` come from :func:`kedf_tables`.
    """
    n = rho.shape[0]
    for i in range(n):
        e[i] = 0.0
        vrho[i] = 0.0
        vsigma[i] = 0.0
    for f in range(forms.shape[0]):
        form = forms[f]
        par = params[f]
        c = coefs[f]
        for i in range(n):
            if rho[i] > RHO_MIN:
                a, b, d = kedf_point(form, par, rho[i], sigma[i])
                e[i] += c * a
                vrho[i] += c * b
                vsigma[i] += c * d


def kedf_compute(kedf, rho, sigma=None):
    """
    Kinetic-energy functional(s) on arrays, the counterpart of :func:`pyfock.XC.func_compute`.

    Parameters
    ----------
    kedf : str, int or list
        Functional specification as understood by :func:`resolve_kedf`.
    rho : ndarray
        Density.
    sigma : ndarray, optional
        ``|grad rho|^2`` (needed by the gradient-dependent functionals; zero when omitted).

    Returns
    -------
    e, vrho, vsigma : ndarray
        Kinetic energy per particle and the derivatives of the kinetic energy density with
        respect to the density and to sigma.
    """
    fids = resolve_kedf(kedf)
    forms, params = kedf_tables(fids)
    rho = np.ascontiguousarray(rho, dtype=np.float64).ravel()
    if sigma is None:
        sigma = np.zeros_like(rho)
    sigma = np.ascontiguousarray(sigma, dtype=np.float64).ravel()
    e = np.empty_like(rho)
    vrho = np.empty_like(rho)
    vsigma = np.empty_like(rho)
    eval_kedf(forms, params, np.ones(len(fids)), rho, sigma, e, vrho, vsigma)
    return e, vrho, vsigma
