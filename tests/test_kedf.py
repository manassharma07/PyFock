"""
Kinetic-energy density functionals (:mod:`pyfock.XC.kinetic`).

* Closed forms: Thomas-Fermi and von Weizsaecker.
* ``vrho`` and ``vsigma`` of every functional against finite differences of its energy density.
* Every functional against LibXC (skipped when pylibxc is not installed).
* Name resolution and sums of functionals.
"""
from __future__ import annotations

import numpy as np
import pytest

from pyfock import XC
from pyfock.XC import kinetic


def _points(n=400, seed=1):
    rng = np.random.default_rng(seed)
    rho = 10.0 ** rng.uniform(-6.0, 2.0, n)
    s = np.concatenate([10.0 ** rng.uniform(-2.0, 1.2, n - n // 4), rng.uniform(0.05, 3.0, n // 4)])
    sigma = (s / kinetic.S_PREF * rho ** (4.0 / 3.0)) ** 2
    return rho, sigma


def test_thomas_fermi_and_weizsaecker_closed_forms():
    rho, sigma = _points()
    e, vrho, vsigma = kinetic.kedf_compute('TF', rho, sigma)
    assert np.allclose(e, kinetic.C_TF * rho ** (2.0 / 3.0), rtol=1e-13)
    assert np.allclose(vrho, 5.0 / 3.0 * kinetic.C_TF * rho ** (2.0 / 3.0), rtol=1e-13)
    assert np.all(vsigma == 0.0)
    e, vrho, vsigma = kinetic.kedf_compute('VW', rho, sigma)
    assert np.allclose(e * rho, sigma / (8.0 * rho), rtol=1e-12)
    assert np.allclose(vrho, -sigma / (8.0 * rho ** 2), rtol=1e-12)
    assert np.allclose(vsigma, 1.0 / (8.0 * rho), rtol=1e-12)


def test_zero_density_gives_zero():
    rho = np.array([0.0, 1e-16, -1e-12])
    sigma = np.array([0.0, 1e-30, 1e-20])
    for fid in sorted(kinetic.KEDF_IDS):
        for out in kinetic.kedf_compute(fid, rho, sigma):
            assert np.all(out == 0.0)


@pytest.mark.parametrize('fid', sorted(kinetic.KEDF_IDS))
def test_derivatives_against_finite_differences(fid):
    rho, sigma = _points(200, seed=fid)
    e, vrho, vsigma = kinetic.kedf_compute(fid, rho, sigma)

    def t(r, s):
        return kinetic.kedf_compute(fid, r, s)[0] * r

    h = 1e-5
    fd_rho = (t(rho * (1 + h), sigma) - t(rho * (1 - h), sigma)) / (2 * h * rho)
    assert np.allclose(vrho, fd_rho, rtol=2e-6, atol=1e-9 * np.abs(vrho).max())
    if kinetic.get_kedf_family(fid) == 2:
        fd_sigma = (t(rho, sigma * (1 + h)) - t(rho, sigma * (1 - h))) / (2 * h * sigma)
        assert np.allclose(vsigma, fd_sigma, rtol=2e-6, atol=1e-9 * np.abs(vsigma).max())


@pytest.mark.parametrize('fid', sorted(kinetic.KEDF_IDS))
def test_against_libxc(fid):
    pylibxc = pytest.importorskip('pylibxc')
    rho, sigma = _points(1500, seed=7)
    func = pylibxc.LibXCFunctional(int(fid), 'unpolarized')
    assert pylibxc.util.xc_functional_get_name(int(fid)).upper() == kinetic.get_kedf_name(fid)
    inp = {'rho': rho}
    if kinetic.get_kedf_family(fid) == 2:
        inp['sigma'] = sigma
    ref = func.compute(inp)
    e, vrho, vsigma = kinetic.kedf_compute(fid, rho, sigma)
    assert np.allclose(e, ref['zk'].ravel(), rtol=1e-9, atol=0.0)
    assert np.allclose(vrho, ref['vrho'].ravel(), rtol=1e-8, atol=1e-13)
    if 'vsigma' in ref:
        assert np.allclose(vsigma, ref['vsigma'].ravel(), rtol=1e-8, atol=1e-13)


def test_names_and_sums():
    assert kinetic.resolve_kedf('LC94') == [521]
    assert kinetic.resolve_kedf('pw91k') == [521]
    assert kinetic.resolve_kedf('GGA_K_LC94') == [521]
    assert kinetic.resolve_kedf(521) == [521]
    assert kinetic.resolve_kedf(['TF', 'VW']) == [50, 500]
    assert XC.get_kedf_id('TW02') == 189
    assert kinetic.kedf_family([50]) == 1 and kinetic.kedf_family([50, 500]) == 2
    with pytest.raises(KeyError):
        kinetic.resolve_kedf('not-a-functional')
    with pytest.raises(KeyError):
        kinetic.resolve_kedf(101)      # an exchange functional, not a kinetic one
    rho, sigma = _points(50)
    a = kinetic.kedf_compute(['TF', 'VW'], rho, sigma)
    b = kinetic.kedf_compute('TFVW', rho, sigma)
    for x, y in zip(a, b):
        assert np.allclose(x, y, rtol=1e-12, atol=1e-300)
    for fid in kinetic.KEDF_IDS:
        assert kinetic.get_kedf_citation(fid)
