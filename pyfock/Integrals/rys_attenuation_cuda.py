"""Rys quadrature for the long-range Coulomb operator ``erf(omega r) / r`` in the CUDA kernels.

The device counterpart of :mod:`~pyfock.Integrals.rys_attenuation` (see there for the method). A kernel evaluates the
quadrature at ``theta X`` and then maps the nodes and weights with :func:`attenuate`::

    theta = attenuation_theta(rho, omega2)
    Roots(n, theta * x, DATA_X, DATA_W, roots, weights)
    if omega2 > 0.0:
        attenuate(n, theta, roots, weights)

``omega2 = 0`` stands for the full Coulomb operator, so that one compiled kernel serves both.
"""
import math

from numba import cuda

__all__ = ['attenuation_theta', 'attenuate']


@cuda.jit(device=True, cache=True)
def attenuation_theta(rho, omega2):
    return omega2 / (omega2 + rho) if omega2 > 0.0 else 1.0


@cuda.jit(device=True, cache=True)
def attenuate(n, theta, roots, weights):
    s = math.sqrt(theta)
    for i in range(n):
        u = roots[i]
        roots[i] = theta * u / (1.0 + (1.0 - theta) * u)
        weights[i] *= s
