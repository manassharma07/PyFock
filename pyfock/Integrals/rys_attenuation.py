"""
Rys quadrature for the long-range (attenuated) Coulomb operator ``erf(omega r) / r`` of the range-separated hybrids.

With ``rho = p q / (p + q)`` the integrals of ``erf(omega r) / r`` over two Gaussian charge distributions of exponents
``p`` and ``q`` differ from those of ``1 / r`` only in the upper limit of the Rys integral, ``sqrt(theta)`` instead of 1,

    theta = omega^2 / (omega^2 + rho),

so that the substitution ``t = sqrt(theta) s`` gives the quadrature of the argument ``theta X`` with the squared
nodes ``t^2`` scaled by ``theta`` and the weights by ``sqrt(theta)``; the Boys functions become
``theta^(m + 1/2) F_m(theta X)``. Everything after the roots (recurrences, transfers, derivatives) is unchanged.

P. M. W. Gill and R. D. Adamson, Chem. Phys. Lett. 261, 105 (1996);
J. Heyd, G. E. Scuseria and M. Ernzerhof, J. Chem. Phys. 118, 8207 (2003).

The kernels take ``omega2 = omega^2``; ``omega2 = 0`` stands for the full Coulomb operator.
"""
import math

from numba import njit

from .rys_helpers import Roots

__all__ = ['attenuation_theta', 'roots_attenuated']


@njit(cache=True, fastmath=True, error_model='numpy', nogil=True, inline='always')
def attenuation_theta(rho, omega2):
    """``theta`` of the module documentation; 1 for the full Coulomb operator (``omega2 = 0``)."""
    return omega2 / (omega2 + rho) if omega2 > 0.0 else 1.0


@njit(cache=True, fastmath=True, error_model='numpy', nogil=True)
def roots_attenuated(n, x, theta, roots, weights):
    """Roots (in the variable ``t^2 / (1 - t^2)`` of :func:`~pyfock.Integrals.rys_helpers.Roots`) and weights of the
    ``n``-point quadrature for the attenuated operator."""
    if theta == 1.0:
        Roots(n, x, roots, weights)
        return
    Roots(n, theta * x, roots, weights)
    s = math.sqrt(theta)
    for i in range(n):
        u = roots[i]
        roots[i] = theta * u / (1.0 + (1.0 - theta) * u)
        weights[i] *= s
