"""
Nonlocal correlation (VV10, rVV10) in the Kohn-Sham matrix and the nuclear gradient.

The kernel (:mod:`pyfock.XC.nonlocal_correlation`) couples every point of the grid with every other one, but once the
density and its gradient are known, the energy per electron and the two functional derivatives enter the matrix and
the gradient exactly as those of a semilocal GGA. The term is therefore evaluated with the two passes of
:func:`~pyfock.Integrals.eval_xc_3` around the double sum: density, kernel, matrix.

The double sum grows with the square of the number of grid points, and the integrand is much smoother than that of the
semilocal functionals, so the term has a grid of its own (``DFT.nlc_grids_level``).

Even so it can be the most expensive part of an SCF. Its iterations therefore evaluate it on a much coarser grid, and add
the small difference between the two grids to first order in the change of the density since the last evaluation on
the full grid (:class:`CoarseGridSCF`).
"""
import numpy as np

from ..XC.nonlocal_correlation import nonlocal_correlation
from .eval_xc_3 import build_xc_plan, eval_xc_3
from .eval_xc_grad_3 import eval_xc_grad_3

__all__ = ['CoarseGridSCF', 'NonlocalCorrelation']


class CoarseGridSCF:
    """
    ``energy_and_potential`` of a derived class along an SCF, with few evaluations on the full grid.

    ``coarse`` is the same term on a coarser grid. With the energies ``E`` and potentials ``V`` of the density matrix
    ``P0`` on the full grid and ``Ec``, ``Vc`` on the coarse one,

        E(P) = Ec(P) + [E - Ec](P0) + tr{[V - Vc](P0) (P - P0)} + O(|P - P0|^2) .

    The second-order term contains only the difference of the two grids. The largest ratio ``|D - D0| / |P - P0|`` of
    the difference ``D = V - Vc`` between two consecutive evaluations estimates it as ``|P - P0|^2`` times half this
    ratio (an upper bound for a constant response, whatever the direction of the change). The full grid is used again
    when the estimate exceeds the tolerance. All Kohn-Sham matrices of the SCF then belong to nearly the same
    functional, as the extrapolation of DIIS requires; a potential that is simply kept for some iterations does not
    fulfil this.
    """

    FAR = 1e-3
    """While the energy of the SCF still changes by more than this (Ha), the last difference is always good enough."""

    coarse = None
    _last = None
    _response = 0.0
    evaluations = 0

    def scf_energy_and_potential(self, dmat, energy_change, tolerance):
        """
        ``(E, V)`` for the density matrix of an SCF iteration.

        Parameters
        ----------
        dmat : ndarray            density matrix in the Cartesian AO basis
        energy_change : float     change of the total energy in the previous iteration (infinite in the first ones)
        tolerance : float         largest estimated error of the energy from the grid correction (Ha)
        """
        if self.coarse is None:
            self.evaluations += 1
            return self.energy_and_potential(dmat)
        Ec, Vc = self.coarse.energy_and_potential(dmat)
        if self._last is not None:
            P0, E0, D0 = self._last
            step = dmat - P0
            step2 = float((step * step).sum())
            if energy_change > self.FAR or (self._response and 0.5 * self._response * step2 < tolerance):
                return Ec + E0 + float((step * D0).sum()), Vc + D0
        E, V = self.energy_and_potential(dmat)
        self.evaluations += 1
        D = V - Vc
        if self._last is not None and step2 > 0:
            self._response = max(self._response, (float(((D - D0) ** 2).sum()) / step2) ** 0.5)
        self._last = (dmat.copy(), float(E - Ec), D)
        return E, V

    def forget(self):
        """Release the matrices of the last evaluation; the next SCF starts with a new one."""
        self._last = None
        self._response = 0.0


class NonlocalCorrelation(CoarseGridSCF):
    """
    The nonlocal correlation of a functional on a grid.

    Parameters
    ----------
    basis : Basis
    coords, weights : ndarray      grid (Bohr)
    kernel : {'vv10', 'rvv10'}
    b, C : float                   parameters (:func:`pyfock.XC.get_nonlocal_correlation`)
    ncores : int
    coarse : NonlocalCorrelation, optional      the same term on a coarser grid (:class:`CoarseGridSCF`)
    """

    def __init__(self, basis, coords, weights, kernel, b, C, ncores=1, coarse=None):
        self.basis = basis
        self.coarse = coarse
        self.kernel = kernel
        self.b = float(b)
        self.C = float(C)
        self.ncores = int(ncores)
        self.plan = build_xc_plan(basis, coords, weights, ncores=self.ncores)

    def _functional(self, rho, sigma):
        # the points of the plan are in the order of its leaves, which are compact
        return nonlocal_correlation(self.plan.coords, self.plan.weights, rho, sigma, self.b, self.C, self.kernel)

    def energy_and_potential(self, dmat):
        """``(E, V)`` for a density matrix in the Cartesian AO basis."""
        return eval_xc_3(self.basis, dmat, self.plan.weights, self.plan.coords, ncores=self.ncores, plan=self.plan,
                         print_nelec=False, grid_functional=self._functional)

    def gradient(self, dmat):
        """``dexc_dbf`` of :func:`~pyfock.Integrals.eval_xc_grad_3` (fixed grid)."""
        return np.asarray(eval_xc_grad_3(self.basis, dmat, self.plan.weights, self.plan.coords, ncores=self.ncores,
                                         plan=self.plan, grid_functional=self._functional))
