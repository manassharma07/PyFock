"""
Nonlocal correlation (VV10, rVV10) in the Kohn-Sham matrix and the nuclear gradient on the GPU: the device counterpart
of :mod:`~pyfock.Integrals.nonlocal_correlation_matrix`, with the two passes of
:func:`~pyfock.Integrals.eval_xc_4_cupy` around the double sum of :mod:`pyfock.XC.nonlocal_correlation_cupy`.
"""
import numpy as np

try:
    import cupy as cp
except ImportError:  # pragma: no cover - CPU-only install
    cp = None

from ..XC.nonlocal_correlation_cupy import nonlocal_correlation_cupy
from .eval_xc_3 import build_xc_plan
from .eval_xc_4_cupy import eval_xc_4_cupy, gpu_plan_data
from .eval_xc_grad_4_cupy import eval_xc_grad_4_cupy
from .nonlocal_correlation_matrix import CoarseGridSCF

__all__ = ['NonlocalCorrelationGPU']


class NonlocalCorrelationGPU(CoarseGridSCF):
    """The arguments and methods of :class:`~pyfock.Integrals.nonlocal_correlation_matrix.NonlocalCorrelation`;
    ``cp_stream`` is the stream of the device work (default: the current one)."""

    def __init__(self, basis, coords, weights, kernel, b, C, ncores=1, coarse=None, cp_stream=None):
        if cp is None:
            raise RuntimeError('CuPy is required for NonlocalCorrelationGPU.')
        self.basis = basis
        self.coarse = coarse
        self.kernel = kernel
        self.b = float(b)
        self.C = float(C)
        self.ncores = int(ncores)
        self.stream = cp_stream
        coords, weights = (cp.asnumpy(a) if isinstance(a, cp.ndarray) else np.asarray(a) for a in (coords, weights))
        self.plan = build_xc_plan(basis, coords, weights, ncores=self.ncores)

    def _functional(self, rho, sigma):
        grid = gpu_plan_data(self.plan)
        return nonlocal_correlation_cupy(grid.coords, grid.weights, rho, sigma, self.b, self.C, self.kernel)

    def energy_and_potential(self, dmat):
        """``(E, V)`` for a density matrix in the Cartesian AO basis (NumPy or CuPy); ``V`` is a CuPy array."""
        return eval_xc_4_cupy(self.basis, dmat, self.plan.weights, self.plan.coords, plan=self.plan, print_nelec=False,
                              cp_stream=self.stream, grid_functional=self._functional)

    def gradient(self, dmat):
        """``dexc_dbf`` of :func:`~pyfock.Integrals.eval_xc_grad_4_cupy` (fixed grid), a NumPy array."""
        return eval_xc_grad_4_cupy(self.basis, dmat, self.plan.weights, self.plan.coords, plan=self.plan,
                                   cp_stream=self.stream, grid_functional=self._functional)
