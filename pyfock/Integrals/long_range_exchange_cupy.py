"""
Long-range exchange of the range-separated hybrids on the GPU: the device counterpart of
:mod:`~pyfock.Integrals.long_range_exchange` (see there for the method). The auxiliary functions are selected on the
CPU; the three-center integrals of ``erf(omega r) / r``, their rows and every contraction stay on the device.
"""
import numpy as np

try:
    import cupy as cp
except ImportError:  # pragma: no cover - CPU-only install
    cp = None

from .df_algo11_exchange import _cart2sph_tables
from .df_algo11_exchange_cupy import (build_exchange_cupy, exchange_gradient_cupy, exchange_metric_weights_cupy,
                                      occupied_fit_blocks_cupy)
from .df_algo11_helpers_cupy import build_plan_cupy
from .df_algo12_grad import build_grad_plan
from .long_range_exchange import FIT_CUTOFF, THRESHOLD_FACTOR, select_fit_functions
from .rys_2c2e_grad_contract_cupy import rys_2c2e_grad_contract_cupy

__all__ = ['build_long_range_exchange_cupy', 'long_range_exchange_gradient_cupy']


def _host(array):
    return cp.asnumpy(array) if isinstance(array, cp.ndarray) else np.asarray(array)


def build_long_range_exchange_cupy(basis, auxbasis, sqrt_ints4c2e_diag, omega, threshold, strict_schwarz=False, sao=False,
                                   cutoff=FIT_CUTOFF, orthonormalize=True, cp_stream=None):
    """
    The three-center rows of ``erf(omega r) / r`` on the device for
    :func:`~pyfock.Integrals.df_algo11_exchange_cupy.K_from_exchange_cupy`; the arguments are those of
    :func:`~pyfock.Integrals.long_range_exchange.build_long_range_exchange`. Returns a
    :class:`~pyfock.Integrals.df_algo11_exchange_cupy.DFAlgo11ExchangeGPU` with the attribute ``fit``.
    """
    fit = select_fit_functions(auxbasis, omega, sao, cutoff)
    plan = build_plan_cupy(basis, auxbasis, sqrt_ints4c2e_diag, fit.sqrt_diagonal, THRESHOLD_FACTOR * float(threshold),
                           strict_schwarz, sao=sao, max_memory_gb=None, cp_stream=cp_stream, omega=omega)
    return build_exchange_cupy(plan, basis, auxbasis, None, sao=sao, release_plan_values=True, cp_stream=cp_stream,
                               orthonormalize=orthonormalize, fit=fit)


def long_range_exchange_gradient_cupy(basis, auxbasis, sqrt_ints4c2e_diag, omega, factor, scale, threshold,
                                      strict_schwarz=False, sao=False, cutoff=FIT_CUTOFF, threshold_grad=1e-11,
                                      cp_stream=None):
    """
    GPU counterpart of :func:`~pyfock.Integrals.long_range_exchange.long_range_exchange_gradient`; ``factor`` can be a
    list of the factors of the two spin density matrices. Returns a NumPy ``(natoms, 3)`` array.
    """
    factors = list(factor) if isinstance(factor, (list, tuple)) else [factor]
    exchange = build_long_range_exchange_cupy(basis, auxbasis, sqrt_ints4c2e_diag, omega, threshold, strict_schwarz, sao,
                                              cutoff, orthonormalize=False, cp_stream=cp_stream)
    fit = exchange.fit
    plan = build_grad_plan(basis, auxbasis, _host(sqrt_ints4c2e_diag), fit.sqrt_diagonal,
                           THRESHOLD_FACTOR * float(threshold), strict_schwarz, sao=sao, far_field=False)
    with exchange.stream:
        Ys = []
        W = 0.0
        for f in factors:
            selected = occupied_fit_blocks_cupy(exchange, f)
            # over all fit functions, zero for those that were not selected
            Y = cp.zeros((fit.naux,) + selected.shape[1:], dtype=cp.float64)
            Y[cp.asarray(fit.functions)] = selected
            del selected
            W = W + exchange_metric_weights_cupy(Y)
            Ys.append(Y)
            del Y
        exchange.B = None
        if sao:
            from ..Basis_cupy import sph2cart_dmat_cupy
            W = sph2cart_dmat_cupy(W, auxbasis)
        tables = _cart2sph_tables(auxbasis)[:4] if sao else None
        grad = exchange_gradient_cupy(exchange, basis, auxbasis, plan, factors if len(factors) > 1 else factors[0],
                                      Ys if len(Ys) > 1 else Ys[0], scale=-0.5 * scale, fit_tables=tables,
                                      threshold_grad=threshold_grad, omega=omega)
        del Ys
        return grad + rys_2c2e_grad_contract_cupy(auxbasis, weights=0.25 * scale * W, cp_stream=exchange.stream, omega=omega)
