"""
Long-range exchange of the range-separated hybrids by density fitting: the exchange matrix of the attenuated Coulomb
operator ``erf(omega r) / r``.

The range-separated hybrids (CAM-B3LYP, omega-B97X, omega-B97M-V, ...) contain the exact exchange of

    a / r + b erf(omega r) / r ,

i.e. ``a K + b K^LR``, with ``K`` of the full Coulomb operator (:mod:`~pyfock.Integrals.df_algo11_exchange`) and

    K^LR_ij = sum_kl D_kl (ik|erf(omega r)/r|jl) .

``K^LR`` is fitted in the norm of its own operator, which makes the error of the fitted integrals quadratic in the
error of the fitted densities, as for the Coulomb operator:

    (ik|jl)^LR = sum_PQ (ik|P)^LR [V^LR]^-1_PQ (Q|jl)^LR ,   V^LR_PQ = (P|erf(omega r)/r|Q) .

A small fit basis
-----------------
``erf(omega r) / r`` is a smooth function without the Coulomb singularity: its Fourier transform,
``4 pi exp(-k^2 / 4 omega^2) / k^2``, has no components of wavelengths much shorter than ``1 / omega`` (2 to 5 Bohr).
The tight auxiliary functions, which are there to resolve the core and the shape of the valence shells, are therefore
seen by this operator through their lowest multipole moments only, and most of the auxiliary basis is redundant:
``V^LR`` is numerically singular. A pivoted Cholesky decomposition of ``V^LR``,

    V^LR = L L^T ,   stopped when the largest remaining diagonal element falls below ``cutoff``,

selects the auxiliary functions that are left, a fraction of the basis. The remaining diagonal elements are the squared
norms ``||P - sum_S c_S S||^2`` of what the selected functions miss of the others, so the error of the fitted integrals
is of the order of ``cutoff``, and the metric of the selected functions is well conditioned
(``L_kk^2 >= cutoff``). Only the three-center integrals of the shells with a selected function are evaluated, only the
selected functions are stored, and the exchange matrix is built from ``nfit`` instead of ``naux`` functions.

N. H. F. Beebe and J. Linderberg, Int. J. Quantum Chem. 12, 683 (1977);
F. Aquilante, R. Lindh and T. B. Pedersen, J. Chem. Phys. 127, 114107 (2007) (selection by Cholesky decomposition);
the integrals: :mod:`pyfock.Integrals.rys_attenuation`.
"""
import numba
import numpy as np
from numba import njit, prange
from scipy.linalg.lapack import dpstrf

from .coulomb_metric_sparse import _shell_pair_block
from .df_algo10_helpers import MAX_RYS_ROOTS, aux_shell_arrays, pack_basis_arrays
from .df_algo11_exchange import _cart2sph_tables, build_exchange, gradient_rows, occupied_fit_blocks
from .df_algo11_helpers import _bf_coef_table, build_plan
from .df_algo12_grad import build_grad_plan, grad_contract_rows
from .parallel_helpers import fetch_increment
from .rys_2c2e_grad_contract import rys_2c2e_grad_contract

__all__ = ['FIT_CUTOFF', 'LongRangeFit', 'attenuated_metric', 'select_fit_functions', 'build_long_range_exchange',
           'long_range_exchange_gradient']

FIT_CUTOFF = 1e-8
"""Largest squared norm (in the attenuated metric) of the part of an auxiliary function that the selected functions
do not represent. The selection depends on the geometry: with 1e-7 the energy of a water molecule still has steps of
about 3e-8 Hartree along a displacement, with 1e-8 they are below 1e-9."""

THRESHOLD_FACTOR = 1e-2
"""The three-center integrals of the attenuated operator are screened with this factor times the threshold of the
Coulomb integrals: the inverse metric of the selected functions amplifies their errors by up to ``cutoff^(-1/2)``."""


@njit(parallel=True, cache=True, fastmath=True, error_model='numpy', nogil=True, boundscheck=False)
def _metric_blocks(counter, nthreads, coords, lmn, nprim, expnts, coef, off, nbf, lsh, omega2, V):
    nsh = off.shape[0]
    lmax = 0
    for K in range(nsh):
        lmax = max(lmax, lsh[K])
    nc = (lmax + 1) * (lmax + 2) // 2
    for tid in prange(nthreads):
        roots = np.zeros(MAX_RYS_ROOTS)
        weights = np.zeros(MAX_RYS_ROOTS)
        gx = np.zeros((lmax + 1, lmax + 1))
        gy = np.zeros((lmax + 1, lmax + 1))
        gz = np.zeros((lmax + 1, lmax + 1))
        tmp = np.zeros((nc, nc))
        blk = np.zeros((nc, nc))
        while True:
            w = fetch_increment(counter)
            if w >= nsh:
                break
            K = nsh - 1 - w                      # the longest rows of the triangle first
            for L in range(K + 1):
                _shell_pair_block(K, L, coords, lmn, nprim, expnts, coef, off, nbf, lsh, roots, weights,
                                  gx, gy, gz, tmp, blk, omega2)
                for ia in range(nbf[K]):
                    for ic in range(nbf[L]):
                        V[off[K] + ia, off[L] + ic] = blk[ia, ic]
                        V[off[L] + ic, off[K] + ia] = blk[ia, ic]


def attenuated_metric(auxbasis, omega):
    """``(P|erf(omega r) / r|Q)`` over the Cartesian auxiliary functions (``omega = 0``: the Coulomb metric)."""
    packed = pack_basis_arrays(auxbasis)
    coords, _, lmn, nprim, _, _, expnts = packed
    off, nbf, lsh = aux_shell_arrays(auxbasis)
    V = np.empty((auxbasis.bfs_nao, auxbasis.bfs_nao))
    _metric_blocks(np.zeros(1, dtype=np.int64), int(numba.get_num_threads()), coords, lmn, nprim, expnts,
                   _bf_coef_table(auxbasis, packed), off, nbf, lsh, float(omega) ** 2, V)
    return V


class LongRangeFit:
    """
    The auxiliary functions selected for the fit of the attenuated integrals.

    Attributes
    ----------
    omega : float
    functions : (nfit,) int64      the selected functions (index in the fit space), in the order of selection
    L : (nfit, nfit) ndarray       lower Cholesky factor of their metric
    shells : (nshells_aux,) bool   auxiliary shells with a selected function
    shell_columns : (nshells_aux,) int64   first column of every selected shell among the ``ncolumns`` functions of
        the selected shells
    columns : (nfit,) int64        columns of the selected functions
    sqrt_diagonal : (naux_cartesian,) ndarray   square roots of the diagonal of the metric over the Cartesian functions
        (Schwarz bounds), zero for the other shells
    """

    @property
    def nfit(self):
        return int(self.functions.shape[0])


def select_fit_functions(auxbasis, omega, sao=False, cutoff=FIT_CUTOFF):
    """Select the auxiliary functions of the long-range fit by a pivoted Cholesky decomposition of their metric."""
    V = attenuated_metric(auxbasis, omega)
    if sao:
        diagonal = auxbasis.spherical_projection_diagonal(V)
        V = auxbasis.cart2sph_operator_blockwise(V)
        _, _, shell_start, shell_size, naux = _cart2sph_tables(auxbasis)
    else:
        diagonal = np.diag(V).copy()
        shell_start, shell_size, _ = aux_shell_arrays(auxbasis)
        naux = V.shape[0]
    factor, pivots, rank, info = dpstrf(np.asfortranarray(V), lower=1, tol=float(cutoff), overwrite_a=1)
    if info < 0:
        raise RuntimeError('Pivoted Cholesky decomposition of the long-range metric failed (argument %d).' % -info)
    fit = LongRangeFit()
    fit.omega = float(omega)
    fit.functions = np.ascontiguousarray(pivots[:rank] - 1, dtype=np.int64)
    fit.L = np.tril(factor[:rank, :rank])
    shell_of = np.repeat(np.arange(shell_start.shape[0]), shell_size)
    fit.shells = np.zeros(shell_start.shape[0], dtype=np.bool_)
    fit.shells[shell_of[fit.functions]] = True
    width = np.where(fit.shells, shell_size, 0)
    fit.shell_columns = np.ascontiguousarray(np.cumsum(width) - width, dtype=np.int64)
    fit.ncolumns = int(width.sum())
    shell = shell_of[fit.functions]
    fit.columns = np.ascontiguousarray(fit.shell_columns[shell] + fit.functions - shell_start[shell], dtype=np.int64)
    fit.naux = int(naux)
    cart_off, cart_nbf, _ = aux_shell_arrays(auxbasis)
    fit.sqrt_diagonal = np.where(np.repeat(fit.shells, cart_nbf), np.sqrt(np.abs(diagonal)), 0.0)
    return fit


def build_long_range_exchange(basis, auxbasis, sqrt_ints4c2e_diag, omega, threshold, strict_schwarz=False, sao=False,
                              cutoff=FIT_CUTOFF, orthonormalize=True, store_partner_slabs=None):
    """
    The three-center rows of ``erf(omega r) / r`` for
    :func:`~pyfock.Integrals.df_algo11_exchange.K_from_exchange`.

    Parameters
    ----------
    basis, auxbasis : Basis
    sqrt_ints4c2e_diag : (nao, nao) ndarray
        ``sqrt((ij|ij))`` of the Coulomb operator, also an upper bound for the attenuated one.
    omega : float                  attenuation parameter (1/Bohr)
    threshold : float              Schwarz threshold of the Coulomb integrals
    strict_schwarz, sao : bool     as for the Coulomb integrals
    cutoff : float                 accuracy of the selection of the fit functions (module documentation)
    orthonormalize, store_partner_slabs : see :func:`~pyfock.Integrals.df_algo11_exchange.build_exchange`

    Returns
    -------
    DFAlgo11Exchange
        with the attribute ``fit`` (:class:`LongRangeFit`).
    """
    fit = select_fit_functions(auxbasis, omega, sao, cutoff)
    plan = build_plan(basis, auxbasis, sqrt_ints4c2e_diag, fit.sqrt_diagonal, THRESHOLD_FACTOR * float(threshold),
                      strict_schwarz, sao=sao, omega=omega)
    exchange = build_exchange(plan, basis, auxbasis, None, sao=sao, release_plan_values=True,
                              store_partner_slabs=store_partner_slabs, orthonormalize=orthonormalize, fit=fit)
    return exchange


def long_range_exchange_gradient(basis, auxbasis, sqrt_ints4c2e_diag, omega, factor, scale, threshold,
                                 strict_schwarz=False, sao=False, cutoff=FIT_CUTOFF, threshold_grad=1e-11, ncores=None):
    """
    Nuclear gradient of ``-scale/4 sum_ijkl D_ij D_kl (ik|erf(omega r)/r|jl)`` for ``D = factor @ factor.T``, fitted as
    in :func:`build_long_range_exchange` (same functions, same screening). With ``Y_P = F^T c^P F`` for the fitting
    coefficients ``c^P`` of the pair densities (:func:`~pyfock.Integrals.df_algo11_exchange.occupied_fit_blocks`) it is

        -scale/2 sum_ijP (F Y_P F^T)_ij d(ij|P)/dR + scale/4 sum_PQ <Y_P, Y_Q> d(P|Q)/dR

    over the selected functions. ``factor`` can be a list of the factors of the two spin density matrices, whose energies
    ``-scale/4 (ik|jl) D_s,ij D_s,kl`` are summed. Returns the ``(natoms, 3)`` gradient term.
    """
    factors = [np.ascontiguousarray(f, dtype=np.float64) for f in (factor if isinstance(factor, (list, tuple)) else [factor])]
    exchange = build_long_range_exchange(basis, auxbasis, sqrt_ints4c2e_diag, omega, threshold, strict_schwarz, sao,
                                         cutoff, orthonormalize=False)
    fit = exchange.fit
    Ys = [occupied_fit_blocks(exchange, f) for f in factors]
    W = np.zeros((fit.naux, fit.naux))
    W[np.ix_(fit.functions, fit.functions)] = sum(Y.reshape(fit.nfit, -1) @ Y.reshape(fit.nfit, -1).T for Y in Ys)
    if sao:
        W = auxbasis.sph2cart_dmat_blockwise(W)
    gradient_rows(exchange, factors, Ys, scale=-0.5 * scale)
    del Ys
    rows = _scatter_columns(exchange.B, fit.columns, fit.ncolumns)
    exchange.B = None
    row_of = np.full((exchange.nao, exchange.nao), -1, dtype=np.int64)
    row_of[exchange.row_mu, exchange.row_nu] = np.arange(exchange.nrows, dtype=np.int64)
    plan = build_grad_plan(basis, auxbasis, sqrt_ints4c2e_diag, fit.sqrt_diagonal, THRESHOLD_FACTOR * float(threshold),
                           strict_schwarz, sao=sao, far_field=False, ncores=ncores)
    grad = grad_contract_rows(plan, rows, row_of, fit_tables(auxbasis, fit, sao), threshold_grad=threshold_grad, omega=omega)
    return grad + rys_2c2e_grad_contract(auxbasis, weights=0.25 * scale * W, ncores=ncores, omega=omega)


def fit_tables(auxbasis, fit, sao):
    """The tables ``(c2s_flat, c2s_off, column_off, nfunctions)`` that map the columns of the selected shells onto
    their Cartesian functions (:func:`~pyfock.Integrals.df_algo12_grad.grad_contract_rows`); unit matrices for a
    Cartesian fit."""
    if sao:
        c2s_flat, c2s_off, _, nsph, _ = _cart2sph_tables(auxbasis)
        return c2s_flat, c2s_off, fit.shell_columns, nsph
    _, nbf, _ = aux_shell_arrays(auxbasis)
    size = nbf * nbf
    return (np.concatenate([np.eye(n).ravel() for n in nbf]), np.ascontiguousarray(np.cumsum(size) - size, dtype=np.int64),
            fit.shell_columns, nbf)


@njit(parallel=True, cache=True, nogil=True, boundscheck=False)
def _scatter_columns(B, columns, ncolumns):
    out = np.zeros((B.shape[0], ncolumns))
    for r in prange(B.shape[0]):
        for c in range(columns.shape[0]):
            out[r, columns[c]] = B[r, c]
    return out
