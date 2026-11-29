"""Hardware tests of the GPU pieces around the density-fitting SCF that were made faster without changing
what they compute: the Cholesky solve of the fit metric, the screened density-based grid pruning, the
strict-Schwarz nuclear attraction matrix, the SANO guess with the overlap matrix on the device, and the
DIIS error-vector inner products.  Each is compared with its double-precision / host reference.
"""
import contextlib
import io
import sys

import numpy as np
import pytest

cp = pytest.importorskip('cupy')
from numba import cuda

try:
    GPU_AVAILABLE = cuda.is_available() and cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    GPU_AVAILABLE = False
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not GPU_AVAILABLE, reason='CUDA device unavailable')]

from pyfock import Basis, DFT, Grids, Guess, Integrals, Mol
from pyfock.DFT_Helper_Coulomb import metric_cholesky_cupy, metric_solve_cupy

WATERS = [[s, x + 3.1 * k, y + 0.4 * (k % 2), z] for k in range(4)
          for s, x, y, z in [['O', 0.0, 0.0, 0.117], ['H', 0.0, 0.757, -0.467], ['H', 0.0, -0.757, -0.467]]]


@pytest.fixture(scope='module')
def system():
    mol = Mol(atoms=WATERS)
    basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
    aux = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
    return mol, basis, aux


def test_metric_cholesky_solve_matches_the_dense_solve(system):
    _, _, aux = system
    metric = Integrals.rys_2c2e_symm_cupy(aux)
    rhs = cp.asarray(np.cos(np.arange(aux.bfs_nao) * 0.37))
    U = metric_cholesky_cupy(metric)
    assert U is not None and U.flags.f_contiguous          # the layout cuBLAS trsm reads: no copy
    x = metric_solve_cupy(U, rhs)
    ref = cp.linalg.solve(metric, rhs)
    # The metric is ill-conditioned (solution entries ~1e4 for an O(1) right-hand side), so the two
    # backward-stable solves agree to the conditioning limit, and the Cholesky residual is as small as
    # the LU solve's own.
    assert float(cp.abs(x - ref).max() / cp.abs(ref).max()) < 1e-8
    residual = float(cp.linalg.norm(metric @ x - rhs) / cp.linalg.norm(rhs))
    residual_lu = float(cp.linalg.norm(metric @ ref - rhs) / cp.linalg.norm(rhs))
    assert residual < max(10 * residual_lu, 1e-12)
    # not positive definite: no factor, the caller falls back to the LU solve
    assert metric_cholesky_cupy(-metric) is None


def test_screened_pruning_mask_equals_the_double_precision_mask(system, monkeypatch):
    """The single-precision screen (used where single precision is much faster) and the plain
    double-precision blocks (used elsewhere) keep exactly the same points, whatever this GPU is."""
    dft_module = sys.modules['pyfock.DFT']     # (pyfock.DFT is the class)
    mol, basis, aux = system
    with contextlib.redirect_stdout(io.StringIO()):
        dft = DFT(mol, basis, aux, xc=[101, 130], gridsLevel=3, use_gpu=True, ncores=2)
        grids = Grids(mol, level=3, ncores=2, use_gpu=True)
        dmat, _ = Guess.sano_dmat(mol, basis)
    monkeypatch.setattr(dft_module, '_single_precision_pays_off', lambda: True)
    screened = dft.grid_pruning_mask(grids, basis, dmat)
    monkeypatch.setattr(dft_module, '_single_precision_pays_off', lambda: False)
    reference = dft.grid_pruning_mask(grids, basis, dmat)
    assert 0 < reference.sum() < reference.size
    np.testing.assert_array_equal(screened, reference)


def test_inner_product_of_matrices():
    from pyfock.DFT import _inner_product_cupy
    rng = np.random.default_rng(5)
    a = rng.standard_normal((300, 300))
    b = rng.standard_normal((300, 300))
    expected = float(np.sum(a * b))
    for x, y in ((a, b), (np.asfortranarray(a), np.asfortranarray(b))):
        got = _inner_product_cupy(cp.asarray(x), cp.asarray(y))
        assert abs(got - expected) < 1e-10 * abs(expected) + 1e-12


def test_strict_schwarz_nuclear_attraction_matches_the_cpu(system):
    mol, basis, _ = system
    sqrt4 = np.sqrt(np.abs(Integrals.schwarz_helpers.eri_4c2e_diag(basis)))
    V_gpu = cp.asnumpy(Integrals.nuc_mat_symm_cupy(basis, mol, None, None, cp.asarray(sqrt4)))
    V_cpu = Integrals.nuc_mat_symm(basis, mol, None, sqrt4)
    np.testing.assert_allclose(V_gpu, V_cpu, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(V_gpu, V_gpu.T)


def test_sano_guess_with_the_overlap_on_the_gpu(system):
    mol, basis, _ = system
    S = Integrals.overlap_mat_symm(basis)
    D_cpu, info_cpu = Guess.sano_dmat(mol, basis, S=S)
    D_gpu, info_gpu = Guess.sano_dmat(mol, basis, S=cp.asarray(S))
    assert isinstance(D_gpu, np.ndarray)
    np.testing.assert_allclose(D_gpu, D_cpu, atol=1e-11, rtol=0)
    assert abs(info_gpu['nelectrons_guess'] - info_cpu['nelectrons_guess']) < 1e-9
    assert abs(info_gpu['nelectrons_projected'] - info_cpu['nelectrons_projected']) < 1e-9


def test_diis_inner_products_equal_the_trace_form(system):
    mol, basis, aux = system
    with contextlib.redirect_stdout(io.StringIO()):
        dft = DFT(mol, basis, aux, xc=[101, 130], use_gpu=True, ncores=2)
    rng = np.random.default_rng(3)
    n = 40
    S = cp.asarray(np.eye(n) + 0.01 * rng.standard_normal((n, n)))
    S = 0.5 * (S + S.T)
    dft.KSmats, dft.errVecs, dft.diisSpace = [], [], 6
    for _ in range(4):
        F = cp.asarray(rng.standard_normal((n, n)))
        F = 0.5 * (F + F.T)
        D = cp.asarray(rng.standard_normal((n, n)))
        D = 0.5 * (D + D.T)
        out = dft.DIIS_cupy(S, D, F)
    E = dft.errVecs
    nKS = len(E)
    B = np.zeros((nKS + 1, nKS + 1))
    B[-1, :] = B[:, -1] = -1.0
    B[-1, -1] = 0.0
    for i in range(nKS):
        for j in range(nKS):
            B[i, j] = float(cp.trace(E[i].T @ E[j]))
    rhs = np.zeros(nKS + 1)
    rhs[-1] = -1.0
    w = np.linalg.solve(B, rhs)
    expected = sum(w[i] * dft.KSmats[i] for i in range(nKS))
    assert float(cp.abs(out - expected).max()) < 1e-10
