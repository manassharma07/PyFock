"""
Hardware tests of :mod:`pyfock.Basis_cupy`, the blockwise transformations between the Cartesian and the
spherical functions on the device (the spherical projection of a matrix in place and its diagonal, operators
to the spherical functions and back), against the CPU methods of :class:`pyfock.Basis.Basis` and the dense
transformation matrices; and of the KS-DFT density fit in spherical functions on the GPU, which uses them,
against the CPU.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

cp = pytest.importorskip('cupy')
from numba import cuda

try:
    GPU_AVAILABLE = cuda.is_available() and cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    GPU_AVAILABLE = False
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not GPU_AVAILABLE, reason='CUDA device unavailable')]

from pyfock import Basis, DFT, Mol                                         # noqa: E402
from pyfock import Basis_cupy as BC                                        # noqa: E402

WATER = [["O", 0.0, 0.0, 0.117], ["H", 0.0, 0.757, -0.467], ["H", 0.0, -0.757, -0.467]]
THREE_WATERS = [[s, x + 4.0 * k, y, z + 0.3 * k] for k in range(3) for s, x, y, z in WATER]
CHUNKS = (4096, BC.MAX_CHUNK_BYTES)            # many chunks, and one per angular momentum


@pytest.fixture(scope='module')
def aux():
    # d, f and g shells
    mol = Mol(atoms=[list(a) for a in THREE_WATERS])
    return Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})


@pytest.mark.parametrize('chunk', CHUNKS)
def test_projection_in_place_matches_the_cpu(aux, chunk):
    A = np.random.default_rng(11).standard_normal((aux.bfs_nao, aux.bfs_nao))
    for rows, columns in ((True, True), (True, False), (False, True)):
        cpu = aux.spherical_projection_inplace(A.copy(), rows=rows, columns=columns)
        gpu = BC.spherical_projection_inplace_cupy(cp.asarray(A), aux, rows=rows, columns=columns,
                                                   max_chunk_bytes=chunk)
        assert float(cp.abs(gpu - cp.asarray(cpu)).max()) < 1e-13


def test_projected_diagonal_matches_the_cpu(aux):
    A = np.random.default_rng(12).standard_normal((aux.bfs_nao, aux.bfs_nao))
    d = cp.asnumpy(BC.spherical_projection_diagonal_cupy(cp.asarray(A), aux))
    assert np.abs(d - aux.spherical_projection_diagonal(A)).max() < 1e-13


@pytest.mark.parametrize('chunk', CHUNKS)
def test_operator_transforms_match_the_dense_matrices(aux, chunk):
    C = aux.cart2sph_basis()
    rng = np.random.default_rng(13)
    A = rng.standard_normal((C.shape[1], C.shape[1]))                  # need not be symmetric
    W = rng.standard_normal((C.shape[0], C.shape[0]))
    sph = cp.asnumpy(BC.cart2sph_operator_cupy(cp.asarray(A), aux, max_chunk_bytes=chunk))
    cart = cp.asnumpy(BC.sph2cart_dmat_cupy(cp.asarray(W), aux, max_chunk_bytes=chunk))
    assert np.abs(sph - C @ A @ C.T).max() < 1e-12
    assert np.abs(cart - C.T @ W @ C).max() < 1e-12
    S = A + A.T                                                        # the CPU routines (symmetric operators)
    assert np.abs(cp.asnumpy(BC.cart2sph_operator_cupy(cp.asarray(S), aux))
                  - aux.cart2sph_operator_blockwise(S)).max() < 1e-12
    S = W + W.T
    assert np.abs(cp.asnumpy(BC.sph2cart_dmat_cupy(cp.asarray(S), aux))
                  - aux.sph2cart_dmat_blockwise(S)).max() < 1e-12


def test_ks_dft_in_spherical_functions_matches_the_cpu():
    # the metric of the fit projected on the device (DF_algo=12, the default)
    energies = []
    for use_gpu in (True, False):
        mol = Mol(atoms=[list(a) for a in THREE_WATERS])
        basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
        aux = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})
        dft = DFT(mol, basis, aux, xc='PBE', conv_crit=1e-10, ncores=2, gridsLevel=3, use_gpu=use_gpu)
        dft.sao = True
        if use_gpu:
            dft.grids_options = {'use_gpu': False}         # the grid of the CPU run
        with contextlib.redirect_stdout(io.StringIO()):
            energy, _ = dft.scf()
        assert dft.converged
        energies.append(float(energy))
    assert abs(energies[0] - energies[1]) < 1e-9, energies
