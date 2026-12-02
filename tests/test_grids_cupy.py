"""Hardware tests of the GPU generation of the native ('treutler') XC grids.

The CPU build of ``pyfock.Grids`` is the oracle: for every option of the scheme the GPU must give the
same points, in the same box order, with the same atom indices and with weights that agree to the last
bits. The pieces (atomic-grid assembly, Becke partitioning, box grouping) are checked on their own too,
and so is the fallback to the CPU when the GPU cannot be used.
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

from pyfock import Grids, Mol
from pyfock import Grids_cupy as GC

GridsMod = sys.modules['pyfock.Grids']

from tests.conftest import H2O_XYZ, ROOT  # noqa: E402

SNCL4_XYZ = ROOT / 'benchmarks_tests' / 'SnCl4.xyz'
DECANE_XYZ = ROOT / 'benchmarks_tests' / 'Decane_C10H22.xyz'

# The Becke cutoff profile saturates: `0.5 * (1 - g)` with `g` within an ulp of 1 turns the ulp the FMA
# contraction of NVVM costs into a large relative change of an utterly negligible weight. Absolute
# agreement is therefore the meaningful check, and the sum of the weights has to be reproduced exactly.
WEIGHT_ATOL = 1e-11


def _molecule(xyz):
    return Mol(coordfile=str(xyz))


def _assert_same_grid(cpu, gpu):
    assert gpu.use_gpu and not cpu.use_gpu
    assert np.array_equal(cpu.coords, gpu.coords)
    assert np.array_equal(cpu.atom_idx, gpu.atom_idx)
    assert cpu.is_sorted == gpu.is_sorted
    assert cpu.element_points == gpu.element_points
    np.testing.assert_allclose(gpu.weights, cpu.weights, atol=WEIGHT_ATOL, rtol=0)
    assert abs(gpu.weights.sum() - cpu.weights.sum()) <= 1e-12 * abs(cpu.weights.sum())


@pytest.mark.parametrize('xyz, level', [(H2O_XYZ, 1), (H2O_XYZ, 3), (H2O_XYZ, 5),
                                        (SNCL4_XYZ, 3), (DECANE_XYZ, 3)])
def test_gpu_grid_matches_the_cpu_grid(xyz, level):
    mol = _molecule(xyz)
    _assert_same_grid(Grids(mol, level=level, ncores=2, verbose=False),
                      Grids(mol, level=level, ncores=2, verbose=False, use_gpu=True))


@pytest.mark.parametrize('kwargs', [
    {'pruning': None},
    {'size_adjustment': 'becke'},
    {'size_adjustment': None},
    {'sort': False},
    {'points_per_element': {'O': (60, 194), 1: (40, 110)}},
])
def test_gpu_grid_matches_the_cpu_grid_for_every_option(kwargs):
    mol = _molecule(H2O_XYZ)
    _assert_same_grid(Grids(mol, level=3, ncores=2, verbose=False, **kwargs),
                      Grids(mol, level=3, ncores=2, verbose=False, use_gpu=True, **kwargs))


def test_the_two_grids_integrate_the_same():
    """The FMA-level weight differences must not move a quadrature: the volume of the fuzzy cells and
    Gaussians sitting on the nuclei (where a density lives) come out the same on both grids."""
    mol = _molecule(DECANE_XYZ)
    cpu = Grids(mol, level=3, ncores=2, verbose=False)
    gpu = Grids(mol, level=3, ncores=2, verbose=False, use_gpu=True)
    assert abs(gpu.weights.sum() - cpu.weights.sum()) <= 1e-13 * abs(cpu.weights.sum())
    atm_coords = np.asarray(mol.coordsBohrs).reshape(-1, 3)
    for alpha in (1.0, 20.0):   # a diffuse and a sharp integrand, each integrating to the atom count
        f = np.zeros(cpu.size)
        for centre in atm_coords:
            f += (alpha / np.pi) ** 1.5 * np.exp(-alpha * ((cpu.coords - centre) ** 2).sum(axis=1))
        reference = float(cpu.weights @ f)
        assert abs(reference - mol.natoms) < 1e-3          # the grid does integrate the Gaussians
        assert abs(float(gpu.weights @ f) - reference) <= 1e-13 * abs(reference)


def test_gpu_grid_matches_the_cpu_grid_with_ghost_atoms():
    mol = Mol(atoms=[['O', 0., 0., 0.], ['H', 0., 0., 1.8], ['Ghost-O', 0., 1.5, 1.0]])
    cpu = Grids(mol, level=2, ncores=2, verbose=False)
    gpu = Grids(mol, level=2, ncores=2, verbose=False, use_gpu=True)
    # the ghost oxygen is gridded as an oxygen (Grids.grid_charges), on both back ends
    assert cpu.element_points == {'O': (60, 302), 'H': (40, 194)}
    assert cpu.charges.tolist() == gpu.charges.tolist() == [8, 1, 8]
    _assert_same_grid(cpu, gpu)


def test_grid_pruning_mask_matches_the_cpu():
    """The density pruning of ``DFT.scf`` must keep exactly the same points on both back ends."""
    from pyfock import Basis, DFT
    mol = _molecule(DECANE_XYZ)
    basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
    grids = Grids(mol, level=3, ncores=2, verbose=False)
    cpu = DFT(mol, basis, xc=[101, 130], ncores=2, use_gpu=False)
    gpu = DFT(mol, basis, xc=[101, 130], ncores=2, use_gpu=True)
    with contextlib.redirect_stdout(io.StringIO()):
        dmat = cpu.guess_dmat(mol, basis)
    mask_cpu = cpu.grid_pruning_mask(grids, basis, dmat)
    mask_gpu = gpu.grid_pruning_mask(grids, basis, dmat)
    assert mask_cpu.dtype == mask_gpu.dtype == np.dtype(bool)
    assert 0 < int((~mask_cpu).sum()) < grids.size      # the pruning does drop points, but not all
    assert np.array_equal(mask_cpu, mask_gpu)
    # the block size only decides which basis functions are screened away per block
    assert np.array_equal(gpu.grid_pruning_mask(grids, basis, dmat, blocksize=10000), mask_gpu)


def test_atomic_grid_assembly_and_box_grouping_match_the_host():
    mol = _molecule(DECANE_XYZ)
    atm_coords = np.ascontiguousarray(np.asarray(mol.coordsBohrs, dtype=np.float64).reshape(-1, 3))
    charges = np.asarray(mol.Zcharges, dtype=np.int64)
    overrides = {6: (40, 110)}
    coords, vol, atom_idx = GC.atomic_grids_cupy(atm_coords, charges, level=2, overrides=overrides)
    ref_coords, ref_vol, ref_atom_idx = [], [], []
    for ia, z in enumerate(charges):
        n_rad, n_ang = overrides.get(int(z), (None, None))
        c, v = GridsMod.single_atom_grid(int(z), level=2, n_rad=n_rad, n_ang=n_ang)
        ref_coords.append(c + atm_coords[ia])
        ref_vol.append(v)
        ref_atom_idx.append(np.full(v.shape[0], ia, dtype=np.int64))
    assert np.array_equal(cp.asnumpy(coords), np.vstack(ref_coords))
    assert np.array_equal(cp.asnumpy(vol), np.hstack(ref_vol))
    assert np.array_equal(cp.asnumpy(atom_idx), np.hstack(ref_atom_idx))
    # the box grouping is the same permutation, ties included (a stable sort on both sides)
    assert np.array_equal(cp.asnumpy(GC.box_grouping_order_cupy(atm_coords, coords)),
                          GridsMod.box_grouping_order(atm_coords, cp.asnumpy(coords)))


def test_partition_weights_match_the_cpu_kernel_for_every_atom_count_variant():
    rng = np.random.default_rng(11)
    for natm in (1, 2, 33, 130):
        atm_coords = rng.normal(scale=4.0, size=(natm, 3))
        charges = rng.integers(1, 18, natm).astype(np.int64)
        coords = rng.normal(scale=6.0, size=(5000, 3))
        atom_idx = rng.integers(0, natm, 5000).astype(np.int64)
        for scheme in ('treutler', None):
            a_table = GridsMod.size_adjustment_table(charges, scheme)
            ref = GridsMod.becke_partition_weights(coords, atom_idx, atm_coords, a_table)
            got = cp.asnumpy(GC.becke_partition_weights_cupy(coords, atom_idx, atm_coords, a_table))
            np.testing.assert_allclose(got, ref, atol=1e-12, rtol=0)
        # device arrays are accepted as well
        got = GC.becke_partition_weights_cupy(cp.asarray(coords), cp.asarray(atom_idx), atm_coords)
        np.testing.assert_allclose(cp.asnumpy(got),
                                   GridsMod.becke_partition_weights(coords, atom_idx, atm_coords),
                                   atol=1e-12, rtol=0)
    # an empty grid and a single atom need no kernel at all
    assert GC.becke_partition_weights_cupy(np.zeros((0, 3)), np.zeros(0, dtype=np.int64),
                                           np.zeros((4, 3))).shape == (0,)
    assert float(GC.becke_partition_weights_cupy(np.zeros((3, 3)), np.zeros(3, dtype=np.int64),
                                                 np.zeros((1, 3))).sum()) == 3.0


@pytest.mark.parametrize('disable', ['atoms', 'cupy'])
def test_an_unusable_gpu_falls_back_to_the_cpu(monkeypatch, capsys, disable):
    mol = _molecule(H2O_XYZ)
    options = {}
    if disable == 'atoms':   # more atoms than the all-pairs kernels are compiled for (the screened ones have no limit)
        monkeypatch.setattr(GC, '_MAX_ATOMS_VARIANTS', GC._MAX_ATOMS_VARIANTS[:0])
        monkeypatch.setattr(GC, 'MAX_GPU_ATOMS', 2)
        options['partition_screening'] = False
    else:                    # CuPy not installed
        monkeypatch.setattr(GC, 'cp', None)
    grids = Grids(mol, level=1, ncores=2, verbose=False, use_gpu=True, **options)
    assert not grids.use_gpu
    assert 'could not be built on the GPU' in capsys.readouterr().out
    reference = Grids(mol, level=1, ncores=2, verbose=False, **options)
    assert np.array_equal(grids.coords, reference.coords)
    assert np.array_equal(grids.weights, reference.weights)
    assert grids.element_points == reference.element_points


def test_use_gpu_is_ignored_by_the_numgrid_scheme(capsys):
    mol = _molecule(H2O_XYZ)
    grids = Grids(mol, level=3, ncores=2, verbose=False, scheme='numgrid', use_gpu=True)
    assert not grids.use_gpu
    assert 'only available' in capsys.readouterr().out
    assert 'CPU' in Grids(mol, level=1, ncores=2, verbose=False).describe()
    assert 'GPU' in Grids(mol, level=1, ncores=2, verbose=False, use_gpu=True).describe()


# ---------------------------------------------------------------------------------------------------------------
# Screened partitioning on the GPU
# ---------------------------------------------------------------------------------------------------------------
def _atomic_points(mol, level=3):
    atm_coords = np.ascontiguousarray(np.asarray(mol.coordsBohrs, dtype=np.float64).reshape(-1, 3))
    charges = GridsMod.grid_charges(mol)
    coords, vol, atom_idx = GC.atomic_grids_cupy(atm_coords, charges, level=level)
    return atm_coords, charges, coords, atom_idx


@pytest.mark.parametrize('xyz', [DECANE_XYZ, SNCL4_XYZ])
def test_screened_gpu_partition_matches_the_all_pairs_gpu_kernel(xyz):
    """The screened kernel drops only cell functions that cannot move a factor by more than its tolerance
    (1e-15), so it agrees with the all-pairs kernel of the same device to rounding."""
    atm_coords, charges, coords, atom_idx = _atomic_points(_molecule(xyz))
    for scheme in ('treutler', None):
        a_table = GridsMod.size_adjustment_table(charges, scheme)
        screened = cp.asnumpy(GC.becke_partition_weights_cupy(coords, atom_idx, atm_coords, a_table,
                                                              screening_min_atoms=0))
        all_pairs = cp.asnumpy(GC.becke_partition_weights_cupy(coords, atom_idx, atm_coords, a_table, screening=False))
        assert np.abs(screened - all_pairs).max() <= 5e-15
        assert abs(screened.sum() - all_pairs.sum()) <= 1e-14 * all_pairs.sum()


def test_screened_gpu_partition_without_stored_distances_is_the_same(monkeypatch):
    """Beyond MAX_GPU_ATOMS the distances of a point to the atoms are recomputed rather than kept in per-thread
    memory; the arithmetic is the same, and so are the factors."""
    atm_coords, charges, coords, atom_idx = _atomic_points(_molecule(DECANE_XYZ), level=2)
    a_table = GridsMod.size_adjustment_table(charges, 'treutler')
    stored = cp.asnumpy(GC.becke_partition_weights_cupy(coords, atom_idx, atm_coords, a_table, screening_min_atoms=0))
    monkeypatch.setattr(GC, '_select_screened_kernel', lambda natm: GC._SCREENED_ONFLY)
    recomputed = cp.asnumpy(GC.becke_partition_weights_cupy(coords, atom_idx, atm_coords, a_table,
                                                            screening_min_atoms=0))
    assert np.abs(recomputed - stored).max() <= 1e-15


def test_screened_gpu_partition_beyond_the_largest_stored_variant():
    """A water box of 2100 atoms (more than MAX_GPU_ATOMS) is partitioned on the GPU, at points sampled around
    its atoms, with the factors of the CPU kernel."""
    assert 2100 > GC.MAX_GPU_ATOMS
    o = np.array([0.0, 0.0, 0.2214])
    h = np.array([[0.0, 1.4305, -0.8857], [0.0, -1.4305, -0.8857]])
    sites = np.array([[i, j, k] for i in range(9) for j in range(9) for k in range(9)], dtype=np.float64)[:700] * 5.9
    atm_coords = np.vstack([np.vstack([s + o, s + h[0], s + h[1]]) for s in sites])
    charges = np.tile(np.array([8, 1, 1], dtype=np.int64), 700)
    rng = np.random.default_rng(5)
    atom_idx = rng.integers(0, atm_coords.shape[0], 20000).astype(np.int64)
    coords = atm_coords[atom_idx] + rng.normal(scale=1.2, size=(20000, 3))
    a_table = GridsMod.size_adjustment_table(charges, 'treutler')
    ref = GridsMod.becke_partition_weights(coords, atom_idx, atm_coords, a_table)
    got = cp.asnumpy(GC.becke_partition_weights_cupy(coords, atom_idx, atm_coords, a_table))
    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=0)
    assert 0.0 < ref.min() and ref.max() <= 1.0
    # and the complete grid build takes such a molecule on the GPU
    mol = Mol(atoms=[[('O', 'H', 'H')[i % 3]] + list(atm_coords[i] / 1.8897259886) for i in range(300)])
    grids_gpu = Grids(mol, level=0, ncores=2, verbose=False, use_gpu=True)
    grids_cpu = Grids(mol, level=0, ncores=2, verbose=False)
    _assert_same_grid(grids_cpu, grids_gpu)


# Partitioning among the atoms within a radius (partition_radius)
# ---------------------------------------------------------------------------------------------------------------
def test_local_gpu_partition_matches_the_cpu_kernel():
    """The GPU kernel of the local partitioning gives the factors of the CPU kernel, for radii that hold a few
    atoms, many atoms and the whole molecule, and the grid built with it is the grid of the CPU."""
    mol = _molecule(DECANE_XYZ)
    atm_coords, charges, coords, atom_idx = _atomic_points(mol, level=2)
    coords_host = cp.asnumpy(coords)
    idx_host = cp.asnumpy(atom_idx)
    for radius in (5.0, 11.0, 400.0):
        for scheme in ('treutler', None):
            ref = GridsMod.becke_partition_weights_local(coords_host, idx_host, atm_coords, charges, radius,
                                                         size_adjustment=scheme)
            got = cp.asnumpy(GC.becke_partition_weights_local_cupy(coords, atom_idx, atm_coords, charges, radius,
                                                                   size_adjustment=scheme))
            np.testing.assert_allclose(got, ref, atol=1e-12, rtol=0)
    cpu = Grids(mol, level=2, ncores=2, verbose=False, partition_radius=10.0)
    with contextlib.redirect_stdout(io.StringIO()):
        gpu = Grids(mol, level=2, ncores=2, verbose=False, use_gpu=True, partition_radius=10.0)
    _assert_same_grid(cpu, gpu)
    exact = Grids(mol, level=2, ncores=2, verbose=False)
    assert np.abs(cpu.weights - exact.weights).max() > 0.0


def test_local_gpu_partition_with_more_atoms_than_the_kernels_hold():
    """More atoms within the radius of a point than the largest kernel variant has room for: an error that
    names the radius (the grid object then falls back to the CPU)."""
    rng = np.random.default_rng(2)
    natm = GC.MAX_LOCAL_ATOMS + 200
    atm_coords = rng.uniform(0.0, 30.0, size=(natm, 3))
    charges = np.ones(natm, dtype=np.int64)
    coords = atm_coords[:50] + 0.3
    atom_idx = np.arange(50, dtype=np.int64)
    with pytest.raises(GC.GridsGPUError, match='partition_radius'):
        GC.becke_partition_weights_local_cupy(coords, atom_idx, atm_coords, charges, 200.0)
