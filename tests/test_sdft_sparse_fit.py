"""
Tests of the low-memory density fit of subsystem DFT (``sDFT.fit_solver = 'iterative'``):

* :mod:`pyfock.Integrals.coulomb_metric_sparse`: the Coulomb metric as a sparse near field plus exact
  multipoles, against the dense matrix (Cartesian and spherical auxiliary functions, with atom pairs in all
  three regimes: stored integrals, stored penetration corrections, multipoles alone);
* :mod:`pyfock.Integrals.coulomb_metric_solver`: the restricted-Schwarz preconditioner and the solver that
  keeps its search directions between right-hand sides, against a direct solution; the coarse space of the
  block charges against its dense definition;
* the three-center plan of DF_algo=12 with the matrices stored as the blocks of the groups
  (``blocks=True``) against the plan with matrices of the whole basis;
* ``Basis.spherical_complement_add_inplace``: the projected metric of spherical auxiliary functions made
  positive definite without changing the fit;
* complete sDFT runs: the iterative fit against the dense one (same energies), on the CPU and, when a CUDA
  device is available, on the GPU.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest
import scipy.linalg

from pyfock import Basis, Integrals, Mol, sDFT
from pyfock import Embedding_Helper as EH
from pyfock.Integrals import df_algo12_helpers as df12
from pyfock.Integrals.block_one_electron import block_one_electron
from pyfock.Integrals.coulomb_metric_sparse import SparseCoulombMetric
from pyfock.Integrals.coulomb_metric_solver import (ILL_CONDITIONED, ChargeDeflation, FitNotConverged, MetricSolver,
                                                    RestrictedSchwarz)

WATER = [["O", 0.0, 0.0, 0.117], ["H", 0.0, 0.757, -0.467], ["H", 0.0, -0.757, -0.467]]


def _chain(n, step=3.0, tilt=0.4):
    """``n`` water molecules along x, ``step`` Angstrom apart: neighbours overlap, the ends do not."""
    atoms = []
    for k in range(n):
        atoms += [[s, x + k * step, y + tilt * (k % 2), z - 0.3 * (k % 3)] for s, x, y, z in WATER]
    return atoms


def _quiet(call):
    with contextlib.redirect_stdout(io.StringIO()):
        return call()


def _aux(atoms, name="def2-universal-jfit"):
    mol = Mol(atoms=atoms)
    return mol, Basis(mol, {"all": Basis.load(mol=mol, basis_name=name)})


# ----------------------------------------------------------------------------------------------------------
# The metric as an operator
# ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sao", [True, False])
def test_sparse_metric_matches_the_dense_matrix(sao):
    mol, aux = _aux(_chain(5, step=4.5))
    V = Integrals.rys_2c2e_symm(aux)
    Vw = aux.cart2sph_operator_blockwise(V) if sao else V
    metric = SparseCoulombMetric(aux, sao=sao)
    assert metric.n == Vw.shape[0]
    # all three regimes are present: not everything stored, and some stored blocks are corrections
    assert 0 < metric.nnz < metric.n ** 2
    d = np.linalg.norm(metric.atom_coords[:, None] - metric.atom_coords[None], axis=2)
    far = d >= metric.rm_atom[:, None] + metric.rm_atom[None, :]
    assert far.any() and (~far).sum() > metric.natoms
    rng = np.random.default_rng(3)
    for x in (rng.standard_normal(metric.n), np.ones(metric.n)):
        ref = Vw @ x
        got = metric.matvec(x)
        assert np.abs(got - ref).max() < 1e-10 * max(1.0, np.abs(ref).max())
    np.testing.assert_allclose(metric.dense(), Vw, atol=1e-12, rtol=0)
    np.testing.assert_allclose(metric.diagonal(), np.diag(Vw), atol=1e-12, rtol=0)
    diag_ref = aux.spherical_projection_diagonal(V) if sao else np.diag(V)
    np.testing.assert_allclose(metric.diag_cart, diag_ref, atol=1e-12, rtol=0)
    # vectors: integrals-type to the working functions, coefficients back
    g = rng.standard_normal(aux.bfs_nao)
    c = rng.standard_normal(metric.n)
    assert abs(np.dot(metric.to_cart(c), g) - np.dot(c, metric.to_work(g))) < 1e-11


def test_sparse_metric_precision_controls_the_stored_part():
    mol, aux = _aux(_chain(6, step=4.0))
    V = aux.cart2sph_operator_blockwise(Integrals.rys_2c2e_symm(aux))
    x = np.ones(V.shape[0])
    loose = SparseCoulombMetric(aux, sao=True, precision=1e-6)
    tight = SparseCoulombMetric(aux, sao=True, precision=1e-13)
    assert loose.nnz < tight.nnz
    err_loose = np.abs(loose.matvec(x) - V @ x).max()
    err_tight = np.abs(tight.matvec(x) - V @ x).max()
    assert err_tight < 1e-10 < err_loose < 1e-3


def test_sparse_metric_of_one_atom_and_of_distant_atoms():
    # one atom: everything is stored, there is no far field
    mol, aux = _aux([["O", 0.0, 0.0, 0.0]])
    metric = SparseCoulombMetric(aux, sao=True)
    V = aux.cart2sph_operator_blockwise(Integrals.rys_2c2e_symm(aux))
    x = np.linspace(-1.0, 1.0, metric.n)
    np.testing.assert_allclose(metric.matvec(x), V @ x, atol=1e-11, rtol=0)
    assert metric.nnz == metric.n ** 2
    # two atoms 40 Angstrom apart: nothing stored between them, the interaction is multipoles alone
    mol, aux = _aux([["O", 0.0, 0.0, 0.0], ["Ne", 0.0, 0.0, 40.0]])
    metric = SparseCoulombMetric(aux, sao=False)
    V = Integrals.rys_2c2e_symm(aux)
    n0 = int(metric.fn_atom_ptr[1])
    assert metric.nnz == n0 ** 2 + (metric.n - n0) ** 2
    x = np.cos(np.arange(metric.n))
    np.testing.assert_allclose(metric.matvec(x), V @ x, atol=1e-11, rtol=0)


# ----------------------------------------------------------------------------------------------------------
# Preconditioner and solver
# ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sao", [True, False])
def test_solver_reproduces_the_direct_solution_and_reuses_its_directions(sao):
    mol, aux = _aux(_chain(6, step=2.9))
    metric = SparseCoulombMetric(aux, sao=sao)
    V = metric.dense()
    blocks = np.arange(metric.natoms) // 3
    pre = RestrictedSchwarz(metric, blocks)
    assert pre.nblocks == 6 and pre.dom_n.max() > pre.own_n.max()          # the domains overlap
    solver = MetricSolver(metric.matvec, pre.apply, metric.n, tol=1e-8)
    rng = np.random.default_rng(5)
    # right-hand sides of the kind a fit has: the potential of smooth coefficient vectors
    x_true = rng.standard_normal(metric.n)
    changes = [0.0, 1e-2, 1e-4, 1e-6]
    for scale in changes:
        x_true = x_true + scale * rng.standard_normal(metric.n)
        b = V @ x_true
        x, r = solver.solve(b)
        assert np.linalg.norm(b - V @ x) < 2e-8
        np.testing.assert_allclose(r, b - V @ x, atol=1e-9, rtol=0)
        # the error in the metric norm (what the fitted Coulomb energy sees) and in the coefficients
        e = x - x_true
        assert abs(e @ (V @ e)) < 1e-12
        assert np.abs(e).max() < 1e-4
    its = solver.iterations
    assert its[0] > its[1] > its[2] >= its[3]                               # smaller changes cost less
    # block-diagonal preconditioner (no overlap): the same solution, more iterations
    plain = RestrictedSchwarz(metric, blocks, overlap_radius=0.0)
    assert np.array_equal(plain.dom_n, plain.own_n)
    s2 = MetricSolver(metric.matvec, plain.apply, metric.n, tol=1e-8)
    x2, _ = s2.solve(b)
    e = x2 - x_true
    assert abs(e @ (V @ e)) < 1e-12
    assert s2.iterations[0] > its[0]


def test_solver_stops_at_the_attainable_accuracy():
    # a tolerance below what double precision can reach for this right-hand side: the solve ends where the
    # residual stops decreasing instead of running on, and reports the residual it reached
    mol, aux = _aux(_chain(4, step=2.9))
    metric = SparseCoulombMetric(aux, sao=False)
    V = metric.dense()
    pre = RestrictedSchwarz(metric, np.arange(metric.natoms) // 3)
    rng = np.random.default_rng(1)
    b = V @ rng.standard_normal(metric.n)
    solver = MetricSolver(metric.matvec, pre.apply, metric.n, tol=1e-13)
    x, r = solver.solve(b)
    assert solver.iterations[0] < solver.max_iterations
    assert solver.residuals[0] < 1e-10 * np.linalg.norm(b)
    np.testing.assert_allclose(r, b - V @ x, atol=1e-10, rtol=0)
    # an unreachable tolerance for a preconditioner that is not one: an error, not an endless loop
    bad = MetricSolver(metric.matvec, lambda v: np.zeros_like(v) + 1e-300, metric.n, tol=1e-9, max_iterations=80)
    with pytest.raises(RuntimeError):
        bad.solve(b)


def test_one_block_is_the_direct_solution():
    mol, aux = _aux(_chain(3, step=2.9))
    metric = SparseCoulombMetric(aux, sao=True)
    pre = RestrictedSchwarz(metric, np.zeros(metric.natoms, dtype=int))
    solver = MetricSolver(metric.matvec, pre.apply, metric.n, tol=1e-8)
    V = metric.dense()
    b = V @ np.sin(np.arange(metric.n))
    x, r = solver.solve(b)
    assert solver.iterations[0] <= 2
    np.testing.assert_allclose(V @ x, b, atol=1e-8, rtol=0)


def test_solver_keeps_the_directions_of_the_first_solve_when_the_store_is_full():
    mol, aux = _aux(_chain(5, step=2.9))
    metric = SparseCoulombMetric(aux, sao=True)
    V = metric.dense()
    pre = RestrictedSchwarz(metric, np.arange(metric.natoms) // 3)
    full = MetricSolver(metric.matvec, pre.apply, metric.n, tol=1e-8)
    rng = np.random.default_rng(11)
    x0 = rng.standard_normal(metric.n)
    b0 = V @ x0
    full.solve(b0)
    n_first = full.iterations[0]
    small = MetricSolver(metric.matvec, pre.apply, metric.n, tol=1e-8, max_directions=n_first + 6)
    xt = x0.copy()
    for k in range(6):
        if k:
            xt = xt + 1e-3 * rng.standard_normal(metric.n)
        rhs = V @ xt
        x, _ = small.solve(rhs)
        assert np.linalg.norm(rhs - V @ x) < 2e-8
    assert small.m <= n_first + 6
    assert small._counts[0] == n_first                                      # the first solve's block survived


def test_solver_starts_anew_when_its_stored_directions_do_not_reduce_the_residual():
    # Stored pairs (u, c) that no longer satisfy V u = c (here: half of the u set to zero; in practice the
    # rounding errors that pile up with an ill-conditioned metric and a tight tolerance) leave a residual the
    # refinements cannot remove. The solve then drops the stored directions once and converges with new ones.
    mol, aux = _aux(_chain(5, step=2.9))
    metric = SparseCoulombMetric(aux, sao=True)
    V = metric.dense()
    pre = RestrictedSchwarz(metric, np.arange(metric.natoms) // 3)
    solver = MetricSolver(metric.matvec, pre.apply, metric.n, tol=1e-9)
    rng = np.random.default_rng(13)
    x0 = rng.standard_normal(metric.n)
    solver.solve(V @ x0)
    assert solver.restarts == 0 and solver.m > 4
    solver.U[:solver.m:2] = 0.0
    x1 = x0 + rng.standard_normal(metric.n)
    b = V @ x1
    x, r = solver.solve(b)
    assert solver.restarts == 1
    assert np.linalg.norm(b - V @ x) < 1e-8
    np.testing.assert_allclose(r, b - V @ x, atol=1e-10, rtol=0)
    e = x - x1
    assert abs(e @ (V @ e)) < 1e-14
    # the directions of the restarted solve are sound: the next solve reuses them
    x2 = x1 + 1e-3 * rng.standard_normal(metric.n)
    solver.solve(V @ x2)
    assert solver.restarts == 1 and solver.iterations[2] < solver.iterations[1]


def test_cartesian_fit_with_a_tolerance_below_the_attainable_accuracy():
    # Cartesian auxiliary functions (condition number 1e9 and more): right-hand sides that change as in an
    # SCF, solved to a tolerance no method reaches in double precision; no error, residuals at the floor
    mol, aux = _aux(_chain(6, step=2.9))
    metric = SparseCoulombMetric(aux, sao=False)
    V = metric.dense()
    pre = RestrictedSchwarz(metric, np.arange(metric.natoms) // 3)
    solver = MetricSolver(metric.matvec, pre.apply, metric.n, tol=1e-11, coarse=ChargeDeflation(metric, pre))
    rng = np.random.default_rng(17)
    x_true = rng.standard_normal(metric.n)
    for scale in (0.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        x_true = x_true + scale * rng.standard_normal(metric.n)
        b = V @ x_true
        x, r = solver.solve(b)
        assert np.linalg.norm(b - V @ x) < 1e-9 * np.linalg.norm(b)
        e = x - x_true
        assert abs(e @ (V @ e)) < 1e-10


# ----------------------------------------------------------------------------------------------------------
# Coarse space of the block charges
# ----------------------------------------------------------------------------------------------------------
def _coarse_vectors(coarse, n):
    Z = np.zeros((n, coarse.nblocks))
    Z[np.arange(n), coarse.fn_block] = coarse.Z
    return Z


@pytest.mark.parametrize("sao", [True, False])
def test_charge_deflation_operators_match_their_dense_definition(sao):
    # seven molecules 4.5 Angstrom apart: the coarse vectors interact through stored integrals, stored
    # penetration corrections and multipoles alone
    mol, aux = _aux(_chain(7, step=4.5))
    metric = SparseCoulombMetric(aux, sao=sao)
    V = metric.dense()
    pre = RestrictedSchwarz(metric, np.arange(metric.natoms) // 3)
    coarse = ChargeDeflation(metric, pre)
    assert coarse.ok and coarse.nblocks == 7 and 'charges of the 7 blocks' in coarse.describe()
    # the condition number of the metric of a molecule: 1e5 in spherical, 3e7 in Cartesian functions
    block = np.linalg.eigvalsh(V[:metric.n // 7, :metric.n // 7])
    assert abs(coarse.block_condition / (block[-1] / block[0]) - 1.0) < 1e-6
    assert (5e4 < coarse.block_condition < 5e5) if sao else (1e7 < coarse.block_condition < ILL_CONDITIONED)
    Z = _coarse_vectors(coarse, metric.n)
    charge = metric.mom[:, 0]                           # the integrals of the functions
    for I in range(7):
        own = coarse.fn_block == I
        # z_I: the coefficients on block I whose potential on the block is that of its charge, on the
        # eigenvectors of the metric of the block above 1e-4 of its largest eigenvalue (all of them but the
        # last few; the Cartesian functions have 14 nearly dependent combinations per molecule)
        w, v = np.linalg.eigh(V[np.ix_(own, own)])
        keep = w > 1e-4 * w[-1]
        assert (71 if sao else 85) - 16 <= keep.sum() < (71 if sao else 85)
        reference = (v[:, keep] / w[keep]) @ (v[:, keep].T @ charge[own])
        np.testing.assert_allclose(Z[own, I], reference, atol=1e-9 * np.abs(reference).max(), rtol=0)
        np.testing.assert_allclose(v[:, keep].T @ (V[np.ix_(own, own)] @ Z[own, I] - charge[own]), 0.0, atol=1e-9)
        assert not Z[~own, I].any() and np.abs(Z[own, I]).max() < 2.0
    E = Z.T @ V @ Z
    np.testing.assert_allclose(coarse.E, E, atol=1e-10 * np.abs(E).max(), rtol=0)
    rng = np.random.default_rng(2)
    y = rng.standard_normal(7)
    v = rng.standard_normal(metric.n)
    ref = V @ (Z @ y)
    np.testing.assert_allclose(coarse.image(y), ref, atol=1e-11 * np.abs(ref).max(), rtol=0)
    np.testing.assert_allclose(coarse.restrict(v), Z.T @ v, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(coarse.prolong(y), Z @ y)
    np.testing.assert_allclose(E @ coarse.solve(y), y, atol=1e-9, rtol=0)
    # what the GPU class takes from the host: the vectors and the near-field parts
    part = ChargeDeflation(metric, pre, far=False)
    assert not part.ok and part.Lz is None
    np.testing.assert_array_equal(part.Z, coarse.Z)
    near = scipy.sparse.csr_matrix((metric.data, metric.indices, metric.indptr), shape=(metric.n, metric.n))
    NZ = scipy.sparse.csr_matrix((part.nz_vals, part.nz_cols, part.nz_ptr), shape=(metric.n, 7))
    np.testing.assert_allclose(NZ.toarray(), near @ Z, atol=1e-11 * np.abs(near @ Z).max(), rtol=0)
    np.testing.assert_allclose(part.E_near, Z.T @ (near @ Z), atol=1e-10 * np.abs(E).max(), rtol=0)
    # no room for the far fields, or a single block: no coarse space
    none = ChargeDeflation(metric, pre, max_memory_gb=1e-9)
    assert not none.ok and 'GB' in none.describe()
    assert not ChargeDeflation(metric, RestrictedSchwarz(metric, np.zeros(metric.natoms, dtype=int))).ok


def test_solver_with_charge_deflation():
    # a chain of twelve molecules whose solution carries charges on the molecules: the coarse space takes the
    # collective charge modes out of the iterations
    mol, aux = _aux(_chain(12, step=2.9))
    metric = SparseCoulombMetric(aux, sao=True)
    V = metric.dense()
    pre = RestrictedSchwarz(metric, np.arange(metric.natoms) // 3)
    coarse = ChargeDeflation(metric, pre)
    Z = _coarse_vectors(coarse, metric.n)
    rng = np.random.default_rng(3)
    plain = MetricSolver(metric.matvec, pre.apply, metric.n, tol=1e-8)
    deflated = MetricSolver(metric.matvec, pre.apply, metric.n, tol=1e-8, coarse=coarse)
    x_true = Z @ rng.standard_normal(12) + 0.05 * rng.standard_normal(metric.n)
    for step in range(3):
        if step:
            x_true = x_true + 1e-3 * (Z @ rng.standard_normal(12) + 0.05 * rng.standard_normal(metric.n))
        b = V @ x_true
        for solver in (plain, deflated):
            x, r = solver.solve(b)
            assert np.linalg.norm(b - V @ x) < 2e-8
            np.testing.assert_allclose(r, b - V @ x, atol=1e-9, rtol=0)
            e = x - x_true
            assert abs(e @ (V @ e)) < 1e-12
    assert deflated.iterations[0] < plain.iterations[0] and sum(deflated.iterations) < sum(plain.iterations)
    # the stored images are orthogonal to the coarse vectors, so the residual stays free of them
    assert np.abs(deflated.C[:deflated.m] @ Z).max() < 1e-8
    # a right-hand side in the image of the coarse space is solved without an iteration
    fresh = MetricSolver(metric.matvec, pre.apply, metric.n, tol=1e-8, coarse=coarse)
    y = np.arange(1.0, 13.0)
    x, _ = fresh.solve(V @ (Z @ y))
    assert fresh.iterations[0] == 0
    np.testing.assert_allclose(x, Z @ y, atol=1e-8, rtol=0)


# ----------------------------------------------------------------------------------------------------------
# Projected metric of spherical auxiliary functions
# ----------------------------------------------------------------------------------------------------------
def test_spherical_complement_makes_the_projected_metric_positive_definite():
    mol, aux = _aux(_chain(2, step=2.9))
    V = Integrals.rys_2c2e_symm(aux)
    Vp = aux.spherical_projection_inplace(V.copy())
    w = np.linalg.eigvalsh(Vp)
    nsph = int(aux.cart2sph_basis().shape[0])
    nnull = Vp.shape[0] - nsph
    assert nnull > 0 and np.abs(w[:nnull]).max() < 1e-10                    # singular
    Vr = aux.spherical_complement_add_inplace(Vp.copy())
    wr = np.linalg.eigvalsh(Vr)
    ws = np.linalg.eigvalsh(aux.cart2sph_operator_blockwise(V))
    assert wr[0] > 0.5 * min(ws[0], 1.0)                                    # positive definite, well away from 0
    g = aux.spherical_projection_inplace(np.cos(np.arange(V.shape[0]))[:, None].copy(), columns=False)[:, 0]
    c = scipy.linalg.cho_solve(scipy.linalg.cho_factor(Vr), g)
    c_ref = aux.sph2cart_vector_blockwise(
        np.linalg.solve(aux.cart2sph_operator_blockwise(V), aux.cart2sph_vector_blockwise(g)))
    np.testing.assert_allclose(c, c_ref, atol=1e-9, rtol=0)


# ----------------------------------------------------------------------------------------------------------
# Three-center plan with block storage
# ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sao", [True, False])
def test_blocked_plan_matches_the_plan_of_the_whole_basis(sao):
    atoms = _chain(4, step=3.1)
    mol = Mol(atoms=atoms)
    basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
    aux = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})
    nsub = 4
    nb = basis.bfs_nao // nsub
    b0 = np.arange(nsub + 1) * nb
    S, T, Vn, Q = block_one_electron(basis, mol, b0, schwarz_screening=True, ncores=2)
    sh_sub = (np.asarray(basis.shell_bfs_offset) // nb).astype(np.int64)
    Vaux = Integrals.rys_2c2e_symm(aux)
    if sao:
        sq2 = np.sqrt(np.abs(aux.spherical_projection_diagonal(Vaux) + 1e-12))
    else:
        sq2 = np.sqrt(np.abs(np.diag(Vaux)))
    Qfull = np.zeros((basis.bfs_nao, basis.bfs_nao))
    rng = np.random.default_rng(2)
    Dfull = np.zeros_like(Qfull)
    Dflat = np.empty(nsub * nb * nb)
    for I in range(nsub):
        Qfull[b0[I]:b0[I + 1], b0[I]:b0[I + 1]] = Q[I * nb * nb:(I + 1) * nb * nb].reshape(nb, nb)
        A = rng.standard_normal((nb, nb))
        Dfull[b0[I]:b0[I + 1], b0[I]:b0[I + 1]] = A + A.T
        Dflat[I * nb * nb:(I + 1) * nb * nb] = (A + A.T).ravel()
    dense = df12.build_plan(basis, aux, Qfull, sq2, 1e-9, True, sao=sao, shell_groups=sh_sub)
    blocked = df12.build_plan(basis, aux, Q, sq2, 1e-9, True, sao=sao, shell_groups=sh_sub, blocks=True)
    assert blocked.blocks and not dense.blocks and blocked.flat_size == nsub * nb * nb
    g_ref = df12.gamma_from_plan(dense, Dfull)
    g = df12.gamma_from_plan(blocked, Dflat)
    np.testing.assert_allclose(g, g_ref, atol=1e-11, rtol=0)
    c = rng.standard_normal(aux.bfs_nao)
    J_ref = df12.J_from_plan(dense, c)
    J = df12.J_from_plan(blocked, c)
    for I in range(nsub):
        np.testing.assert_allclose(J[I * nb * nb:(I + 1) * nb * nb].reshape(nb, nb),
                                   J_ref[b0[I]:b0[I + 1], b0[I]:b0[I + 1]], atol=1e-11, rtol=0)
    out = np.zeros(blocked.flat_size)
    assert df12.J_from_plan(blocked, c, out=out) is out
    np.testing.assert_array_equal(out, J)
    with pytest.raises(ValueError):
        df12.gamma_from_plan(blocked, Dfull)
    with pytest.raises(ValueError):
        df12.build_plan(basis, aux, Q, sq2, 1e-9, True, sao=sao, blocks=True)        # needs the groups


def test_atomic_guess_blocks_are_the_blocks_of_the_atomic_guess():
    atoms = _chain(3, step=3.0) + [["C", 9.5, 0.0, 0.0], ["H", 10.129, 0.629, 0.629], ["H", 8.871, -0.629, 0.629],
                                   ["H", 8.871, 0.629, -0.629], ["H", 10.129, -0.629, -0.629]]
    mol = Mol(atoms=atoms)
    basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
    bf_atoms = np.asarray(basis.bfs_atoms)
    b0 = np.array([0] + [int(np.searchsorted(bf_atoms, a)) for a in (3, 6, 9)] + [basis.bfs_nao])
    D = EH.atomic_guess(mol, basis)
    blocks = EH.atomic_guess_blocks(mol, basis, b0)
    for I in range(4):
        np.testing.assert_array_equal(blocks[I], D[b0[I]:b0[I + 1], b0[I]:b0[I + 1]])
    assert abs(sum(np.trace(B) for B in blocks) - np.trace(D)) < 1e-12


# ----------------------------------------------------------------------------------------------------------
# Complete calculations
# ----------------------------------------------------------------------------------------------------------
def _sdft(atoms, solver, sao, use_gpu=False, xc="PBE", **attrs):
    mol = Mol(atoms=atoms)
    basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
    obj = sDFT(mol, basis, xc=xc, kedf="LC94", conv_crit=1e-9, gridsLevel=1, ncores=2, use_gpu=use_gpu)
    obj.sao = sao
    obj.fit_solver = solver
    obj.verbose = False
    for key, value in attrs.items():
        setattr(obj, key, value)
    E = _quiet(obj.scf)[0]
    return obj, E


@pytest.mark.parametrize("sao", [True, False])
def test_sdft_iterative_fit_gives_the_energy_of_the_dense_fit(sao):
    atoms = _chain(5, step=2.9)
    ref, E_ref = _sdft(atoms, "direct", sao)
    it, E_it = _sdft(atoms, "iterative", sao)
    assert isinstance(ref._df, EH.DensityFit) and isinstance(it._df, EH.DensityFitSparse)
    assert it.converged and it.niter == ref.niter
    assert abs(E_it - E_ref) < 2e-9
    # the terms are first order in the difference of the two converged densities (the total is second order):
    # the tolerance of the solver moves them by a few 1e-8, the convergence of the SCF itself by 1e-6
    for key in ("coulomb", "xc", "kinetic", "kinetic_nonadditive"):
        assert abs(it.energies[key] - ref.energies[key]) < 3e-7, key
    solver = it._df.solver
    assert len(solver.iterations) == it.niter
    assert solver.iterations[-1] < solver.iterations[0]
    assert max(solver.residuals) <= solver.tol


def test_sdft_fit_solver_auto_and_options():
    atoms = _chain(3, step=2.9)
    small, E_small = _sdft(atoms, "auto", True)
    assert isinstance(small._df, EH.DensityFit)                                 # few auxiliary functions: dense
    big, E_big = _sdft(atoms, "auto", True, fit_direct_max=10)
    assert isinstance(big._df, EH.DensityFitSparse)
    assert abs(E_small - E_big) < 2e-9
    one, E_one = _sdft(atoms, "iterative", True, fit_options={"direct_below": 10 ** 6})
    assert one._df.precond.nblocks == 1 and max(one._df.solver.iterations) <= 2
    assert abs(E_one - E_small) < 2e-9
    wide, E_wide = _sdft(atoms, "iterative", True, fit_options={"overlap_radius": 12.0, "overlap_lmax": 2,
                                                                 "tol": 1e-8, "precision": 1e-14})
    assert abs(E_wide - E_small) < 2e-9
    with pytest.raises(ValueError):
        _sdft(atoms, "cholesky", True)
    with pytest.raises(ValueError):
        _sdft(atoms, "iterative", True, fit_options={"radius": 3.0})


def test_sdft_iterative_fit_coarse_space_options():
    atoms = _chain(5, step=2.9)
    on, E_on = _sdft(atoms, "iterative", True)
    assert on._df.coarse is not None and on._df.coarse.ok and on._df.solver.coarse is on._df.coarse
    off, E_off = _sdft(atoms, "iterative", True, fit_options={"coarse": False})
    assert off._df.coarse is None and off._df.solver.coarse is None
    tiny, E_tiny = _sdft(atoms, "iterative", True, fit_options={"coarse_memory": 1e-9})
    assert tiny._df.coarse is None
    assert on.niter == off.niter == tiny.niter
    assert abs(E_on - E_off) < 2e-9 and abs(E_tiny - E_off) < 2e-9
    assert sum(on._df.solver.iterations) <= sum(off._df.solver.iterations)
    assert 'coarse space' in on._df.solver_summary() and 'coarse space' not in off._df.solver_summary()


def test_sdft_auto_continues_with_the_dense_fit_when_the_iterative_one_fails():
    # one iteration per solve cannot converge (what a diffuse auxiliary basis does to the iterative fit after
    # hundreds of them): 'auto' goes on with the dense fit, 'iterative' stops with the error of the solver
    atoms = _chain(3, step=2.9)
    ref, E_ref = _sdft(atoms, "direct", True)
    options = {"max_iterations": 1, "coarse": False}
    auto, E_auto = _sdft(atoms, "auto", True, fit_direct_max=10, fit_options=options)
    assert isinstance(auto._df, EH.DensityFit) and auto.converged
    assert auto.niter == ref.niter and abs(E_auto - E_ref) < 2e-9
    with pytest.raises(FitNotConverged):
        _sdft(atoms, "iterative", True, fit_options=options)
    assert issubclass(FitNotConverged, RuntimeError)


def test_sdft_auto_takes_the_dense_fit_for_an_ill_conditioned_auxiliary_basis():
    # Cartesian functions with a large fitting set: the metric of a molecule has a condition number of 5e11,
    # beyond what the iterative fit handles reliably. 'auto' uses the dense fit from the start (also above
    # fit_direct_max); with spherical functions (3e7) it stays with the iterative fit.
    atoms = _chain(3, step=2.9)
    mol = Mol(atoms=atoms)
    basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
    aux = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jkfit")})
    results = {}
    for sao in (False, True):
        for solver in ("direct", "auto"):
            obj = sDFT(mol, basis, auxbasis=aux, xc="PBE", kedf="LC94", conv_crit=1e-9, gridsLevel=1, ncores=2)
            obj.sao = sao
            obj.fit_solver = solver
            obj.fit_direct_max = 10
            obj.verbose = False
            results[sao, solver] = (obj, _quiet(obj.scf)[0])
    assert isinstance(results[False, "auto"][0]._df, EH.DensityFit)
    assert isinstance(results[True, "auto"][0]._df, EH.DensityFitSparse)
    assert results[True, "auto"][0]._df.block_condition < ILL_CONDITIONED
    for sao in (False, True):
        assert abs(results[sao, "auto"][1] - results[sao, "direct"][1]) < 5e-9
    # the iterative fit itself says so
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        fit = EH.DensityFitSparse(aux, np.arange(mol.natoms) // 3, sao=False)
    assert fit.block_condition > ILL_CONDITIONED and "WARNING" in text.getvalue()


def test_dense_fit_with_the_blocked_factorization(monkeypatch):
    # large metrics are factored block by block (the threaded potrf of OpenBLAS fails for them): the same fit
    mol, aux = _aux(_chain(3, step=2.9))
    g = np.random.default_rng(4).standard_normal(aux.bfs_nao)
    for sao in (True, False):
        ref = _quiet(lambda: EH.DensityFit(aux, sao=sao))
        monkeypatch.setattr(EH.DensityFit, "blocked_cholesky_from", 1)
        blocked = _quiet(lambda: EH.DensityFit(aux, sao=sao))
        monkeypatch.undo()
        c_ref = ref.solve(g)
        np.testing.assert_allclose(blocked.solve(g), c_ref, atol=1e-9 * np.abs(c_ref).max(), rtol=0)
    assert EH.DensityFit.blocked_cholesky_from > 20000


def test_sdft_with_local_grid_partitioning():
    # grids_options: every grid point partitioned among the atoms within a radius (a linear-scaling grid)
    atoms = _chain(5, step=2.9)
    exact, E_exact = _sdft(atoms, "iterative", True)
    local, E_local = _sdft(atoms, "iterative", True, grids_options={"partition_radius": 15.0})
    assert local.niter == exact.niter
    assert 0.0 < abs(E_local - E_exact) < 1e-6


def test_sdft_iterative_fit_with_unequal_subsystems_hybrid_and_harris():
    # a methane among the waters (blocks of different sizes), subsystems given in an order that is not the
    # atom order, a hybrid functional and the Harris step (which fits the whole-system plan with the same object)
    methane = [["C", 0.0, 0.0, 0.0], ["H", 0.629, 0.629, 0.629], ["H", -0.629, -0.629, 0.629],
               ["H", -0.629, 0.629, -0.629], ["H", 0.629, -0.629, -0.629]]
    atoms = _chain(2, step=2.9) + [[s, x + 1.5, y - 3.4, z + 0.3] for s, x, y, z in methane] + \
        [[s, x - 3.0, y + 0.2, z + 0.1] for s, x, y, z in WATER]
    subs = [[11, 12, 13], [0, 1, 2], [6, 7, 8, 9, 10], [3, 4, 5]]
    kwargs = dict(subsystems=None)
    results = {}
    for solver in ("direct", "iterative"):
        mol = Mol(atoms=atoms)
        basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
        obj = sDFT(mol, basis, subsystems=subs, xc="PBE0", kedf="LC94", conv_crit=1e-9, gridsLevel=1, ncores=2)
        obj.sao = True
        obj.fit_solver = solver
        obj.harris_step = True
        obj.verbose = False
        E = _quiet(obj.scf)[0]
        results[solver] = (E, obj.Harris_energy, obj.niter)
    assert abs(results["direct"][0] - results["iterative"][0]) < 5e-9
    assert abs(results["direct"][1] - results["iterative"][1]) < 5e-8
    assert results["direct"][2] == results["iterative"][2]


# ----------------------------------------------------------------------------------------------------------
# GPU
# ----------------------------------------------------------------------------------------------------------
def _gpu_available():
    try:
        import cupy as cp
        from numba import cuda
        return cuda.is_available() and cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu_available(), reason='CUDA device unavailable')


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("sao", [True, False])
def test_gpu_metric_and_preconditioner_match_the_cpu(sao):
    import cupy as cp
    from pyfock.Integrals.coulomb_metric_sparse_cupy import RestrictedSchwarzGPU, SparseCoulombMetricGPU
    mol, aux = _aux(_chain(5, step=4.5))
    host = SparseCoulombMetric(aux, sao=sao)
    pre = RestrictedSchwarz(host, np.arange(host.natoms) // 3)
    rng = np.random.default_rng(8)
    x = rng.standard_normal(host.n)
    y_ref = host.matvec(x)
    z_ref = pre.apply(x)
    g = rng.standard_normal(aux.bfs_nao)
    dev = SparseCoulombMetricGPU(host)
    pdev = RestrictedSchwarzGPU(pre)
    np.testing.assert_allclose(cp.asnumpy(dev.matvec(cp.asarray(x))), y_ref, atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(cp.asnumpy(pdev.apply(cp.asarray(x))), z_ref, atol=1e-11, rtol=1e-12)
    np.testing.assert_allclose(cp.asnumpy(dev.to_work(cp.asarray(g))), host.to_work(g), atol=1e-13, rtol=0)
    np.testing.assert_allclose(cp.asnumpy(dev.to_cart(cp.asarray(x))), host.to_cart(x), atol=1e-13, rtol=0)


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("sao", [True, False])
def test_gpu_sdft_iterative_fit_matches_the_cpu(sao):
    from pyfock import Embedding_Helper_cupy as EHG
    atoms = _chain(5, step=2.9)
    cpu, E_cpu = _sdft(atoms, "iterative", sao)
    dev, E_dev = _sdft(atoms, "iterative", sao, use_gpu=True)
    dense, E_dense = _sdft(atoms, "direct", sao, use_gpu=True)
    assert isinstance(dev._df, EHG.DensityFitSparseGPU) and isinstance(dense._df, EHG.DensityFitGPU)
    assert dev.niter == cpu.niter == dense.niter
    assert abs(E_dev - E_cpu) < 2e-9
    assert abs(E_dense - E_cpu) < 2e-9


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("sao", [True, False])
def test_gpu_sdft_iterative_fit_on_a_stream_left_by_another_calculation(sao):
    """A non-blocking stream that is current when the calculation starts changes nothing and is current afterwards."""
    import cupy as cp
    from pyfock.Integrals.coulomb_metric_sparse_cupy import (ChargeDeflationGPU, RestrictedSchwarzGPU,
                                                             SparseCoulombMetricGPU)
    atoms = _chain(5, step=2.9)
    ref, E_ref = _sdft(atoms, "iterative", sao, use_gpu=True)
    before = cp.cuda.get_current_stream()
    stream = cp.cuda.Stream(non_blocking=True)
    stream.use()
    try:
        dev, E_dev = _sdft(atoms, "iterative", sao, use_gpu=True)
        assert cp.cuda.get_current_stream() == stream
        assert dev.niter == ref.niter
        assert abs(E_dev - E_ref) < 2e-9
        # the parts of the fit on that stream, without the calculation around them
        mol, aux = _aux(atoms)
        host = SparseCoulombMetric(aux, sao=sao)
        pre = RestrictedSchwarz(host, np.arange(host.natoms) // 3)
        metric = SparseCoulombMetricGPU(host)
        RestrictedSchwarzGPU(pre)
        assert ChargeDeflationGPU(ChargeDeflation(host, pre, far=False), metric).ok
        assert cp.cuda.get_current_stream() == stream
        x = np.random.default_rng(8).standard_normal(host.n)
        y = host.matvec(x)
        np.testing.assert_allclose(cp.asnumpy(metric.matvec(cp.asarray(x))), y, atol=1e-12 * np.abs(y).max(), rtol=0)
    finally:
        before.use()


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("sao", [True, False])
def test_gpu_charge_deflation_matches_the_cpu(sao):
    import cupy as cp
    from pyfock.Integrals.coulomb_metric_sparse_cupy import (ChargeDeflationGPU, RestrictedSchwarzGPU,
                                                             SparseCoulombMetricGPU)
    mol, aux = _aux(_chain(7, step=4.5))
    host = SparseCoulombMetric(aux, sao=sao)
    pre = RestrictedSchwarz(host, np.arange(host.natoms) // 3)
    ref = ChargeDeflation(host, pre)
    dev = SparseCoulombMetricGPU(host)
    coarse = ChargeDeflationGPU(ChargeDeflation(host, pre, far=False), dev)
    assert coarse.ok and coarse.nblocks == 7 and coarse.device_memory_gb > 0.0
    np.testing.assert_allclose(coarse.E, ref.E, atol=1e-11 * np.abs(ref.E).max(), rtol=0)
    rng = np.random.default_rng(6)
    y = rng.standard_normal(7)
    v = rng.standard_normal(host.n)
    image = ref.image(y)
    np.testing.assert_allclose(cp.asnumpy(coarse.image(cp.asarray(y))), image, atol=1e-11 * np.abs(image).max(),
                               rtol=0)
    np.testing.assert_allclose(cp.asnumpy(coarse.restrict(cp.asarray(v))), ref.restrict(v), atol=1e-11, rtol=0)
    np.testing.assert_allclose(cp.asnumpy(coarse.prolong(cp.asarray(y))), ref.prolong(y), atol=1e-14, rtol=0)
    np.testing.assert_allclose(cp.asnumpy(coarse.solve(cp.asarray(y))), ref.solve(y), atol=1e-9, rtol=1e-9)
    # the solver on the device with the coarse space: the solution of the host
    x_true = rng.standard_normal(host.n)
    b = host.matvec(x_true)
    s_host = MetricSolver(host.matvec, pre.apply, host.n, tol=1e-8, coarse=ref)
    s_dev = MetricSolver(dev.matvec, RestrictedSchwarzGPU(pre).apply, host.n, tol=1e-8, xp=cp, coarse=coarse)
    x_host, _ = s_host.solve(b)
    x_dev, r_dev = s_dev.solve(cp.asarray(b))
    assert float(cp.linalg.norm(r_dev)) < 2e-8
    assert abs(s_dev.iterations[0] - s_host.iterations[0]) <= 2
    e = cp.asnumpy(x_dev) - x_host
    assert abs(e @ host.matvec(e)) < 1e-12
    # without the host parts (no room): no coarse space on the device either
    assert not ChargeDeflationGPU(ChargeDeflation(host, pre, far=False, max_memory_gb=1e-9), dev).ok


@gpu
@pytest.mark.gpu
def test_gpu_sdft_auto_continues_with_the_dense_fit_when_the_iterative_one_fails():
    from pyfock import Embedding_Helper_cupy as EHG
    atoms = _chain(3, step=2.9)
    ref, E_ref = _sdft(atoms, "direct", True, use_gpu=True)
    options = {"max_iterations": 1, "coarse": False}
    auto, E_auto = _sdft(atoms, "auto", True, use_gpu=True, fit_direct_max=10, fit_options=options)
    assert isinstance(auto._df, EHG.DensityFitGPU) and auto.converged
    assert auto.niter == ref.niter and abs(E_auto - E_ref) < 2e-9
    with pytest.raises(FitNotConverged):
        _sdft(atoms, "iterative", True, use_gpu=True, fit_options=options)


@gpu
@pytest.mark.gpu
def test_gpu_sdft_iterative_fit_coarse_space_options():
    atoms = _chain(5, step=2.9)
    on, E_on = _sdft(atoms, "iterative", True, use_gpu=True)
    off, E_off = _sdft(atoms, "iterative", True, use_gpu=True, fit_options={"coarse": False})
    cpu, E_cpu = _sdft(atoms, "iterative", True)
    assert on.niter == off.niter == cpu.niter
    assert abs(E_on - E_off) < 2e-9 and abs(E_on - E_cpu) < 2e-9
    assert 'coarse space' in on._df.solver_summary() and 'coarse space' not in off._df.solver_summary()
