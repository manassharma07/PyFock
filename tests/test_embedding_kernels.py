"""
Building blocks of the embedding modules (:mod:`pyfock.Integrals.eval_xc_emb`,
:mod:`pyfock.Embedding_Helper` and the pair restrictions of the Coulomb drivers).

* The embedded-density kernel without a background and the subsystem kernel with one subsystem
  against the exchange-correlation algorithm 3.
* Non-additive energies against the array functionals evaluated on the grid densities.
* The potential matrices of both kernels against each other and against finite differences of
  the energy (same and different non-additive functional, LDA only, meta-GGA subsystem functional).
* Three-center plans and four-center shell pairs restricted to pairs within subsystems.
* Subsystem detection, the atomic starting density, and the AO conventions of other programs.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from pyfock import Basis, Grids, Mol, XC, Integrals
from pyfock import Embedding_Helper as EH
from pyfock.Data import Data
from pyfock.Basis import safe_factorial2
from pyfock.Integrals import eval_xc_emb as emb
from pyfock.Integrals import jk_4c2e
from pyfock.Integrals.eval_xc_3 import build_xc_plan
from pyfock.XC import kinetic

WATER = [["O", 0.0, 0.0, 0.117], ["H", 0.0, 0.757, -0.467], ["H", 0.0, -0.757, -0.467]]
TWO_WATERS = list(WATER) + [[s, x + 2.9, y + 0.3, z - 0.2] for s, x, y, z in WATER]
THREE_WATERS = TWO_WATERS + [[s, x - 0.4, y + 3.0, z + 0.5] for s, x, y, z in WATER]


def _system(atoms, basis_name="def2-SVP"):
    mol = Mol(atoms=atoms)
    return mol, Basis(mol, {"all": Basis.load(mol=mol, basis_name=basis_name)})


def _density(mol, basis, scale=1.0, seed=0):
    """A density matrix with the shape of a molecular one: atomic densities plus a small symmetric perturbation."""
    D = EH.atomic_guess(mol, basis)
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(basis.bfs_nao, 3))
    return D + 0.02 * scale * c @ c.T


@pytest.fixture(scope="module")
def dimer():
    molU, bU = _system(TWO_WATERS)
    molA, bA = _system(TWO_WATERS[:3])
    molB, bB = _system(TWO_WATERS[3:])
    grids = Grids(molU, level=1, ncores=1, verbose=False)
    pA = build_xc_plan(bA, grids.coords, grids.weights, ncores=1)
    pB = build_xc_plan(bB, grids.coords, grids.weights, ncores=1)
    pU = build_xc_plan(bU, grids.coords, grids.weights, ncores=1)
    DA = _density(molA, bA, seed=1)
    DB = _density(molB, bB, seed=2)
    return dict(molU=molU, bU=bU, bA=bA, bB=bB, grids=grids, pA=pA, pB=pB, pU=pU, DA=DA, DB=DB)


def _array_energy(ids, rho, grad, weights, kedf=False):
    sigma = np.einsum('ki,ki->i', grad, grad) if grad.shape[1] else np.zeros_like(rho)
    e = np.zeros_like(rho)
    ok = rho > 1e-13
    for fid in ids:
        if kedf:
            e[ok] += kinetic.kedf_compute(fid, rho[ok], sigma[ok])[0]
        elif XC.get_family(fid) == 1:
            e[ok] += XC.func_compute(fid, rho[ok].copy(), use_gpu=False)[0]
        else:
            e[ok] += XC.func_compute(fid, rho[ok].copy(), sigma=sigma[ok].copy(), use_gpu=False)[0]
    return float(np.dot(weights, rho * e))


# ---------------------------------------------------------------------------------------
# Grid kernels
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize('xc', ['LDA', 'PBE', 'BLYP'])
def test_kernels_reduce_to_the_xc_term(dimer, xc):
    pA, bA, DA, grids = dimer['pA'], dimer['bA'], dimer['DA'], dimer['grids']
    ids = XC.resolve_functional(xc)
    E_ref, V_ref = Integrals.eval_xc_3(bA, DA, grids.weights, grids.coords, ids, False, ncores=1, plan=pA,
                                       print_nelec=False)
    funcs = emb.EmbeddingFunctionals(xc, kedf=None)
    # (the embedding kernels do not use the functional derivatives where the density is below 1e-13,
    # the stock kernel does: differences of the order of 1e-11 in the matrix)
    en, V = emb.eval_embedded(pA, DA, funcs, emb.zero_background(funcs, pA.ngrids), ncores=1)
    assert abs(en['Exc'] - E_ref) < 1e-10
    assert np.abs(V - V_ref).max() < 1e-9
    sg = emb.SubsystemGrid(pA, np.zeros(pA.nsh, dtype=np.int64))
    en2, Vf = emb.eval_subsystems(sg, sg.pack([DA]), funcs, ncores=1)
    assert abs(en2['Exc'] - E_ref) < 1e-10
    assert np.abs(sg.unpack(Vf)[0] - V_ref).max() < 1e-9
    assert abs(en2['T_nadd']) == 0.0


@pytest.mark.parametrize('xc', ['TPSS', 'R2SCAN'])
def test_meta_gga_reduces_to_the_xc_term(dimer, xc):
    """A meta-GGA for the subsystem (the kernel of FDE): without a background it is the XC term."""
    pA, bA, DA, grids = dimer['pA'], dimer['bA'], dimer['DA'], dimer['grids']
    E_ref, V_ref = Integrals.eval_xc_3(bA, DA, grids.weights, grids.coords, XC.resolve_functional(xc), False, ncores=1,
                                       plan=pA, print_nelec=False)
    funcs = emb.EmbeddingFunctionals(xc, kedf=None)
    assert funcs.fam_s == 4 and funcs.xc_nadd_ids == [101, 130]        # PBE for the non-additive term
    en, V = emb.eval_embedded(pA, DA, funcs, emb.zero_background(funcs, pA.ngrids), ncores=1)
    assert abs(en['Exc'] - E_ref) < 1e-10
    assert np.abs(V - V_ref).max() < 1e-8


@pytest.mark.parametrize('xc,kedf', [('PBE', 'LC94'), ('LDA', 'TF'), ('BLYP', 'TW02'), ('PBE', ['TF', 'VW'])])
def test_nonadditive_energies_and_the_two_kernels(dimer, xc, kedf):
    pA, pB, pU, DA, DB, bU = (dimer[k] for k in ('pA', 'pB', 'pU', 'DA', 'DB', 'bU'))
    assert np.array_equal(pA.perm, pB.perm) and np.array_equal(pA.perm, pU.perm)
    funcs = emb.EmbeddingFunctionals(xc, kedf=kedf)
    w = pA.weights
    rA, gA = emb.density_on_grid(pA, DA, funcs.nd, 1)
    rB, gB = emb.density_on_grid(pB, DB, funcs.nd, 1)
    bgB = emb.make_background(funcs, rB, gB, w, 1)
    bgA = emb.make_background(funcs, rA, gA, w, 1)
    enA, vA = emb.eval_embedded(pA, DA, funcs, bgB, ncores=1, decompose=True)
    enB, vB = emb.eval_embedded(pB, DB, funcs, bgA, ncores=1, decompose=True)
    ids = XC.resolve_functional(xc)
    gT = gA + gB
    Exc_nadd = (_array_energy(ids, rA + rB, gT, w) - _array_energy(ids, rA, gA, w) - _array_energy(ids, rB, gB, w))
    T_nadd = (_array_energy(funcs.kedf_ids, rA + rB, gT, w, True) - _array_energy(funcs.kedf_ids, rA, gA, w, True)
              - _array_energy(funcs.kedf_ids, rB, gB, w, True))
    for en in (enA, enB):
        assert abs(en['Exc_nadd'] - Exc_nadd) < 2e-9
        assert abs(en['T_nadd'] - T_nadd) < 2e-9
    assert abs(enA['E_sub'] - _array_energy(ids, rA, gA, w)) < 2e-9
    assert abs(bgB.Exc - _array_energy(ids, rB, gB, w)) < 2e-9
    # the subsystem kernel on the basis of the whole system gives the same blocks and energies
    sh_sub = (np.asarray(bU.bfs_atoms)[pU.shell['sh_bf0']] >= 3).astype(np.int64)
    sg = emb.SubsystemGrid(pU, sh_sub)
    enS, vS = emb.eval_subsystems(sg, sg.pack([DA, DB]), funcs, ncores=1)
    vSA, vSB = sg.unpack(vS)
    assert np.abs(vSA - vA).max() < 1e-10
    assert np.abs(vSB - vB).max() < 1e-10
    assert abs(enS['Exc'] - (enA['E_sub'] + enB['E_sub'] + enA['Exc_nadd'])) < 1e-9
    assert abs(enS['T_nadd'] - enA['T_nadd']) < 1e-9
    assert np.allclose(enS['subsystems'][:, 0], [enA['nelec'], enB['nelec']], atol=1e-9)
    assert abs(emb.subsystem_density(sg, sg.pack([DA, DB]), 1) - (rA + rB)).max() < 1e-11
    # the thread count does not change the result at all (the chunk contributions are summed in a fixed order)
    enS2, vS2 = emb.eval_subsystems(sg, sg.pack([DA, DB]), funcs, ncores=2)
    assert enS2['Exc'] == enS['Exc'] and enS2['T_nadd'] == enS['T_nadd'] and np.array_equal(vS2, vS)
    # non-additive potential alone
    _, vN = emb.eval_embedded(pA, DA, funcs, bgB, ncores=1, pot_sub=False)
    f0 = emb.EmbeddingFunctionals(xc, kedf=None)
    _, vsub = emb.eval_embedded(pA, DA, f0, emb.zero_background(f0, pA.ngrids), ncores=1)
    assert np.abs(vA - vN - vsub).max() < 1e-11


@pytest.mark.parametrize('xc', ['TPSS', 'R2SCAN', 'PBE0', 'B3LYP'])
def test_subsystem_kernel_with_meta_gga_and_hybrid_functionals(dimer, xc):
    """The block kernel of subsystem DFT with a meta-GGA or the semilocal part of a hybrid for the
    subsystems (the non-additive functional is then another one) against the kernel of FDE; the cutoff
    of the xc terms of a single subsystem."""
    pA, pB, pU, DA, DB, bU = (dimer[k] for k in ('pA', 'pB', 'pU', 'DA', 'DB', 'bU'))
    funcs = emb.EmbeddingFunctionals(xc, kedf='LC94', hybrid=True)
    assert not funcs.same_xc
    w = pA.weights
    rA, gA = emb.density_on_grid(pA, DA, funcs.nd, 1)
    rB, gB = emb.density_on_grid(pB, DB, funcs.nd, 1)
    enA, vA = emb.eval_embedded(pA, DA, funcs, emb.make_background(funcs, rB, gB, w, 1), ncores=1)
    enB, vB = emb.eval_embedded(pB, DB, funcs, emb.make_background(funcs, rA, gA, w, 1), ncores=1)
    sh_sub = (np.asarray(bU.bfs_atoms)[pU.shell['sh_bf0']] >= 3).astype(np.int64)
    # The two kernels form the densities on the grid in different orders. The r2SCAN potential
    # changes by up to 3.5e-10 when the density matrix changes by one ulp (TPSS: 1e-12, values up to
    # 3.3), so for r2SCAN the kernels agree to that level only.
    tol = 1e-9 if xc == 'R2SCAN' else 1e-10
    for chunks, ncores in ((1, 1), (5, 2), (2048, 3)):      # one chunk, a few, one per leaf; several threads
        sg = emb.SubsystemGrid(pU, sh_sub, chunks=chunks)
        D = sg.pack([DA, DB])
        enS, vS = emb.eval_subsystems(sg, D, funcs, ncores=ncores)
        vSA, vSB = sg.unpack(vS)
        assert np.abs(vSA - vA).max() < tol and np.abs(vSB - vB).max() < tol
        assert abs(enS['E_sub'] - (enA['E_sub'] + enB['E_sub'])) < 1e-9
        assert abs(enS['Exc'] - (enA['E_sub'] + enB['E_sub'] + enA['Exc_nadd'])) < 1e-9
        assert abs(enS['T_nadd'] - enA['T_nadd']) < 1e-9
    enC, vC = emb.eval_subsystems(sg, D, funcs, ncores=2, rho_xc=1e-7)
    assert abs(enC['Exc'] - enS['Exc']) < 1e-5 and np.abs(vC - vS).max() < 1e-4
    assert abs(enC['T_nadd'] - enS['T_nadd']) < 1e-11           # the kinetic functional keeps its own cutoff


# (P86 correlation is left out here: its Perdew-Zunger part has a kink at r_s = 1, which a finite
# difference of the energy does not resolve)
@pytest.mark.parametrize('xc,xc_nadd,kedf', [('PBE', None, 'LC94'), ('BLYP', 'PBE', 'LC94'), ('LDA', None, 'TF'),
                                             ('TPSS', 'PBE', 'APBEK'), ('PBE', 'LDA', 'LLP'), ('PBESOL', None, 'TW02')])
def test_potentials_are_derivatives_of_the_energy(dimer, xc, xc_nadd, kedf):
    pA, pB, pU, DA, DB, bU = (dimer[k] for k in ('pA', 'pB', 'pU', 'DA', 'DB', 'bU'))
    funcs = emb.EmbeddingFunctionals(xc, xc_nadd, kedf)
    rB, gB = emb.density_on_grid(pB, DB, funcs.nd, 1)
    bgB = emb.make_background(funcs, rB, gB, pA.weights, 1)
    rng = np.random.default_rng(5)
    X = rng.standard_normal(DA.shape)
    X = 1e-4 * (X + X.T)

    def energy(D):
        en, _ = emb.eval_embedded(pA, D, funcs, bgB, ncores=1)
        return en['Exc'] + en['T_nadd']

    _, V = emb.eval_embedded(pA, DA, funcs, bgB, ncores=1)
    fd = 0.5 * (energy(DA + X) - energy(DA - X))
    an = float(np.sum(V * X))
    assert abs(fd - an) < 2e-6 * abs(an) + 1e-11
    if funcs.fam_s <= 2:
        sh_sub = (np.asarray(bU.bfs_atoms)[pU.shell['sh_bf0']] >= 3).astype(np.int64)
        sg = emb.SubsystemGrid(pU, sh_sub)
        Y = rng.standard_normal(DB.shape)
        Y = 1e-4 * (Y + Y.T)

        def energy_s(Da, Db):
            en, _ = emb.eval_subsystems(sg, sg.pack([Da, Db]), funcs, ncores=1)
            return en['Exc'] + en['T_nadd']

        _, Vf = emb.eval_subsystems(sg, sg.pack([DA, DB]), funcs, ncores=1)
        VA, VB = sg.unpack(Vf)
        fd = 0.5 * (energy_s(DA + X, DB + Y) - energy_s(DA - X, DB - Y))
        an = float(np.sum(VA * X) + np.sum(VB * Y))
        assert abs(fd - an) < 2e-6 * abs(an) + 1e-11


def test_functional_specifications():
    f = emb.EmbeddingFunctionals('PBE')
    assert f.same_xc and f.nd == 4 and f.kedf_ids == [521]
    f = emb.EmbeddingFunctionals('LDA', kedf='TF')
    assert f.nd == 1
    f = emb.EmbeddingFunctionals('TPSS')
    assert not f.same_xc and f.xc_nadd_ids == [101, 130] and f.fam_s == 4
    assert f.exx == 0.0
    with pytest.raises(NotImplementedError):
        emb.EmbeddingFunctionals('B3LYP')
    with pytest.raises(ValueError):
        emb.EmbeddingFunctionals('PBE', xc_nadd='TPSS')
    # global hybrids (FDE): the semilocal part in the tables, the fraction of exact exchange aside, and
    # the GGA the hybrid is built on for the non-additive term
    f = emb.EmbeddingFunctionals('PBE0', hybrid=True)
    assert f.exx == 0.25 and f.xc_nadd_ids == [101, 130] and not f.same_xc
    assert f.fids_s.tolist() == [101, 130] and f.coefs_s.tolist() == [0.75, 1.0]
    f = emb.EmbeddingFunctionals('B3LYP', hybrid=True)
    assert abs(f.exx - 0.2) < 1e-15 and f.xc_nadd_ids == [106, 131] and len(f.fids_s) == 4
    assert emb.EmbeddingFunctionals('B3LYP', xc_nadd='PBE', hybrid=True).xc_nadd_ids == [101, 130]
    with pytest.raises(ValueError):
        emb.EmbeddingFunctionals('PBE0', xc_nadd='PBE0', hybrid=True)


# ---------------------------------------------------------------------------------------
# Coulomb terms restricted to pairs within subsystems
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def trimer():
    mol, basis = _system(THREE_WATERS)
    aux = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})
    subs = EH.detect_subsystems(mol)
    atom_sub = np.zeros(mol.natoms, dtype=np.int64)
    for I, atoms in enumerate(subs):
        atom_sub[atoms] = I
    bf_sub = atom_sub[np.asarray(basis.bfs_atoms)]
    sh_sub = bf_sub[np.asarray(basis.shell_bfs_offset)]
    rng = np.random.default_rng(0)
    D = rng.standard_normal((basis.bfs_nao, basis.bfs_nao))
    D = D + D.T
    mask = bf_sub[:, None] == bf_sub[None, :]
    return dict(mol=mol, basis=basis, aux=aux, subs=subs, bf_sub=bf_sub, sh_sub=sh_sub, D=np.where(mask, D, 0.0), mask=mask)


def test_subsystem_detection(trimer):
    assert trimer['subs'] == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    mol = Mol(atoms=[THREE_WATERS[i] for i in (0, 3, 1, 4, 2, 5, 6, 7, 8)])
    assert EH.detect_subsystems(mol) == [[0, 2, 4], [1, 3, 5], [6, 7, 8]]


def test_four_center_pairs_within_subsystems(trimer):
    basis, D, mask, sh_sub, bf_sub = (trimer[k] for k in ('basis', 'D', 'mask', 'sh_sub', 'bf_sub'))
    full = jk_4c2e.build_plan(basis, threshold=1e-13)
    J_ref = jk_4c2e.direct_jk(full, D, with_k=False)
    plan = jk_4c2e.build_plan(basis, threshold=1e-13)
    jk_4c2e.restrict_pairs(plan, sh_sub)
    assert plan.npairs < full.npairs
    J = jk_4c2e.direct_jk(plan, D, with_k=False)
    assert np.abs((J - J_ref)[mask]).max() < 1e-10
    assert np.abs(J[~mask]).max() == 0.0
    J_same = jk_4c2e.direct_jk(plan, D, with_k=False, quartets='same')
    J_cross = jk_4c2e.direct_jk(plan, D, with_k=False, quartets='cross')
    assert np.abs(J_same + J_cross - J).max() < 1e-10
    idx = np.flatnonzero(bf_sub == 0)
    D0 = np.zeros_like(D)
    D0[np.ix_(idx, idx)] = D[np.ix_(idx, idx)]
    J0 = jk_4c2e.direct_jk(full, D0, with_k=False)
    assert np.abs(J_same[np.ix_(idx, idx)] - J0[np.ix_(idx, idx)]).max() < 1e-10
    assert np.abs(J_cross[np.ix_(idx, idx)] - (J_ref - J0)[np.ix_(idx, idx)]).max() < 1e-10
    with pytest.raises(ValueError):
        jk_4c2e.direct_jk(full, D, with_k=False, quartets='cross')


@pytest.mark.parametrize('sao', [False, True])
def test_three_center_plan_within_subsystems(trimer, sao):
    basis, aux, D, mask, sh_sub = (trimer[k] for k in ('basis', 'aux', 'D', 'mask', 'sh_sub'))
    df = EH.DensityFit(aux, sao=sao, verbose=False)
    sq = df.schwarz(basis)
    plan_all = df.make_plan(basis, sq, verbose=False)
    plan = df.make_plan(basis, sq, shell_groups=sh_sub, verbose=False)
    assert plan.n_pairs_significant < plan_all.n_pairs_significant
    g_all = df.gamma(plan_all, D)
    g = df.gamma(plan, D)
    assert np.abs(g - g_all).max() < 1e-8 * np.abs(g_all).max()
    c = np.random.default_rng(1).standard_normal(aux.bfs_nao)
    J_all = df.J(plan_all, c)
    J = df.J(plan, c)
    assert np.abs((J - J_all)[mask]).max() < 1e-8 * np.abs(J_all).max()
    assert np.abs(J[~mask]).max() == 0.0


@pytest.mark.parametrize('row_major', [False, True])
def test_fitting_coefficients(trimer, monkeypatch, row_major):
    """The substitutions with the Cholesky factor, for both memory layouts SciPy returns it in."""
    aux = trimer['aux']
    stock = scipy.linalg.cho_factor

    def factorize(a, **options):
        c, lower = stock(a, **options)
        return (np.ascontiguousarray(c) if row_major else np.asfortranarray(c)), lower

    monkeypatch.setattr(scipy.linalg, 'cho_factor', factorize)
    df = EH.DensityFit(aux, verbose=False)
    assert df._factor.flags.f_contiguous and df._lower == row_major
    V = Integrals.mmd_2c2e_symm(aux)
    g = np.random.default_rng(2).standard_normal(aux.bfs_nao)
    c = df.solve(g)
    assert np.abs(V @ c - g).max() < 1e-11 * (np.abs(V) @ np.abs(c)).max()
    assert np.abs(c - np.linalg.solve(V, g)).max() < 1e-6 * np.abs(c).max()


@pytest.mark.parametrize('atoms,basis_name', [(WATER, 'def2-universal-jkfit'), (TWO_WATERS, 'def2-universal-jfit'),
                                              ([["Ag", 0.0, 0.0, 0.0], ["Cl", 0.0, 0.3, 2.28]], 'def2-universal-jfit'),
                                              (WATER, 'def2-TZVP')])
def test_shell_pair_coulomb_metric(atoms, basis_name):
    mol, basis = _system(atoms, basis_name)
    ref = Integrals.rys_2c2e_symm(basis)
    new = Integrals.mmd_2c2e_symm(basis)
    assert np.abs(new - new.T).max() == 0.0
    assert np.abs(new - ref).max() < 1e-10 * np.abs(ref).max()


# ---------------------------------------------------------------------------------------
# Starting density and subsystem molecules
# ---------------------------------------------------------------------------------------
def test_atomic_guess_and_submolecules(trimer):
    mol, basis = trimer['mol'], trimer['basis']
    D = EH.atomic_guess(mol, basis)
    S = Integrals.overlap_mat_symm(basis)
    bf_atoms = np.asarray(basis.bfs_atoms)
    assert np.abs(D[bf_atoms[:, None] != bf_atoms[None, :]]).max() == 0.0       # block-diagonal in the atoms
    for i in range(mol.natoms):
        idx = np.flatnonzero(bf_atoms == i)
        assert abs(np.sum(D[np.ix_(idx, idx)] * S[np.ix_(idx, idx)]) - mol.Zcharges[i]) < 1e-8
    text = EH.basis_blocks(basis.basisSet, {'O', 'H'})
    sub = EH.submolecule(mol, [3, 4, 5], 0, text)
    assert sub.natoms == 3 and sub.nelectrons == 10 and sub.basis.bfs_nao == 25
    assert np.allclose(sub.coordsBohrs, np.asarray(mol.coordsBohrs)[3:6])
    cation = EH.submolecule(mol, [3, 4, 5], 1, text)
    assert cation.nelectrons == 9
    ghosted = EH.submolecule(mol, [3, 4, 5], 0, text, ghost_atoms=[0, 1, 2, 6, 7, 8])
    assert ghosted.natoms == 9 and ghosted.nelectrons == 10 and ghosted.basis.bfs_nao == basis.bfs_nao
    assert list(ghosted.ghost_mask()) == [True] * 3 + [False] * 3 + [True] * 3
    assert abs(EH.nuclear_repulsion(mol) - (EH.nuclear_repulsion(sub) + EH.nuclear_repulsion(
        EH.submolecule(mol, [0, 1, 2, 6, 7, 8], 0, text)) + EH.nuclear_repulsion_between(
        sub, EH.submolecule(mol, [0, 1, 2, 6, 7, 8], 0, text)))) < 1e-10


# ---------------------------------------------------------------------------------------
# AO conventions
# ---------------------------------------------------------------------------------------
def _polynomial(l, terms, norm):
    """Coefficients over PyFock's unit-normalized Cartesian functions of a polynomial of monomials
    x^a y^b z^c that have the norm sqrt((2a-1)!!(2b-1)!!(2c-1)!!)."""
    labels = list(Data.shell_lmn)[Data.shell_lmn_offset[l]:Data.shell_lmn_offset[l] + Data.shell_degen[l]]
    lmn = [tuple(Data.shell_lmn[k]) for k in labels]
    v = np.zeros(len(lmn))
    for c, mono in terms:
        key = (mono.count('x'), mono.count('y'), mono.count('z'))
        v[lmn.index(key)] += c * np.sqrt(np.prod([safe_factorial2(2 * n - 1) for n in key]))
    return v / np.sqrt(norm)


# TURBOMOLE's real spherical functions as it lists them (d0, d1a, d1b, d2a, d2b; f0 ... f3b; g0 ... g4b)
_TURBOMOLE = {
    2: [([(-1, 'xx'), (-1, 'yy'), (2, 'zz')], 12), ([(1, 'xz')], 1), ([(1, 'yz')], 1), ([(1, 'xy')], 1),
        ([(1, 'xx'), (-1, 'yy')], 4)],
    3: [([(2, 'zzz'), (-3, 'xxz'), (-3, 'yyz')], 60), ([(4, 'xzz'), (-1, 'xxx'), (-1, 'xyy')], 40),
        ([(4, 'yzz'), (-1, 'xxy'), (-1, 'yyy')], 40), ([(1, 'xyz')], 1), ([(1, 'xxz'), (-1, 'yyz')], 4),
        ([(1, 'xxx'), (-3, 'xyy')], 24), ([(1, 'yyy'), (-3, 'xxy')], 24)],
    4: [([(3, 'xxxx'), (3, 'yyyy'), (8, 'zzzz'), (6, 'xxyy'), (-24, 'xxzz'), (-24, 'yyzz')], 6720),
        ([(-3, 'xxxz'), (4, 'xzzz'), (-3, 'xyyz')], 168), ([(-3, 'yyyz'), (4, 'yzzz'), (-3, 'xxyz')], 168),
        ([(-1, 'xxxy'), (-1, 'xyyy'), (6, 'xyzz')], 84), ([(1, 'xxxx'), (-1, 'yyyy'), (-6, 'xxzz'), (6, 'yyzz')], 336),
        ([(1, 'xxxz'), (-3, 'xyyz')], 24), ([(1, 'yyyz'), (-3, 'xxyz')], 24), ([(1, 'xxxy'), (-1, 'xyyy')], 12),
        ([(1, 'xxxx'), (1, 'yyyy'), (-6, 'xxyy')], 192)],
}


@pytest.mark.parametrize('l', [2, 3, 4])
def test_turbomole_spherical_functions(l):
    T = np.asarray(Basis.cart2sph(l))
    table = np.array([sign * T[pos] for pos, sign in EH._TM_ORDER[l]])
    ref = np.array([_polynomial(l, terms, norm) for terms, norm in _TURBOMOLE[l]])
    assert np.abs(table - ref).max() < 1e-12


def test_ao_transformations_are_consistent():
    mol, basis = _system(WATER, "def2-TZVP")       # d and f functions on oxygen
    S = Integrals.overlap_mat_symm(basis)
    U = EH.ao_transformation(basis, 'pyfock', True)
    assert np.allclose(U, basis.cart2sph_basis())
    S_sph = EH.convert_ao_matrix(S, basis, 'pyscf', True)
    assert np.allclose(np.diag(S_sph), 1.0, atol=1e-10)
    S_tm = EH.convert_ao_matrix(S, basis, 'turbomole', True)
    assert np.allclose(np.diag(S_tm), 1.0, atol=1e-10)
    assert np.allclose(np.sort(np.linalg.eigvalsh(S_tm)), np.sort(np.linalg.eigvalsh(S_sph)), atol=1e-10)
    S_cart = EH.convert_ao_matrix(S, basis, 'pyscf', False)
    d = np.diag(S_cart)
    lm = np.asarray(basis.bfs_lm)
    assert np.allclose(d[lm <= 1], 1.0, atol=1e-10)
    lmn = np.asarray(basis.bfs_lmn)
    xx = np.flatnonzero((lm == 2) & (lmn.max(axis=1) == 2))
    xy = np.flatnonzero((lm == 2) & (lmn.max(axis=1) == 1))
    assert np.allclose(d[xx], 4.0 * np.pi / 5.0, atol=1e-10)
    assert np.allclose(d[xy], 4.0 * np.pi / 15.0, atol=1e-10)
    with pytest.raises(ValueError):
        EH.ao_transformation(basis, 'turbomole', False)


@pytest.mark.parametrize('cart', [True, False])
def test_ao_matrices_against_pyscf(cart):
    gto = pytest.importorskip('pyscf.gto')
    mol, basis = _system(WATER, "def2-TZVP")
    pmol = gto.M(atom=[[a[0], tuple(a[1:])] for a in WATER], basis='def2-tzvp', cart=cart, unit='Angstrom', verbose=0)
    for name, mat in (('int1e_ovlp', Integrals.overlap_mat_symm(basis)), ('int1e_kin', Integrals.kin_mat_symm(basis)),
                      ('int1e_nuc', Integrals.nuc_mat_symm(basis, mol))):
        ref = pmol.intor(name)
        mine = EH.convert_ao_matrix(mat, basis, 'pyscf', spherical=not cart)
        assert mine.shape == ref.shape
        assert np.abs(mine - ref).max() < 5e-7


# ---------------------------------------------------------------------------------------
# Parallel building blocks
# ---------------------------------------------------------------------------------------
def test_parallel_cholesky_solve():
    """Blocked parallel substitutions with the factor of the fitting metric (stored by rows, as LAPACK's
    upper factor of the column-major view leaves it): the result of SciPy, and the same for every number
    of threads."""
    import numba
    import scipy.linalg
    from pyfock.Integrals.cholesky_helpers import cho_solve_rows
    rng = np.random.default_rng(4)
    for n in (1, 7, 300, 701):
        R = rng.standard_normal((n, n))
        A = R @ R.T + n * np.eye(n)
        ref = scipy.linalg.cho_solve(scipy.linalg.cho_factor(A, lower=True), b := rng.standard_normal(n))
        L = np.ascontiguousarray(A.copy())
        _, info = scipy.linalg.lapack.dpotrf(L.T, lower=0, overwrite_a=1, clean=0)
        assert info == 0
        L[np.triu_indices(n, 1)] = np.nan          # the upper triangle is not read
        results = []
        for nt in (1, 2, 3):
            numba.set_num_threads(min(nt, numba.config.NUMBA_NUM_THREADS))
            for block, chunk, width in ((128, 256, 128), (5, 7, 3)):
                x = cho_solve_rows(L, b, block, chunk, width)
                assert np.abs(x - ref).max() < 1e-12 * np.abs(ref).max()
                results.append((block, x))
        for block in (128, 5):
            xs = [x for blk, x in results if blk == block]
            assert all(np.array_equal(xs[0], x) for x in xs[1:])


def test_blocked_cholesky_factorization():
    """The factorization written out with BLAS calls on blocks (large fitting metrics, where the threaded
    potrf of OpenBLAS fails): LAPACK's factor, by rows in the memory of the matrix, without reading the upper
    triangle, and the index of the first pivot that is not positive."""
    from pyfock.Integrals.cholesky_helpers import cho_factor_rows_blocked, cho_solve_rows
    rng = np.random.default_rng(9)
    for n, block, chunk in ((1, 4, 4), (7, 3, 2), (50, 8, 16), (301, 64, 100), (400, 1024, 2048)):
        R = rng.standard_normal((n, n))
        V = R @ R.T + n * np.eye(n)
        A = V.copy()
        A[np.triu_indices(n, 1)] = np.nan
        assert cho_factor_rows_blocked(A, block=block, chunk=chunk) == 0
        np.testing.assert_allclose(np.tril(A), np.linalg.cholesky(V), atol=1e-12 * n, rtol=0)
        b = rng.standard_normal(n)
        np.testing.assert_allclose(V @ cho_solve_rows(A, b), b, atol=1e-11, rtol=0)
    V = np.diag(np.arange(1.0, 41.0))
    V[25, 25] = -1.0
    assert cho_factor_rows_blocked(V.copy(), block=8, chunk=8) == 26
    with pytest.raises(ValueError):
        cho_factor_rows_blocked(np.asfortranarray(np.ones((3, 4))))


def test_longest_processing_time_assignment():
    """The compiled assignment of work items to threads is the one of the heap-of-tuples formulation."""
    import heapq
    from pyfock.Integrals.df_algo11_helpers import _lpt_bins

    def reference(items, costs, nbins):
        order = np.argsort(-costs, kind='stable')
        heap = [(0.0, b) for b in range(nbins)]
        lists = [[] for _ in range(nbins)]
        for idx in order:
            load, b = heapq.heappop(heap)
            lists[b].append(int(items[idx]))
            heapq.heappush(heap, (load + float(costs[idx]), b))
        ptr = np.zeros(nbins + 1, dtype=np.int64)
        ptr[1:] = np.cumsum([len(x) for x in lists])
        return ptr, np.array([i for x in lists for i in x], dtype=np.int64)

    rng = np.random.default_rng(6)
    for trial in range(40):
        n = int(rng.integers(0, 400))
        nbins = int(rng.integers(1, 40))
        costs = rng.integers(0, 4, n).astype(float) if trial % 2 else rng.random(n)
        items = rng.permutation(2 * n)[:n]
        a, b = reference(items, costs, nbins), _lpt_bins(items, costs, nbins)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_block_one_electron_integrals():
    """Overlap, kinetic-energy, nuclear-attraction and Schwarz blocks of consecutive groups of functions
    (the subsystems of sDFT) against the full-matrix kernels, and the same for every number of threads."""
    import numba
    from pyfock.Integrals.block_one_electron import block_one_electron
    from pyfock.Integrals.schwarz_helpers import eri_4c2e_diag
    mol, basis = _system(THREE_WATERS)
    sub = np.asarray(basis.bfs_atoms) // 3
    ptr = np.concatenate(([0], np.cumsum(np.bincount(sub)))).astype(np.int64)
    S = Integrals.overlap_mat_symm(basis)
    T = Integrals.kin_mat_symm(basis)
    V = Integrals.nuc_mat_symm(basis, mol)
    Q = np.sqrt(np.abs(eri_4c2e_diag(basis)))
    results = []
    for nt in (1, 2, 3):
        numba.set_num_threads(min(nt, numba.config.NUMBA_NUM_THREADS))
        out = block_one_electron(basis, mol, ptr, schwarz_screening=False, ncores=nt)
        results.append(out)
        off = 0
        for I in range(3):
            a, b = int(ptr[I]), int(ptr[I + 1])
            n = b - a
            blocks = [x[off:off + n * n].reshape(n, n) for x in out]
            off += n * n
            for ref, blk in zip((S, T, V, Q), blocks):
                assert np.abs(blk - ref[a:b, a:b]).max() < 1e-13 * max(1.0, np.abs(ref).max())
    for out in results[1:]:
        assert all(np.array_equal(x, y) for x, y in zip(out, results[0]))
    # screened: only the nuclear attraction of pairs with (ij|ij) < 1e-13 is left out
    Sv, Tv, Vv, Qv = block_one_electron(basis, mol, ptr, schwarz_screening=True, ncores=2)
    Vref = results[0][2].copy()
    Vref[Qv * Qv < 1e-13] = 0.0
    assert np.array_equal(Vv, Vref)
