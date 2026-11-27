"""
End-to-end tests of frozen-density embedding (:mod:`pyfock.FDE`) and subsystem DFT (:mod:`pyfock.sDFT`).

* Subsystem DFT with one subsystem is Kohn-Sham DFT.
* Freeze-and-thaw FDE and subsystem DFT with two subsystems reach the same energy (they share
  neither the grid kernel nor the Coulomb plans nor the iteration scheme), for both basis
  expansions, with and without density fitting, in Cartesian and spherical functions, with the same
  or a different non-additive functional, and with an effective core potential.
* FDE against an independent implementation (PySCF integrals, LibXC functionals, dense NumPy
  quadrature on the same grid), including the embedding potential matrix; skipped without PySCF
  and pylibxc.
* The pieces of the user interface: energy terms, the embedding potential files and conventions, a
  given environment density, a given grid, charged subsystems, atoms in any order.
* The Harris step (``harris_step``): the Kohn-Sham energy functional of the whole system evaluated once
  on the converged subsystem densities reproduces a Kohn-Sham calculation of the whole system far
  better than the subsystem energy does, in both modules and all their modes.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from pyfock import Basis, DFT, FDE, Grids, Mol, sDFT

WATER = [["O", 0.0, 0.0, 0.117], ["H", 0.0, 0.757, -0.467], ["H", 0.0, -0.757, -0.467]]
TWO_WATERS = list(WATER) + [[s, x + 2.9, y + 0.3, z - 0.2] for s, x, y, z in WATER]
THREE_WATERS = TWO_WATERS + [[s, x - 0.4, y + 3.0, z + 0.5] for s, x, y, z in WATER]


def _system(atoms, basis_name="def2-SVP"):
    mol = Mol(atoms=atoms)
    return mol, Basis(mol, {"all": Basis.load(mol=mol, basis_name=basis_name)})


def _quiet(call):
    with contextlib.redirect_stdout(io.StringIO()):
        return call()


def _fde(mol, basis, active, **options):
    settings = dict(xc='PBE', kedf='LC94', ncores=2, conv_crit=1e-9, gridsLevel=1)
    attributes = {}
    for key in ('isDF', 'sao', 'fat_cycles', 'fat_conv_crit', 'env_dmat', 'grids', 'save_embedding_potential',
                'embedding_potential_file', 'prune_grids', 'save_ao_values', 'harris_step'):
        if key in options:
            attributes[key] = options.pop(key)
    settings.update(options)
    fde = FDE(mol, basis, active, **settings)
    fde.save_embedding_potential = False
    for key, value in attributes.items():
        setattr(fde, key, value)
    _quiet(fde.scf)
    return fde


def _sdft(mol, basis, **options):
    settings = dict(xc='PBE', kedf='LC94', ncores=2, conv_crit=1e-9, gridsLevel=1)
    attributes = {}
    for key in ('isDF', 'sao', 'grids', 'ao_cutoff', 'harris_step'):
        if key in options:
            attributes[key] = options.pop(key)
    settings.update(options)
    s = sDFT(mol, basis, **settings)
    for key, value in attributes.items():
        setattr(s, key, value)
    _quiet(s.scf)
    return s


@pytest.fixture(scope="module")
def dimer():
    return _system(TWO_WATERS)


# ---------------------------------------------------------------------------------------
# Limits and cross-checks
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize('xc', ['PBE', 'LDA'])
def test_one_subsystem_is_kohn_sham_dft(xc):
    mol, basis = _system(WATER)
    s = _sdft(mol, basis, xc=xc, subsystems=[[0, 1, 2]])
    dft = DFT(mol, basis, xc=xc, gridsLevel=1)
    dft.ncores = 2
    dft.conv_crit = 1e-9
    E_ks, _ = _quiet(dft.scf)
    assert s.converged
    assert abs(s.energies['kinetic_nonadditive']) < 1e-12
    assert abs(s.Total_energy - E_ks) < 2e-6      # the two prune the grid with different starting densities


@pytest.mark.parametrize('expansion,isDF,sao,xc,xc_nadd,kedf', [
    ('monomolecular', True, False, 'PBE', None, 'LC94'),
    ('monomolecular', True, True, 'PBE', None, 'LC94'),
    ('monomolecular', False, False, 'PBE', None, 'LC94'),
    ('monomolecular', True, False, 'BLYP', 'PBE', 'TW02'),
    ('monomolecular', True, False, 'LDA', None, 'TF'),
    ('supermolecular', True, False, 'PBE', None, 'LC94'),
    ('supermolecular', False, True, 'PBE', None, 'LC94'),
    # meta-GGAs and global hybrids for the subsystems
    ('monomolecular', True, False, 'TPSS', None, 'LC94'),
    ('monomolecular', False, True, 'R2SCAN', None, 'LC94'),
    ('monomolecular', True, True, 'PBE0', None, 'LC94'),
    ('monomolecular', False, False, 'B3LYP', None, 'LC94'),
    ('supermolecular', True, False, 'PBE0', None, 'LC94'),
    ('supermolecular', False, False, 'B3LYP', 'PBE', 'LC94'),
    ('supermolecular', True, True, 'TPSS', None, 'LC94'),
])
def test_freeze_and_thaw_fde_equals_subsystem_dft(dimer, expansion, isDF, sao, xc, xc_nadd, kedf):
    mol, basis = dimer
    common = dict(xc=xc, xc_nadd=xc_nadd, kedf=kedf, basis_expansion=expansion, isDF=isDF, sao=sao)
    fde = _fde(mol, basis, [0, 1, 2], fat_cycles=10, fat_conv_crit=1e-9, **common)
    s = _sdft(mol, basis, **common)
    assert fde.fat_converged and s.converged
    assert abs(fde.Total_energy - s.Total_energy) < 2e-8
    en = fde.energies
    total = (en['kinetic'] + en['nuclear_attraction'] + en['ecp'] + en['nuclear_repulsion'] + en['coulomb']
             + en['xc_active'] + en['xc_env'] + en['exact_exchange_active'] + en['exact_exchange_env']
             + en['xc_nonadditive'] + en['kinetic_nonadditive'])
    assert abs(total - fde.Total_energy) < 1e-9
    es = s.energies
    assert abs(es['kinetic'] + es['nuclear_attraction_and_ecp'] + es['nuclear_repulsion'] + es['coulomb'] + es['xc']
               + es.get('exact_exchange', 0.0) + es['kinetic_nonadditive'] - s.Total_energy) < 1e-9
    if xc in ('PBE0', 'B3LYP'):
        # the exact exchange of the two molecules, each within its own subsystem
        assert abs(es['exact_exchange'] - en['exact_exchange_active'] - en['exact_exchange_env']) < 1e-5
        assert abs(np.sum(es['exact_exchange_of_subsystems']) - es['exact_exchange']) < 1e-10
    else:
        assert 'exact_exchange' not in es
    # freeze-and-thaw lowers the energy of the initial embedding step
    assert fde.fat_energies[-1] < fde.fat_energies[0]


def test_density_fitting_error_is_the_usual_one(dimer):
    mol, basis = dimer
    with_df = _sdft(mol, basis)
    without = _sdft(mol, basis, isDF=False)
    assert 1e-6 < abs(with_df.Total_energy - without.Total_energy) < 5e-4


def test_three_subsystems_any_atom_order():
    mol, basis = _system(THREE_WATERS)
    ref = _sdft(mol, basis)
    assert ref.nsub == 3 and ref.converged
    order = [0, 3, 6, 1, 4, 7, 2, 5, 8]
    mol2, basis2 = _system([THREE_WATERS[i] for i in order])
    shuffled = _sdft(mol2, basis2)
    assert shuffled.subsystems == [[0, 3, 6], [1, 4, 7], [2, 5, 8]]
    assert abs(shuffled.Total_energy - ref.Total_energy) < 1e-8
    # the density matrix of the whole system, in the given basis, is the sum of the subsystem blocks
    D = shuffled.total_density_matrix()
    from pyfock import Integrals
    S = Integrals.overlap_mat_symm(basis2)
    assert abs(np.sum(D * S) - 30.0) < 1e-8
    for idx, Di in zip(shuffled.bfs_of_subsystem, shuffled.dmats):
        assert np.allclose(D[np.ix_(idx, idx)], Di)
    # explicitly given subsystems: two of the molecules as one subsystem
    merged = _sdft(mol, basis, subsystems=[[0, 1, 2, 3, 4, 5], [6, 7, 8]])
    assert merged.Total_energy < ref.Total_energy          # fewer constraints, lower energy
    # a looser cutoff of the basis functions on the grid changes the energy very little
    assert abs(_sdft(mol, basis, ao_cutoff=1e-7).Total_energy - ref.Total_energy) < 1e-6


def test_thread_count_does_not_change_subsystem_dft():
    """With eight threads the fitting equations are solved in parallel and the grid kernel and the
    one-electron integrals take their work dynamically: the same result as with one thread."""
    atoms = THREE_WATERS + [[s, x + 2.6, y + 2.8, z - 0.6] for s, x, y, z in WATER]
    mol, basis = _system(atoms)
    one = _sdft(mol, basis, ncores=1)
    many = _sdft(mol, basis, ncores=8)
    assert one.converged and many.converged and one.niter == many.niter
    assert abs(many.Total_energy - one.Total_energy) < 1e-9
    for D1, D8 in zip(one.dmats, many.dmats):
        assert np.abs(D1 - D8).max() < 1e-7


def test_subsystems_of_different_size_and_an_effective_core_potential():
    atoms = [["I", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.609]] + [[s, x + 0.3, y + 0.2, z + 4.0] for s, x, y, z in WATER]
    mol, basis = _system(atoms)
    assert basis.has_ecp
    s = _sdft(mol, basis)
    assert s.subsystems == [[0, 1], [2, 3, 4]] and s.converged
    fde = _fde(mol, basis, [2, 3, 4], fat_cycles=10, fat_conv_crit=1e-9)
    assert abs(fde.Total_energy - s.Total_energy) < 5e-8
    assert abs(fde.energies['ecp']) > 1.0


def test_charged_subsystems():
    # hydroxide ... water: 20 electrons. The electron count is taken from the molecule.
    atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.97]] + [[s, x + 0.2, y + 2.6, z + 0.3] for s, x, y, z in WATER]
    mol, basis = _system(atoms)
    mol.nelectrons = 20
    s = _sdft(mol, basis, subsystems=[[0, 1], [2, 3, 4]], charges=[-1, 0])
    assert s.converged
    assert np.allclose(s.energies['electrons_of_subsystems'], [10.0, 10.0], atol=1e-4)
    fde = _fde(mol, basis, [0, 1], charge_active=-1, fat_cycles=10, fat_conv_crit=1e-9)
    assert fde.charge_env == 0 and fde.mol_active.nelectrons == 10
    assert abs(fde.Total_energy - s.Total_energy) < 5e-8
    with pytest.raises(ValueError):
        _sdft(mol, basis, subsystems=[[0, 1], [2, 3, 4]], charges=[0, 0])      # 19 electrons: open shells
    with pytest.raises(ValueError):
        sDFT(mol, basis, subsystems=[[0, 1], [3, 4]])                          # atom 2 is missing


# ---------------------------------------------------------------------------------------
# Harris energy of the converged subsystem densities
# ---------------------------------------------------------------------------------------
def _kohn_sham(mol, basis, xc='PBE', isDF=True, sao=False):
    dft = DFT(mol, basis, xc=xc, gridsLevel=1)
    dft.ncores = 2
    dft.conv_crit = 1e-9
    dft.isDF = isDF
    dft.sao = sao
    return _quiet(dft.scf)[0]


def test_harris_energy_of_one_subsystem_is_its_kohn_sham_energy():
    """At a self-consistent Kohn-Sham density the Harris functional takes the Kohn-Sham energy."""
    mol, basis = _system(WATER)
    s = _sdft(mol, basis, subsystems=[[0, 1, 2]], harris_step=True)
    assert abs(s.Harris_energy - s.Total_energy) < 1e-8
    assert s.energies['harris'] == s.Harris_energy and s.harris['gap'] > 0.1 and s.timings['harris'] > 0.0
    plain = _sdft(mol, basis, subsystems=[[0, 1, 2]])
    assert plain.Harris_energy is None and 'harris' not in plain.energies and plain.harris == {}
    assert abs(plain.Total_energy - s.Total_energy) < 1e-12        # the step changes nothing else


@pytest.mark.parametrize('expansion,isDF,sao,xc,tolerance,fraction', [
    ('monomolecular', True, False, 'PBE', 6e-5, 0.05),
    ('monomolecular', True, True, 'PBE', 6e-5, 0.05),
    ('monomolecular', False, False, 'PBE', 6e-5, 0.05),
    ('supermolecular', True, False, 'PBE', 6e-5, 0.05),
    ('monomolecular', True, False, 'TPSS', 6e-5, 0.05),
    # global hybrids: the exact exchange is a functional of the density matrix, and the sum of the subsystem
    # density matrices is not that of one determinant, so the error is larger (still second order)
    ('monomolecular', False, False, 'PBE0', 8e-4, 0.5),
    ('monomolecular', False, True, 'B3LYP', 8e-4, 0.5),
])
def test_harris_energy_is_close_to_kohn_sham_dft(dimer, expansion, isDF, sao, xc, tolerance, fraction):
    mol, basis = dimer
    s = _sdft(mol, basis, xc=xc, basis_expansion=expansion, isDF=isDF, sao=sao, harris_step=True)
    E_ks = _kohn_sham(mol, basis, xc, isDF, sao)
    assert s.converged
    error = abs(s.Harris_energy - E_ks)
    assert error < tolerance
    assert error < fraction * abs(s.Total_energy - E_ks)             # the subsystem energy is off by 1.5-2.9 mHa
    assert abs(s.harris['functional'] + s.harris['band'] - s.Harris_energy) > 1.0    # the double-counting term
    assert s.harris['gap'] > 0.1


def test_harris_energy_in_fde(dimer):
    mol, basis = dimer
    E_ks = _kohn_sham(mol, basis)
    s = _sdft(mol, basis, harris_step=True)
    # freeze-and-thaw reaches the densities of subsystem DFT, hence the same Harris energy
    relaxed = _fde(mol, basis, [0, 1, 2], fat_cycles=10, fat_conv_crit=1e-9, harris_step=True)
    assert relaxed.fat_converged and abs(relaxed.Harris_energy - s.Harris_energy) < 1e-6
    assert relaxed.energies['harris'] == relaxed.Harris_energy and relaxed.timings['harris'] > 0.0
    # the environment kept at the density of the isolated molecule: a poorer density, still far closer than the FDE energy
    frozen = _fde(mol, basis, [0, 1, 2], harris_step=True)
    plain = _fde(mol, basis, [0, 1, 2])
    assert abs(frozen.Total_energy - plain.Total_energy) < 1e-12 and plain.Harris_energy is None
    assert np.allclose(frozen.embedding_potential, plain.embedding_potential, atol=1e-12)
    assert abs(relaxed.Harris_energy - E_ks) < abs(frozen.Harris_energy - E_ks) < 2e-4
    assert abs(frozen.Harris_energy - E_ks) < 0.1 * abs(frozen.Total_energy - E_ks)
    # both subsystems in the basis of the whole system
    sup = _fde(mol, basis, [0, 1, 2], basis_expansion='supermolecular', fat_cycles=10, fat_conv_crit=1e-9,
               harris_step=True)
    assert abs(sup.Harris_energy - E_ks) < 3e-5
    # one functional for the whole system is needed
    with pytest.raises(NotImplementedError):
        _fde(mol, basis, [0, 1, 2], xc='PBE0', xc_env='PBE', harris_step=True)


def test_harris_energy_any_atom_order_and_an_effective_core_potential():
    mol, basis = _system(THREE_WATERS)
    ref = _sdft(mol, basis, harris_step=True)
    E_ks = _kohn_sham(mol, basis)
    assert abs(ref.Harris_energy - E_ks) < 1.5e-4 and abs(ref.Total_energy - E_ks) > 3e-3
    order = [0, 3, 6, 1, 4, 7, 2, 5, 8]
    mol2, basis2 = _system([THREE_WATERS[i] for i in order])
    assert abs(_sdft(mol2, basis2, harris_step=True).Harris_energy - ref.Harris_energy) < 5e-7
    atoms = [["I", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.609]] + [[s, x + 0.3, y + 0.2, z + 4.0] for s, x, y, z in WATER]
    mol, basis = _system(atoms)
    s = _sdft(mol, basis, harris_step=True)
    E_ks = _kohn_sham(mol, basis)
    assert abs(s.Harris_energy - E_ks) < 6e-4 and abs(s.Harris_energy - E_ks) < 0.15 * abs(s.Total_energy - E_ks)
    fde = _fde(mol, basis, [2, 3, 4], fat_cycles=10, fat_conv_crit=1e-9, harris_step=True)
    assert abs(fde.Harris_energy - s.Harris_energy) < 5e-6


# ---------------------------------------------------------------------------------------
# User interface of FDE
# ---------------------------------------------------------------------------------------
def test_given_environment_density_and_grid(dimer):
    mol, basis = dimer
    plain = _fde(mol, basis, [0, 1, 2])
    assert plain.fat_converged is None and plain.converged
    again = _fde(mol, basis, [0, 1, 2], env_dmat=plain.dmat_env)
    assert abs(again.Total_energy - plain.Total_energy) < 1e-8
    assert 'isolated_environment' in plain.energies and 'isolated_environment' not in again.energies
    cached = _fde(mol, basis, [0, 1, 2], fat_cycles=1, save_ao_values=True)       # basis functions kept on the grid
    assert abs(cached.Total_energy - _fde(mol, basis, [0, 1, 2], fat_cycles=1).Total_energy) < 1e-10
    grids = _quiet(lambda: Grids(mol, level=1, ncores=2))
    npoints = grids.coords.shape[0]
    given = _fde(mol, basis, [0, 1, 2], grids=grids)
    assert given.grids.coords.shape[0] == npoints                     # a given grid is used as it is
    assert abs(given.Total_energy - plain.Total_energy) < 1e-6


def test_meta_gga_subsystems_in_fde(dimer):
    """A meta-GGA for the subsystems; the non-additive term then uses PBE unless told otherwise."""
    mol, basis = dimer
    fde = _fde(mol, basis, [0, 1, 2], xc='TPSS', fat_cycles=5, fat_conv_crit=1e-8)
    assert fde.converged and fde.fat_converged
    assert fde.funcs.xc_nadd_ids == [101, 130]
    en = fde.energies
    total = (en['kinetic'] + en['nuclear_attraction'] + en['ecp'] + en['nuclear_repulsion'] + en['coulomb']
             + en['xc_active'] + en['xc_env'] + en['xc_nonadditive'] + en['kinetic_nonadditive'])
    assert abs(total - fde.Total_energy) < 1e-9
    # the isolated environment through the same kernels is a Kohn-Sham calculation of that molecule
    mol_env, basis_env = _system(TWO_WATERS[3:])
    dft = DFT(mol_env, basis_env, xc='TPSS', gridsLevel=1)
    dft.ncores = 2
    dft.conv_crit = 1e-9
    assert abs(en['isolated_environment'] - _quiet(dft.scf)[0]) < 2e-5      # two different grids


def test_hybrid_functionals_with_density_fitting(dimer):
    """Global hybrids: the exact exchange of each subsystem by density fitting against the four-center
    integrals, a hybrid for the active subsystem only, a given density of a hybrid environment."""
    mol, basis = dimer
    df = _fde(mol, basis, [0, 1, 2], xc='PBE0', fat_cycles=5, fat_conv_crit=1e-9)
    fc = _fde(mol, basis, [0, 1, 2], xc='PBE0', fat_cycles=5, fat_conv_crit=1e-9, isDF=False)
    assert df.converged and df.fat_converged and fc.fat_converged
    en = df.energies
    total = (en['kinetic'] + en['nuclear_attraction'] + en['ecp'] + en['nuclear_repulsion'] + en['coulomb']
             + en['xc_active'] + en['xc_env'] + en['exact_exchange_active'] + en['exact_exchange_env']
             + en['xc_nonadditive'] + en['kinetic_nonadditive'])
    assert abs(total - df.Total_energy) < 1e-9
    for key in ('exact_exchange_active', 'exact_exchange_env'):
        assert en[key] < -1.0 and abs(en[key] - fc.energies[key]) < 5e-5          # def2-universal-jkfit
    assert 1e-6 < abs(df.Total_energy - fc.Total_energy) < 5e-4                    # the Coulomb fit
    # the isolated environment is a hybrid Kohn-Sham calculation of that molecule
    mol_env, basis_env = _system(TWO_WATERS[3:])
    dft = DFT(mol_env, basis_env, xc='PBE0', gridsLevel=1)
    dft.ncores = 2
    dft.conv_crit = 1e-9
    dft.isDF = False
    assert abs(fc.energies['isolated_environment'] - _quiet(dft.scf)[0]) < 2e-5    # two different grids
    # a hybrid for the active subsystem and a GGA for the environment
    mixed = _fde(mol, basis, [0, 1, 2], xc='PBE0', xc_env='PBE')
    assert mixed.energies['exact_exchange_env'] == 0.0 and mixed.energies['exact_exchange_active'] < -1.0
    assert mixed.funcs.xc_nadd_ids == [101, 130] and mixed.funcs.exx == 0.25 and mixed.funcs_env.exx == 0.0
    # a given density of a hybrid environment: its exact exchange is evaluated for the energy
    plain = _fde(mol, basis, [0, 1, 2], xc='PBE0')
    again = _fde(mol, basis, [0, 1, 2], xc='PBE0', env_dmat=plain.dmat_env)
    assert abs(again.Total_energy - plain.Total_energy) < 1e-8
    # the basis functions of all atoms for both subsystems
    sup = _fde(mol, basis, [0, 1, 2], xc='PBE0', basis_expansion='supermolecular', fat_cycles=5, fat_conv_crit=1e-9)
    assert sup.fat_converged and sup.Total_energy < df.Total_energy


def test_hybrid_and_meta_gga_subsystem_dft():
    """Three subsystems with a hybrid (exact exchange of every subsystem by density fitting against the
    four-center integrals) and with a meta-GGA (the cutoff of its evaluation)."""
    mol, basis = _system(THREE_WATERS)
    df = _sdft(mol, basis, xc='PBE0')
    fc = _sdft(mol, basis, xc='PBE0', isDF=False)
    assert df.converged and fc.converged and df.nsub == 3
    ex = df.energies['exact_exchange_of_subsystems']
    assert ex.shape == (3,) and np.all(ex < -1.0) and abs(ex.sum() - df.energies['exact_exchange']) < 1e-10
    assert np.abs(ex - fc.energies['exact_exchange_of_subsystems']).max() < 5e-5       # def2-universal-jkfit
    assert 1e-6 < abs(df.Total_energy - fc.Total_energy) < 1e-3                           # the Coulomb fit
    assert df.funcs.xc_nadd_ids == [101, 130] and df.funcs.exx == 0.25
    # the same molecules in another order
    order = [0, 3, 6, 1, 4, 7, 2, 5, 8]
    mol2, basis2 = _system([THREE_WATERS[i] for i in order])
    assert abs(_sdft(mol2, basis2, xc='PBE0').Total_energy - df.Total_energy) < 1e-8
    # a meta-GGA; its evaluation restricted to where the density of a subsystem is not negligible
    tpss = _sdft(mol, basis, xc='TPSS')
    cut = sDFT(mol, basis, xc='TPSS', kedf='LC94', ncores=2, conv_crit=1e-9, gridsLevel=1)
    cut.rho_cutoff_xc = 1e-6
    _quiet(cut.scf)
    assert tpss.converged and cut.converged and abs(cut.Total_energy - tpss.Total_energy) < 1e-8
    assert 'exact_exchange' not in tpss.energies


def test_environment_density_from_subsystem_dft():
    """The density of the environment from sDFT of the environment alone: with the non-additive
    kinetic energy between its fragments the FDE energy is the energy of the subsystem functional
    of all fragments at the same densities."""
    mol, basis = _system(THREE_WATERS)
    grids = _quiet(lambda: Grids(mol, level=1, ncores=2))
    mol_env, basis_env = _system(THREE_WATERS[3:])
    env = _sdft(mol_env, basis_env, grids=grids)                       # the quadrature of the whole system
    fde = _fde(mol, basis, [0, 1, 2], env_dmat=env.total_density_matrix(), grids=grids)
    assert 'isolated_environment' not in fde.energies
    probe = sDFT(mol, basis, xc='PBE', kedf='LC94', ncores=2, conv_crit=1e-9)
    probe.grids = grids
    probe.dmats_guess = [fde.dmat_active] + list(env.dmats)
    probe.max_cycles = 1                                               # the energy of the given densities
    _quiet(probe.scf)
    assert abs(fde.Total_energy + env.energies['kinetic_nonadditive'] - probe.scf_energies[0]) < 5e-8
    assert probe.scf_energies[0] > _sdft(mol, basis, grids=grids).Total_energy     # all three relaxed: lower


def test_embedding_potential_files_and_conventions(dimer, tmp_path):
    mol, basis = _system(TWO_WATERS, "def2-TZVP")
    name = str(tmp_path / 'embdpot')
    fde = _fde(mol, basis, [0, 1, 2], sao=True, save_embedding_potential=True, embedding_potential_file=name)
    v = fde.embedding_potential
    nao = fde.basis_active.bfs_nao
    assert v.shape == (nao, nao) and np.allclose(v, v.T, atol=1e-10)
    parts = fde.embedding_potential_parts
    assert np.allclose(parts['nuclear'] + parts['coulomb'] + parts['nonadditive'], v)
    # attraction to the nuclei of the environment and repulsion by its electrons nearly cancel
    assert np.abs(v).max() < 0.2 * np.abs(parts['nuclear']).max()
    data = np.load(name + '.npz')
    nsph = fde.basis_active.cart2sph_basis().shape[0]
    assert np.allclose(data['cao'], v)
    assert data['sao'].shape == (nsph, nsph) and data['turbomole'].shape == (nsph, nsph)
    assert np.allclose(data['sao'], fde.embedding_potential_matrix())                 # spherical: the calculation's basis
    assert np.allclose(data['turbomole'], fde.embedding_potential_matrix('turbomole'))
    assert np.allclose(np.linalg.eigvalsh(data['turbomole']), np.linalg.eigvalsh(data['sao']), atol=1e-10)
    assert list(data['atomic_numbers']) == [8, 1, 1] and not data['ghost'].any()
    text = open(name).read().split('\n')
    assert int(text[1]) == nsph
    assert np.allclose(np.loadtxt(name, skiprows=2), data['turbomole'], atol=1e-12)
    assert abs(fde.energies['embedding_potential_expectation'] - np.sum(fde.dmat_active * v)) < 1e-10
    # supermolecular expansion: the potential refers to the basis of all atoms, the environment's as ghosts
    sup = _fde(mol, basis, [0, 1, 2], basis_expansion='supermolecular')
    assert sup.embedding_potential.shape == (basis.bfs_nao, basis.bfs_nao)
    assert list(sup.mol_active.ghost_mask()) == [False] * 3 + [True] * 3


def test_input_checks(dimer):
    mol, basis = dimer
    with pytest.raises(ValueError):
        FDE(mol, basis, [])
    with pytest.raises(ValueError):
        FDE(mol, basis, range(6))
    with pytest.raises(ValueError):
        FDE(mol, basis, [0, 1, 2], basis_expansion='other')
    with pytest.raises(ValueError):
        _fde(mol, basis, [0, 1, 2], xc='PBE0', xc_nadd='PBE0')     # the non-additive term needs an LDA or GGA
    with pytest.raises(ValueError):
        _fde(mol, basis, [0, 1])                        # OH and H3O: open shells without charges
    with pytest.raises(ValueError):
        _sdft(mol, basis, xc='TPSS', xc_nadd='TPSS')    # the same for subsystem DFT


# ---------------------------------------------------------------------------------------
# Independent reference
# ---------------------------------------------------------------------------------------
_PBE = ('gga_x_pbe', 'gga_c_pbe')


def _reference_fde(atoms, active, coords, weights, fat_cycles, cart, xc=_PBE, xc_env=None, xcn=_PBE):
    """FDE with PySCF integrals (exact Coulomb and exchange), LibXC functionals and dense quadrature on the
    given grid. ``xc``/``xc_env``: LibXC names of the functionals of the active subsystem and of the
    environment (a global hybrid brings its fraction of exact exchange of that subsystem), ``xcn``: of the
    non-additive term."""
    import scipy.linalg
    from pyscf import gto, dft, lib
    from pyscf.scf import jk
    import pylibxc

    def functional(names, rho4):
        rho = np.ascontiguousarray(rho4[0])
        sigma = np.ascontiguousarray(rho4[1] ** 2 + rho4[2] ** 2 + rho4[3] ** 2)
        e, vr, vs = np.zeros_like(rho), np.zeros_like(rho), np.zeros_like(rho)
        ok = rho > 1e-13
        for name in names:
            out = pylibxc.LibXCFunctional(name, 'unpolarized').compute({'rho': rho[ok], 'sigma': sigma[ok]})
            e[ok] += out['zk'].ravel() * rho[ok]
            vr[ok] += out['vrho'].ravel()
            vs[ok] += out['vsigma'].ravel()
        return e, vr, vs

    def vmat(ao, vr, vec):
        aow = ao[0] * (0.5 * weights * vr)[:, None]
        for c in range(3):
            aow += ao[1 + c] * (2.0 * weights * vec[c])[:, None]
        m = ao[0].T @ aow
        return m + m.T

    kedf = ('gga_k_lc94',)
    env = [i for i in range(len(atoms)) if i not in active]
    subs = []
    for mine, names in ((active, xc), (env, xc if xc_env is None else xc_env)):
        class Sub:
            pass
        s = Sub()
        s.xc = names
        s.exx = 0.0
        for name in names:
            func = pylibxc.LibXCFunctional(name, 'unpolarized')
            if name.startswith('hyb_'):
                s.exx += func.get_hyb_exx_coef()
        s.mol = gto.M(atom=[[atoms[i][0], tuple(atoms[i][1:4])] for i in mine], basis='def2-svp', cart=cart,
                      unit='Angstrom', verbose=0)
        s.nocc = s.mol.nelectron // 2
        s.S, s.T = s.mol.intor('int1e_ovlp'), s.mol.intor('int1e_kin')
        s.ao = dft.numint.eval_ao(s.mol, coords, deriv=1)
        subs.append(s)
    A, B = subs
    for X, Y in ((A, B), (B, A)):
        X.V_own = X.mol.intor('int1e_nuc')
        X.V_other = np.zeros_like(X.S)
        for Z, R in zip(Y.mol.atom_charges(), Y.mol.atom_coords()):
            with X.mol.with_rinv_origin(R):
                X.V_other -= Z * X.mol.intor('int1e_rinv')
    Enn = gto.M(atom=[[a[0], tuple(a[1:4])] for a in atoms], basis='def2-svp', unit='Angstrom', verbose=0).energy_nuc()

    def rho_of(X, D):
        F = X.ao[0] @ D
        return np.array([np.einsum('gi,gi->g', F, X.ao[0])] + [2.0 * np.einsum('gi,gi->g', F, X.ao[c]) for c in (1, 2, 3)])

    def J(X, Y, D):
        return jk.get_jk((X.mol, X.mol, Y.mol, Y.mol), D, 'ijkl,lk->ij', intor='int2e')

    def exchange(X, D):
        """Exchange matrix of the density of X and the exact-exchange energy of its functional."""
        if X.exx == 0.0:
            return None, 0.0
        K = jk.get_jk((X.mol, X.mol, X.mol, X.mol), D, 'ijkl,jk->il', intor='int2e')
        return K, -0.25 * X.exx * np.sum(D * K)

    def scf(X, Y, D):
        if Y is not None:
            rY = rho_of(Y, Y.D)
            eY, tY = functional(xcn, rY)[0], functional(kedf, rY)[0]
            JY = J(X, Y, Y.D)
            H = X.T + X.V_own + X.V_other
            const = (np.sum(Y.D * (Y.T + Y.V_own + Y.V_other)) + 0.5 * np.sum(Y.D * J(Y, Y, Y.D))
                     + np.dot(weights, functional(Y.xc, rY)[0]) + exchange(Y, Y.D)[1] + Enn)
        else:
            H, const = X.T + X.V_own, X.mol.energy_nuc()
        diis = lib.diis.DIIS()
        E_old = None
        for _ in range(100):
            rX = rho_of(X, D)
            Jx = J(X, X, D)
            eXs, vrXs, vsXs = functional(X.xc, rX)                       # the functional of the subsystem
            F = H + Jx + vmat(X.ao, vrXs, vsXs * rX[1:])
            E = np.sum(D * H) + 0.5 * np.sum(D * Jx) + np.dot(weights, eXs) + const
            K, Ex = exchange(X, D)
            if K is not None:
                F = F - 0.5 * X.exx * K
                E += Ex
            vemb = None
            if Y is not None:
                rT = rX + rY
                eT, vrT, vsT = functional(xcn, rT)
                eX, vrX, vsX = functional(xcn, rX)                       # the non-additive functional
                tT, kvrT, kvsT = functional(kedf, rT)
                tX, kvrX, kvsX = functional(kedf, rX)
                Vn = vmat(X.ao, vrT - vrX + kvrT - kvrX, (vsT + kvsT) * rT[1:] - (vsX + kvsX) * rX[1:])
                E += np.sum(D * JY) + np.dot(weights, eT - eX - eY) + np.dot(weights, tT - tX - tY)
                F = F + JY + Vn
                vemb = X.V_other + JY + Vn
            if E_old is not None and abs(E - E_old) < 1e-10:
                break
            E_old = E
            err = F @ D @ X.S
            eps, C = scipy.linalg.eigh(diis.update(F, err - err.T), X.S)
            D = 2.0 * C[:, :X.nocc] @ C[:, :X.nocc].T
        return D, E, vemb

    def guess(X):
        eps, C = scipy.linalg.eigh(X.T + X.V_own, X.S)
        return 2.0 * C[:, :X.nocc] @ C[:, :X.nocc].T

    B.D, _, _ = scf(B, None, guess(B))
    A.D, E, vemb = scf(A, B, guess(A))
    for _ in range(fat_cycles):
        B.D, _, _ = scf(B, A, B.D)
        A.D, E, vemb = scf(A, B, A.D)
    return E, vemb


@pytest.mark.parametrize('sao,fat_cycles', [(False, 0), (True, 2)])
def test_against_independent_implementation(dimer, sao, fat_cycles):
    pytest.importorskip('pyscf')
    pytest.importorskip('pylibxc')
    mol, basis = dimer
    fde = _fde(mol, basis, [0, 1, 2], isDF=False, sao=sao, fat_cycles=fat_cycles, fat_conv_crit=1e-10, conv_crit=1e-10)
    E_ref, v_ref = _reference_fde(TWO_WATERS, [0, 1, 2], np.asarray(fde.grids.coords), np.asarray(fde.grids.weights),
                                  fat_cycles, cart=not sao)
    assert abs(fde.Total_energy - E_ref) < 5e-8
    v = fde.embedding_potential_matrix('pyscf', spherical=sao)
    assert v.shape == v_ref.shape
    assert np.abs(v - v_ref).max() < 2e-6


@pytest.mark.parametrize('xc,xc_env,sao,fat_cycles', [('PBE0', None, False, 0), ('PBE0', None, True, 2),
                                                      ('PBE0', 'PBE', False, 2), ('B3LYP', 'BLYP', False, 0)])
def test_hybrid_functionals_against_independent_implementation(dimer, xc, xc_env, sao, fat_cycles):
    """Global hybrids for the subsystems: exact exchange within each hybrid subsystem, the non-additive
    term with the GGA the hybrid is built on."""
    pytest.importorskip('pyscf')
    pytest.importorskip('pylibxc')
    libxc = {'PBE0': ('hyb_gga_xc_pbeh',), 'B3LYP': ('hyb_gga_xc_b3lyp',), 'PBE': _PBE, 'BLYP': ('gga_x_b88', 'gga_c_lyp')}
    mol, basis = dimer
    fde = _fde(mol, basis, [0, 1, 2], xc=xc, xc_env=xc_env, isDF=False, sao=sao, fat_cycles=fat_cycles,
               fat_conv_crit=1e-10, conv_crit=1e-10)
    xcn = libxc['BLYP'] if xc == 'B3LYP' else _PBE
    assert fde.funcs.xc_nadd_ids == ([106, 131] if xc == 'B3LYP' else [101, 130])
    E_ref, v_ref = _reference_fde(TWO_WATERS, [0, 1, 2], np.asarray(fde.grids.coords), np.asarray(fde.grids.weights),
                                  fat_cycles, cart=not sao, xc=libxc[xc],
                                  xc_env=None if xc_env is None else libxc[xc_env], xcn=xcn)
    assert abs(fde.Total_energy - E_ref) < 5e-8
    v = fde.embedding_potential_matrix('pyscf', spherical=sao)
    assert np.abs(v - v_ref).max() < 2e-6
