from __future__ import annotations

import numpy as np
import pytest

from pyfock import DFT, Integrals, Mol

from .conftest import build_basis, build_h2o_mol


def test_molecule_from_xyz_has_expected_basic_properties():
    mol = build_h2o_mol()

    assert mol.success is True
    assert mol.natoms == 3
    assert mol.charge == 0
    assert mol.atomicSpecies == ["o", "h", "h"]
    assert mol.Zcharges == [8, 1, 1]
    assert mol.coords.shape == (3, 3)
    assert mol.coordsBohrs.shape == (3, 3)


def test_molecule_from_atoms_matches_xyz_geometry():
    mol_from_file = build_h2o_mol()
    atoms = [[sym, *coord] for sym, coord in zip(mol_from_file.atomicSpecies, mol_from_file.coords.tolist())]
    mol_from_atoms = Mol(atoms=atoms)

    assert mol_from_atoms.natoms == mol_from_file.natoms
    assert mol_from_atoms.atomicSpecies == mol_from_file.atomicSpecies
    np.testing.assert_allclose(mol_from_atoms.coords, mol_from_file.coords, atol=1e-12, rtol=0.0)


def test_default_basis_falls_back_to_def2_svp_when_sto3g_is_missing():
    atoms = [
        ["Pb", 0.0, 0.0, 0.0],
        ["H", 0.999, 0.999, 0.999],
        ["H", 0.999, -0.999, -0.999],
        ["H", -0.999, 0.999, -0.999],
        ["H", -0.999, -0.999, 0.999],
    ]
    mol = Mol(atoms=atoms)

    assert mol.success is True
    assert mol.basis.has_ecp
    assert mol.basis.ecps[0]["symbol"] == "Pb"
    assert mol.basis.ecps[0]["ncore"] == 60
    assert mol.Zcharges[0] == 22
    assert mol.nelectrons == 26


def test_element_numbers_see_through_ghost_atoms_and_ecps():
    """``Zcharges`` is the charge the electrons see; ``element_numbers`` is the element at the site."""
    mol = Mol(atoms=[["O", 0.0, 0.0, 0.0], ["Ghost-H", 0.0, 0.0, 1.0], ["Gh-C", 1.0, 0.0, 0.0]])
    assert mol.ghost_mask().tolist() == [False, True, True]
    assert list(mol.Zcharges) == [8, 0, 0]
    assert mol.element_numbers().tolist() == [8, 1, 6]
    assert mol.nelectrons == 8

    iodide = Mol(atoms=[["I", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.61]])
    build_basis(iodide, "def2-SVP")                      # applies the 28-electron ECP of iodine
    assert list(iodide.Zcharges) == [25, 1]
    assert iodide.element_numbers().tolist() == [53, 1]


def test_molecule_dipole_helpers_are_consistent():
    mol = build_h2o_mol()
    basis = build_basis(mol, "def2-SVP")
    dipole_matrix = Integrals.dipole_moment_mat_symm(basis)
    density = np.eye(basis.bfs_nao)

    nuc = mol.get_nuc_dip_moment()
    elec = mol.get_elec_dip_moment(dipole_matrix, density)
    total = mol.get_dipole_moment(dipole_matrix, density)

    np.testing.assert_allclose(total, nuc - elec, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("arguments, allowed", [
    (dict(multiplicity=2), "multiplicity 1, 3, 5"),                 # 8 electrons cannot be a doublet
    (dict(unpaired_electrons=1), "unpaired_electrons 0, 2, 4"),
    (dict(charge=1, multiplicity=1), "multiplicity 2, 4, 6"),
    (dict(multiplicity=11), "multiplicity 1, 3, 5"),                # more unpaired electrons than electrons
    (dict(multiplicity=3, unpaired_electrons=1), "multiplicity"),
])
def test_impossible_spin_states_are_errors(arguments, allowed):
    with pytest.raises(ValueError, match=allowed):
        Mol(atoms=[["C", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 1.1], ["H", 0.0, 1.0, -0.4]], **arguments).spin_state()


def test_default_spin_states():
    def spin(atoms, **arguments):
        return Mol(atoms=atoms, **arguments).spin_state()[:2]

    water = [["O", 0.0, 0.0, 0.1173], ["H", 0.0, 0.7572, -0.4692], ["H", 0.0, -0.7572, -0.4692]]
    assert spin(water) == (5, 5)
    assert spin(water, charge=1) == (5, 4)                          # odd number of electrons: doublet
    assert spin(water, multiplicity=3) == spin(water, unpaired_electrons=2) == (6, 4)
    assert spin([["N", 0.0, 0.0, 0.0]]) == (5, 2)                   # single atoms: ground state
    assert spin([["Cr", 0.0, 0.0, 0.0]]) == (15, 9)
    assert spin([["N", 0.0, 0.0, 0.0]], charge=1) == (4, 2)


@pytest.mark.parametrize("arguments, settings, message", [
    (dict(multiplicity=3), dict(spin_polarized=False), "spin_polarized"),
    (dict(multiplicity=3), dict(atomic_moments=[1.0]), "atomic_moments"),
    (dict(), dict(atomic_moments=[1.0, 1.0]), "atomic_moments"),
])
def test_contradictory_spin_settings_are_errors(arguments, settings, message):
    mol = Mol(atoms=[["O", 0.0, 0.0, 0.0], ["O", 0.0, 0.0, 1.2]], **arguments)
    dft = DFT(mol, build_basis(mol, "def2-SVP"), xc="PBE")
    for name, value in settings.items():
        setattr(dft, name, value)
    with pytest.raises(ValueError, match=message):
        dft.scf()
