from __future__ import annotations

import numpy as np
from types import SimpleNamespace

from pyfock import Basis
from pyfock import Mol

from .conftest import H2O_XYZ, build_basis, build_h2o_mol


def test_basis_load_api_basic_properties():
    mol = build_h2o_mol()
    basis = build_basis(mol, "def2-SVP")

    assert basis.bfs_nao > 0
    assert basis.totalnprims == sum(basis.nprims)
    assert len(basis.bfs_label) == basis.bfs_nao
    assert len(basis.bfs_lmn) == basis.bfs_nao
    assert len(basis.bfs_atoms) == basis.bfs_nao
    assert len(basis.shell_bfs_offset) == basis.nshells


def test_basis_loadfromfile_matches_load_for_sto3g():
    mol = build_h2o_mol()
    basis_from_file = Basis(
        mol, {"all": Basis.loadfromfile(mol=mol, basis_name=str(H2O_XYZ.parent / "sto-3g.dat"))}
    )
    basis_from_library = Basis(mol, {"all": Basis.load(mol=mol, basis_name="sto-3g")})

    assert basis_from_file.bfs_nao == basis_from_library.bfs_nao
    np.testing.assert_allclose(
        np.asarray(basis_from_file.bfs_contr_prim_norms),
        np.asarray(basis_from_library.bfs_contr_prim_norms),
        atol=1e-12,
        rtol=1e-12,
    )


def test_basis_coordinates_follow_parent_molecule():
    mol = build_h2o_mol()
    basis = build_basis(mol, "def2-TZVP")

    atom_coords = np.asarray(mol.coordsBohrs)
    bfs_coords = np.asarray(basis.bfs_coords)
    bfs_atoms = np.asarray(basis.bfs_atoms, dtype=int)

    np.testing.assert_allclose(bfs_coords, atom_coords[bfs_atoms], atol=1e-12, rtol=0.0)


def test_def2_cd_ecp_is_parsed_and_applied():
    atoms = [["Cd", 0.0, 0.0, -1.49], ["Cd", 0.0, 0.0, 1.49]]
    loader_mol = SimpleNamespace(natoms=2, basisSpecies=["Cd", "Cd"])
    basis_string = Basis.load(mol=loader_mol, basis_name="def2-TZVP")
    mol = Mol(atoms=atoms, basis={"all": basis_string})
    basis = mol.basis

    assert basis.has_ecp
    assert len(basis.ecps) == 2
    assert basis.bfs_nao == 92
    assert mol.Zcharges == [20, 20]
    assert mol.nelectrons == 40
    assert [ecp["ncore"] for ecp in basis.ecps] == [28, 28]
    assert [ecp["local_label"] for ecp in basis.ecps] == ["f", "f"]
    assert set(basis.ecps[0]["projector_terms"]) == {0, 1, 2}


def test_spherical_projection_in_place_matches_the_dense_transformation():
    # an auxiliary basis with d, f and g shells; P = sph2cart_basis() @ cart2sph_basis(), applied blockwise
    mol = build_h2o_mol()
    aux = build_basis(mol, "def2-universal-jfit")
    offsets, sizes, index, projectors = aux.spherical_projector_tables()
    assert sorted(set(sizes.tolist())) == [6, 10, 15]
    s2c, c2s = aux.sph2cart_basis(), aux.cart2sph_basis()
    A = np.random.default_rng(5).standard_normal((aux.bfs_nao, aux.bfs_nao))
    projected = aux.spherical_projection_inplace(A.copy())
    assert np.abs(projected - s2c @ c2s @ A @ c2s.T @ s2c.T).max() < 1e-13
    # a projection: applying it again changes nothing
    assert np.abs(aux.spherical_projection_inplace(projected.copy()) - projected).max() < 1e-13
    # the metric of the density fits: s2c @ (metric in the spherical functions) @ s2c.T, and its diagonal
    S = A + A.T
    dense = s2c @ aux.cart2sph_operator_blockwise(S) @ s2c.T
    assert np.abs(aux.spherical_projection_inplace(S.copy()) - dense).max() < 1e-13
    assert np.abs(aux.spherical_projection_diagonal(S) - np.diag(dense)).max() < 1e-13


def test_one_sided_projection_and_vector_transforms_match_the_dense_matrices():
    mol = build_h2o_mol()
    aux = build_basis(mol, "def2-universal-jfit")
    s2c, c2s = aux.sph2cart_basis(), aux.cart2sph_basis()
    P = s2c @ c2s
    rng = np.random.default_rng(7)
    A = rng.standard_normal((aux.bfs_nao, aux.bfs_nao))
    assert np.abs(aux.spherical_projection_inplace(A.copy(), columns=False) - P @ A).max() < 1e-13
    B = rng.standard_normal((7, aux.bfs_nao))           # e.g. three-center integrals (ij|P), one row per pair
    assert np.abs(aux.spherical_projection_inplace(B.copy(), rows=False) - B @ P.T).max() < 1e-13
    x, X = rng.standard_normal(aux.bfs_nao), rng.standard_normal((aux.bfs_nao, 3))
    y = rng.standard_normal(c2s.shape[0])
    assert np.abs(aux.cart2sph_vector_blockwise(x) - c2s @ x).max() < 1e-13
    assert np.abs(aux.cart2sph_vector_blockwise(X) - c2s @ X).max() < 1e-13
    assert np.abs(aux.sph2cart_vector_blockwise(y) - c2s.T @ y).max() < 1e-13
    W = rng.standard_normal((c2s.shape[0], c2s.shape[0]))
    W = W + W.T
    assert np.abs(aux.sph2cart_dmat_blockwise(W) - c2s.T @ W @ c2s).max() < 1e-12
