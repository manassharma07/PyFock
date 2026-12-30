"""PySCF reference for short/h2o_pbe_sao_svp_localization and short/benzene_pbe_cao_svp_localization.

PBE DFT with def2-SVP, in spherical AOs (SAO) for water and in Cartesian AOs (CAO) for benzene; the occupied orbitals of water and
the occupied valence orbitals of benzene, localized by Boys, Pipek-Mezey (Mulliken and Loewdin charges) and
Edmiston-Ruedenberg (density fitting with def2-universal-jkfit in spherical AOs).

The integrals are PySCF's. The best rotation of the orbitals is found by a general optimizer (BFGS on all rotation angles
together, from several random starting points), not by rotations of pairs as in PyFock.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # before NumPy: threads only slow down such small matrices

import numpy as np
import scipy.linalg
import scipy.optimize
from pyscf import df, dft, gto

MOLECULES = {
    "h2o": ("""
O   1.5317501102751168   0.005922000426339914   -0.12088000870249964
H   0.5759680414656068  -0.005249000377890358    0.024966001797376243
H   1.9062491372363866  -0.037561002704125934    0.7632180549462737
""", False, 0),
    "benzene": ("""
C   1.3970000000   0.0000000000   0.0000000000
C   0.6985000000   1.2098371583   0.0000000000
C  -0.6985000000   1.2098371583   0.0000000000
C  -1.3970000000   0.0000000000   0.0000000000
C  -0.6985000000  -1.2098371583   0.0000000000
C   0.6985000000  -1.2098371583   0.0000000000
H   2.4810000000   0.0000000000   0.0000000000
H   1.2405000000   2.1486091197   0.0000000000
H  -1.2405000000   2.1486091197   0.0000000000
H  -2.4810000000   0.0000000000   0.0000000000
H  -1.2405000000  -2.1486091197   0.0000000000
H   1.2405000000  -2.1486091197   0.0000000000
""", True, 6),
}


def vectors(mol, C, auxiliary="def2-universal-jkfit"):
    """For every scheme the arrays v[x, i, j]; the functional is the sum of v[x, i, i]^2."""
    S = mol.intor("int1e_ovlp")
    atoms = [slice(*a[2:]) for a in mol.aoslice_by_atom()]
    # The functions of every shell are orthogonalized first, which matters for Cartesian ones only
    first, root = np.zeros_like(S), np.zeros_like(S)
    ends = mol.ao_loc_nr()
    for a, b in zip(ends[:-1], ends[1:]):
        e, U = np.linalg.eigh(S[a:b, a:b])
        root[a:b, a:b] = (U * np.sqrt(e)) @ U.T
        first[a:b, a:b] = (U / np.sqrt(e)) @ U.T
    e, U = np.linalg.eigh(first @ S @ first)
    SC, XC = S @ C, (U * np.sqrt(e)) @ U.T @ root @ C
    mulliken = np.array([0.5 * (C[a].T @ SC[a] + SC[a].T @ C[a]) for a in atoms])
    lowdin = np.array([XC[a].T @ XC[a] for a in atoms])
    # spherical auxiliary functions with the Cartesian ones of the orbitals: transform by hand
    aux = df.addons.make_auxmol(mol, auxiliary)
    ints = np.einsum("mnP,mi,nj->Pij", df.incore.aux_e2(mol, aux, "int3c2e"), C, C, optimize=True)
    metric = aux.intor("int2c2e")
    if mol.cart:
        T = aux.cart2sph_coeff()
        ints, metric = np.einsum("PQ,Pij->Qij", T, ints, optimize=True), T.T @ metric @ T
    L = np.linalg.cholesky(metric)
    repulsion = scipy.linalg.solve_triangular(L, ints.reshape(len(ints), -1), lower=True).reshape(ints.shape)
    dipoles = np.einsum("xmn,mi,nj->xij", mol.intor("int1e_r"), C, C, optimize=True)
    return {"Boys": dipoles, "Mulliken": mulliken, "Loewdin": lowdin, "Repulsion": repulsion}


def maximum(v, starts=6, seed=1):
    """The largest sum of v[x, i, i]^2 over the rotations of the orbitals."""
    n = v.shape[1]
    lower = np.tril_indices(n, -1)

    def rotation(angles):
        K = np.zeros((n, n))
        K[lower] = angles
        return K - K.T

    def value(angles, w):
        X = rotation(angles)
        R = scipy.linalg.expm(X)
        wR = np.einsum("xij,ja->xia", w, R, optimize=True)
        diagonal = np.einsum("xia,ia->xa", wR, R, optimize=True)
        slope = scipy.linalg.expm_frechet(X.T, 4.0 * np.einsum("xia,xa->ia", wR, diagonal), compute_expm=False)
        return -np.sum(diagonal**2), -(slope - slope.T)[lower]

    rng = np.random.default_rng(seed)
    found = []
    for _ in range(starts):
        Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
        w = np.einsum("xij,ia,jb->xab", v, Q, Q, optimize=True)
        found.append(-scipy.optimize.minimize(value, np.zeros(len(lower[0])), args=(w,), jac=True, method="BFGS",
                                              options={"gtol": 1e-7, "maxiter": 2000}).fun)
    return max(found)


if __name__ == "__main__":
    for name, (atoms, cart, cores) in MOLECULES.items():
        mol = gto.M(atom=atoms, basis="def2-SVP", cart=cart, verbose=0)
        mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jfit")
        mf.xc = "101,130"  # PBE
        mf.grids.level = 3
        mf.conv_tol = 1e-12
        mf.max_cycle = 100
        print(f"{name}: total energy (Ha) = {mf.kernel():.10f}")
        C = mf.mo_coeff[:, mf.mo_occ > 0][:, cores:]
        v = vectors(mol, C)
        r2 = np.einsum("mn,mi,ni->", mol.intor("int1e_r2"), C, C, optimize=True)
        print(f"  Boys: sum of the orbital spreads (Bohr^2) = {r2 - maximum(v['Boys']):.8f}")
        print(f"  Pipek-Mezey: sum of squared Mulliken charges = {maximum(v['Mulliken']):.8f}")
        print(f"  Pipek-Mezey: sum of squared Loewdin charges = {maximum(v['Loewdin']):.8f}")
        print(f"  Edmiston-Ruedenberg: sum of the self-repulsion (Ha) = {maximum(v['Repulsion']):.8f}", flush=True)
