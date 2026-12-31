"""PySCF reference for short/h2o_mp2_sao_svp, short/h2o_cation_mp2_cao_svp, short/h2o_ccsd_t_sao_svp,
short/h2o_ccsd_t_cao_svp_no_df, short/h2o_ccsd_t_sao_tzvp_fno, short/hi_ccsd_t_sao_svp_ecp and
short/benzene_ccsd_t_sao_svp.

Hartree-Fock, and the density-fitted MP2, CCSD and CCSD(T) correlation energies with spherical auxiliary functions, for
spherical (SAO) or Cartesian (CAO) orbital basis functions. The MP2 energies and the frozen natural orbitals are calculated from
their definitions with einsum; PySCF's coupled cluster takes the fitted integrals from the same vectors.
"""
from pathlib import Path

import numpy as np
import scipy.linalg
from pyscf import cc, df, gto, scf
import pyscf.cc.dfccsd

WATER = """
O   1.5317501102751168   0.005922000426339914   -0.12088000870249964
H   0.5759680414656068  -0.005249000377890358    0.024966001797376243
H   1.9062491372363866  -0.037561002704125934    0.7632180549462737
"""
HI = """
H   0.0000000000   0.0000000000   0.0000000000
I   0.0000000000   0.0000000000   1.6090000000
"""
BENZENE = """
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
"""


BASIS_SETS = Path(__file__).resolve().parents[2] / "pyfock" / "BasisSets"


def turbomole_basis(filename, element):
    """A basis set of PyFock's library in PySCF's format (PySCF has no def2 set for MP2 fitting for iodine)."""
    lines = iter((BASIS_SETS / filename).read_text(encoding="utf-8").splitlines())
    next(line for line in lines if line.split()[:1] == [element])
    shells = []
    for line in lines:
        words = line.split()
        if words[:1] == ["*"]:
            if shells:
                return shells
        elif words:
            shells.append(["spdfghi".index(words[1])] + [[float(x.replace("D", "E")) for x in next(lines).split()[:2]]
                                                         for _ in range(int(words[0]))])


def hartree_fock(atom, basis, cart=False, charge=0, fitted=True, **options):
    mol = gto.M(atom=atom, basis=basis, cart=cart, charge=charge, spin=charge % 2, verbose=0, **options)
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-7
    mf.kernel()
    print(f"  Hartree-Fock energy {mf.e_tot:.10f}")
    return mf


def fitted_vectors(mol, auxbasis):
    """L^-1 (P|mu nu) for the pairs mu >= nu, with spherical auxiliary functions also if the orbitals are Cartesian."""
    aux = df.addons.make_auxmol(mol, auxbasis)
    aux.cart = False
    aux.build(False, False)
    metric = aux.intor("int2c2e_sph")
    if mol.cart:
        cartesian = aux.copy()
        cartesian.cart = True
        ints = df.incore.aux_e2(mol, cartesian, intor="int3c2e_cart") @ aux.cart2sph_coeff(normalized="sp")
    else:
        ints = df.incore.aux_e2(mol, aux, intor="int3c2e_sph")
    pairs = ints[np.tril_indices(mol.nao)]
    return scipy.linalg.solve_triangular(scipy.linalg.cholesky(metric, lower=True), pairs.T, lower=True)


def over_orbitals(vectors, left, right):
    nao = left.shape[0]
    square = np.zeros((vectors.shape[0], nao, nao))
    rows, cols = np.tril_indices(nao)
    square[:, rows, cols] = square[:, cols, rows] = vectors
    return np.einsum("Pmn,mi,na->Pia", square, left, right, optimize=True)


def mp2(mf, vectors, frozen):
    """Same-spin and opposite-spin MP2 energies."""
    closed = np.ndim(mf.mo_occ) == 1
    spins = [(mf.mo_coeff, mf.mo_energy, mf.mo_occ)] * 2 if closed else list(zip(mf.mo_coeff, mf.mo_energy, mf.mo_occ))
    parts = []
    for C, e, occ in spins:
        nocc = int(np.count_nonzero(occ > 0))
        parts.append((over_orbitals(vectors, C[:, frozen:nocc], C[:, nocc:]), e[frozen:nocc], e[nocc:]))

    def energy(one, two, exchange):
        (B1, o1, v1), (B2, o2, v2) = one, two
        g = np.einsum("Pia,Pjb->iajb", B1, B2, optimize=True)
        t = g / (o1[:, None, None, None] - v1[None, :, None, None] + o2[None, None, :, None] - v2)
        return np.sum(t * (g - g.transpose(0, 3, 2, 1))) if exchange else np.sum(t * g)
    same = 0.5 * (energy(parts[0], parts[0], True) + energy(parts[1], parts[1], True))
    opposite = energy(parts[0], parts[1], False)
    print(f"  MP2 same-spin {same:.10f}  opposite-spin {opposite:.10f}  correlation {same + opposite:.10f}"
          f"  total {mf.e_tot + same + opposite:.10f}")
    return same + opposite


def coupled_cluster(mf, auxbasis, vectors, frozen, mo_coeff=None, correction=0.0):
    solver = cc.dfccsd.RCCSD(mf, frozen=frozen, mo_coeff=mo_coeff)
    solver.with_df = df.DF(mf.mol, auxbasis)
    solver.with_df._cderi = vectors
    solver.conv_tol = 1e-10
    solver.conv_tol_normt = 1e-8
    solver.max_cycle = 100
    solver.kernel()
    triples = solver.ccsd_t()
    print(f"  CCSD correlation {solver.e_corr:.10f}  (T) {triples:.10f}  T1 {solver.get_t1_diagnostic():.6f}"
          f"  CCSD(T) total {mf.e_tot + solver.e_corr + triples + correction:.10f}")


def natural_orbitals(mf, vectors, frozen, threshold):
    """Coefficients with natural virtual orbitals that diagonalize the Fock matrix, and the number of those to keep."""
    nocc = mf.mol.nelectron // 2
    C, e = mf.mo_coeff, mf.mo_energy
    B = over_orbitals(vectors, C[:, frozen:nocc], C[:, nocc:])
    g = np.einsum("Pia,Pjb->ijab", B, B, optimize=True)
    o, v = e[frozen:nocc], e[nocc:]
    t = g / (o[:, None, None, None] + o[None, :, None, None] - v[None, None, :, None] - v)
    density = 2 * np.einsum("ijac,ijbc->ab", t, 2 * t - t.transpose(0, 1, 3, 2), optimize=True)
    occupations, U = np.linalg.eigh(density)
    U, occupations = U[:, ::-1], occupations[::-1]
    keep = int(np.count_nonzero(occupations > threshold))
    for part in (slice(0, keep), slice(keep, None)):
        U[:, part] = U[:, part] @ np.linalg.eigh(U[:, part].T @ (v[:, None] * U[:, part]))[1]
    U_keep = U[:, :keep]
    energies = np.einsum("ap,a,ap->p", U_keep, v, U_keep)
    g = np.einsum("Pia,ap,Pjb,bq->ijpq", B, U_keep, B, U_keep, optimize=True)
    t = g / (o[:, None, None, None] + o[None, :, None, None] - energies[None, None, :, None] - energies)
    small = np.sum(t * (2 * g - g.transpose(0, 1, 3, 2)))
    print(f"  {keep} of {len(v)} virtual orbitals kept")
    return np.hstack([C[:, :nocc], C[:, nocc:] @ U]), nocc + keep, small


print("h2o_mp2_sao_svp, h2o_ccsd_t_sao_svp")
mf = hartree_fock(WATER, "def2-SVP")
B = fitted_vectors(mf.mol, "def2-svp-ri")
mp2(mf, B, 1)
coupled_cluster(mf, "def2-svp-ri", B, 1)

print("h2o_cation_mp2_cao_svp")
mf = hartree_fock(WATER, "def2-SVP", cart=True, charge=1)
mp2(mf, fitted_vectors(mf.mol, "def2-svp-ri"), 0)

print("h2o_ccsd_t_cao_svp_no_df")
mf = hartree_fock(WATER, "def2-SVP", cart=True, fitted=False)
B = fitted_vectors(mf.mol, "def2-svp-ri")
mp2(mf, B, 0)
coupled_cluster(mf, "def2-svp-ri", B, 0)

print("h2o_ccsd_t_sao_tzvp_fno")
mf = hartree_fock(WATER, "def2-TZVP")
B = fitted_vectors(mf.mol, "def2-tzvpp-ri")
full = mp2(mf, B, 1)
C, last, small = natural_orbitals(mf, B, 1, 3e-5)
print(f"  MP2 correction {full - small:.10f}")
coupled_cluster(mf, "def2-tzvpp-ri", B, [0] + list(range(last, C.shape[1])), C, full - small)

print("hi_ccsd_t_sao_svp_ecp")
mf = hartree_fock(HI, "def2-SVP", ecp={"I": "def2-SVP"})
aux = {element: turbomole_basis("def2-svp-rifit.1.tm", element.lower()) for element in ("H", "I")}
B = fitted_vectors(mf.mol, aux)
mp2(mf, B, 9)
coupled_cluster(mf, aux, B, 9)

print("benzene_ccsd_t_sao_svp")
mf = hartree_fock(BENZENE, "def2-SVP")
B = fitted_vectors(mf.mol, "def2-svp-ri")
mp2(mf, B, 6)
coupled_cluster(mf, "def2-svp-ri", B, 6)
