"""PySCF reference for short/h2o_pbe_sao_svp_charges, short/ch3_radical_pbe_sao_svp_charges and
short/hi_pbe_sao_svp_ecp_charges.

PBE DFT with def2-SVP in spherical AOs (SAO); Mulliken, Loewdin and Bader charges, with the spin populations of the radical.

The Bader charges are calculated here in a way that has nothing in common with PyFock's: along every ray of a Lebedev grid
around a nucleus the ends of the basin are located by bisection, and the density is integrated between them with Gauss-Legendre
quadrature. Whether a point belongs to the basin is decided by following the gradient of the density in small steps
of fixed length. This takes about a minute.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # before NumPy: threads only slow down such small matrices

import numpy as np
from pyscf import dft, gto

# Geometry, 2S, and for every atom the distance (Bohr) from which a path is taken to end there. The density of the valence
# electrons of iodine has its maximum on a shell around the nucleus.
MOLECULES = {
    "h2o": ("""
O   1.5317501102751168   0.005922000426339914   -0.12088000870249964
H   0.5759680414656068  -0.005249000377890358    0.024966001797376243
H   1.9062491372363866  -0.037561002704125934    0.7632180549462737
""", 0, (0.5, 0.15, 0.15)),
    "ch3": ("""
C   0.0000000000   0.0000000000   0.0000000000
H   1.0790000000   0.0000000000   0.0000000000
H  -0.5395000000   0.9344410000   0.0000000000
H  -0.5395000000  -0.9344410000   0.0000000000
""", 1, (0.5, 0.15, 0.15, 0.15)),
    "hi": ("""
H   0.0000000000   0.0000000000   0.0000000000
I   0.0000000000   0.0000000000   1.6090000000
""", 0, (0.15, 1.0)),
}


class Density:
    """The density of the electrons of every spin (one array for a closed shell), from the occupied orbitals."""

    def __init__(self, mf):
        self.mol = mf.mol
        if np.ndim(mf.mo_occ) == 1:
            self.orbitals, self.occupation = [mf.mo_coeff[:, mf.mo_occ > 0]], 2.0
        else:
            self.orbitals, self.occupation = [mf.mo_coeff[s][:, mf.mo_occ[s] > 0] for s in (0, 1)], 1.0

    def values(self, points):
        ao = self.mol.eval_gto("GTOval_sph", points)
        return self.occupation * np.array([np.sum((ao @ C) ** 2, axis=1) for C in self.orbitals])

    def direction(self, points):
        ao = self.mol.eval_gto("GTOval_sph_deriv1", points)
        g = 0.0
        for C in self.orbitals:
            psi = ao[0] @ C
            g = g + np.stack([np.einsum("pi,pi->p", ao[1 + c] @ C, psi) for c in range(3)], axis=1)
        return g / np.maximum(np.linalg.norm(g, axis=1), 1e-300)[:, None]


def basin(density, nuclei, radii, points, step=0.03):
    """The nucleus at the end of the path of steepest ascent: fourth-order Runge-Kutta with fixed steps."""
    y = points.copy()
    result = np.full(len(y), -1)
    active = np.arange(len(y))
    for _ in range(2000):
        distance = np.linalg.norm(y[active][:, None] - nuclei[None], axis=2)
        inside = distance < np.array(radii)
        hit = inside.any(axis=1)
        result[active[hit]] = np.argmax(inside[hit], axis=1)
        active = active[~hit]
        if len(active) == 0:
            break
        # longer steps far away from all nuclei
        h = np.maximum(step, 0.1 * (distance[~hit].min(axis=1) - 1.5))[:, None]
        p = y[active]
        k1 = density.direction(p)
        k2 = density.direction(p + 0.5 * h * k1)
        k3 = density.direction(p + 0.5 * h * k2)
        k4 = density.direction(p + h * k3)
        y[active] = p + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return result


def electrons(density, nuclei, radii, atom, n_ang, outer=14.0, scan=np.r_[0.16, np.linspace(0.25, 5.0, 39), 6.0, 8.0]):
    """Electrons of every spin in the basin of an atom."""
    grid = dft.gen_grid.MakeAngularGrid(n_ang) if hasattr(dft.gen_grid, "MakeAngularGrid") else dft.LebedevGrid.MakeAngularGrid(n_ang)
    rays, weights = grid[:, :3], grid[:, 3]
    inside = np.array([basin(density, nuclei, radii, nuclei[atom] + r * rays) == atom for r in scan])
    j, ray = np.nonzero(inside[1:] != inside[:-1])
    low, high, at_low = scan[j], scan[j + 1], inside[j, ray]
    for _ in range(18):
        middle = 0.5 * (low + high)
        same = (basin(density, nuclei, radii, nuclei[atom] + middle[:, None] * rays[ray]) == atom) == at_low
        low, high = np.where(same, middle, low), np.where(same, high, middle)
    x, w = np.polynomial.legendre.leggauss(24)
    points, factors = [], []
    for i in range(len(rays)):
        ends = [0.0] + sorted(low[ray == i]) + ([outer] if inside[-1, i] else [])
        for a, b in zip(ends[::2], ends[1::2]):
            # shorter intervals near the nucleus
            cuts = np.unique(np.concatenate([[a], [c for c in (0.05, 0.2, 0.6, 1.5, 3.0, 6.0) if a < c < b], [b]]))
            for c, d in zip(cuts[:-1], cuts[1:]):
                r = 0.5 * (d - c) * x + 0.5 * (d + c)
                points.append(nuclei[atom] + r[:, None] * rays[i])
                factors.append(4.0 * np.pi * weights[i] * 0.5 * (d - c) * w * r * r)
    points, factors = np.concatenate(points), np.concatenate(factors)
    return sum(density.values(points[b:b + 200000]) @ factors[b:b + 200000] for b in range(0, len(points), 200000))


def show(name, Z, populations):
    populations = np.array(populations)
    print(f"  {name:<20} charges", *[f"{q:.8f}" for q in Z - populations.sum(axis=1)], f"  sum {np.sum(Z - populations.sum(axis=1)):.6f}")
    if populations.shape[1] == 2:
        print(f"  {name:<20} spin populations", *[f"{q:.8f}" for q in populations[:, 0] - populations[:, 1]], flush=True)


if __name__ == "__main__":
    for name, (atoms, spin, radii) in MOLECULES.items():
        mol = gto.M(atom=atoms, basis="def2-SVP", ecp={"I": "def2-SVP"} if name == "hi" else {}, spin=spin, cart=False, verbose=0)
        mf = (dft.UKS if spin else dft.RKS)(mol).density_fit(auxbasis="def2-universal-jfit")
        mf.xc = "101,130"  # PBE
        mf.grids.level = 3
        mf.conv_tol = 1e-12
        mf.max_cycle = 100
        print(f"{name}: total energy (Ha) = {mf.kernel():.10f}")

        dmats = np.asarray(mf.make_rdm1()).reshape(-1, mol.nao, mol.nao)
        S = mol.intor("int1e_ovlp")
        e, U = np.linalg.eigh(S)
        root = (U * np.sqrt(e)) @ U.T
        ranges = [slice(*mol.aoslice_by_atom()[a, 2:]) for a in range(mol.natm)]
        show("Mulliken", mol.atom_charges(), [[np.einsum("ij,ji->i", D, S)[a].sum() for D in dmats] for a in ranges])
        show("Loewdin", mol.atom_charges(), [[np.diag(root @ D @ root)[a].sum() for D in dmats] for a in ranges])
        for n_ang in (302, 590):
            show(f"Bader, {n_ang} rays", mol.atom_charges(),
                 [electrons(Density(mf), mol.atom_coords(), radii, a, n_ang) for a in range(mol.natm)])
