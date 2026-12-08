"""Water dimer: counterpoise-corrected PBE/def2-SVP interaction energy in spherical AOs.

Each water molecule is computed in the basis set of the whole dimer: the other molecule's atoms are
ghost atoms (Ghost-O, Ghost-H in the xyz files) that carry basis functions but no charge.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

energies = {}
for name in ("h2o_dimer", "water1_ghost_water2", "water2_ghost_water1"):
    mol = Mol(coordfile=name + ".xyz")
    basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
    auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})
    dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1e-9, ncores=ncores)
    dft.sao = True
    energies[name], density_matrix = dft.scf()

interaction = energies["h2o_dimer"] - energies["water1_ghost_water2"] - energies["water2_ghost_water1"]
print(f"Dimer energy (Ha): {energies['h2o_dimer']:.10f}")
print(f"Water 1 in the dimer basis (Ha): {energies['water1_ghost_water2']:.10f}")
print(f"Water 2 in the dimer basis (Ha): {energies['water2_ghost_water1']:.10f}")
print(f"Counterpoise-corrected interaction energy (Ha): {interaction:.10f}")
