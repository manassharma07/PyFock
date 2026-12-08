"""Water: PBE DFT energy with def2-SVP in spherical AOs (SAO).

Production settings, all defaults. The AO values on the grid are computed once and kept
(save_ao_values=True).
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-SVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(
    mol, basis, auxbasis,
    xc="PBE",
    conv_crit=1.0e-9,
    save_ao_values=True,
    use_gpu=True,
    ncores=ncores,
)
dft.sao = True
dft.scf()
