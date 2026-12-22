"""Methane: LDA (Slater + modified PZ81) DFT energy with def2-QZVP in Cartesian AOs (CAO).

GPU XC_algo 3 (fixed batches) and DF_algo 11.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="ch4.xyz")
basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-QZVP")})
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(
    mol, basis, auxbasis,
    xc="SPZMOD",
    conv_crit=1.0e-11,
    save_ao_values=True,
    use_gpu=True,
    ncores=ncores,
)
dft.sao = False
dft.XC_algo = 3
dft.DF_algo = 11
dft.strict_schwarz = False
dft.scf()
