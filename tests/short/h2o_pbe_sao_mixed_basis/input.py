"""Water: PBE DFT energy with O def2-TZVP, H def2-SVP in spherical AOs (SAO).

Production settings: native level-3 grid, SANO initial guess, XC_algo 3 (4 on a GPU) and DF_algo 12
(11 with exact exchange), all defaults. A different basis set for each element.
"""

import os

from pyfock import Basis, DFT, Mol

ncores = int(os.environ.get("OMP_NUM_THREADS", "4"))

mol = Mol(coordfile="h2o.xyz")
basis = Basis(
    mol,
    {
        "o": Basis.load(atom="O", basis_name="def2-TZVP"),
        "h": Basis.load(atom="H", basis_name="def2-SVP"),
    },
)
auxbasis = Basis(mol, {"all": Basis.load(mol=mol, basis_name="def2-universal-jfit")})

dft = DFT(mol, basis, auxbasis, xc="PBE", conv_crit=1.0e-9, ncores=ncores)
dft.sao = True
dft.scf()
