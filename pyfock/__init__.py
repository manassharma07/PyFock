"""
PyFock: density functional theory and Hartree-Fock with Gaussian basis functions, in Python.

>>> from pyfock import Basis, DFT, Mol
>>> mol = Mol(coordfile='h2o.xyz')
>>> basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
>>> dft = DFT(mol, basis, xc='PBE', ncores=4)
>>> energy, dmat = dft.scf()

What the package offers:

- `Mol`, `Basis`, `Grids`: molecule, basis set, integration grid
- `DFT`: the SCF for Kohn-Sham DFT and Hartree-Fock
- `MP2`, `CCSD`: correlation energies on top of Hartree-Fock: MP2, CCSD and CCSD(T)
- `DFT_Grad`, `DFT_NumGrad`: analytical and numerical forces
- `PyFockCalculator`: calculator for ASE (geometry optimization, NEB, vibrations, molecular dynamics)
- `FDE`, `sDFT`: frozen-density embedding and subsystem DFT
- `Integrals`: one- and two-electron integrals
- `XC`: exchange-correlation functionals
- `Guess`, `guess_projection`: starting densities, also along a geometry path (original code of the projection by
  Prof. Vincenzo Barone)
- `Dispersion`: the D3 correction
- `Charges`: Mulliken, Löwdin and Bader charges of the atoms
- `Localization`: localized orbitals (Boys, Pipek-Mezey, Edmiston-Ruedenberg)
- `Utils`: cube files, system information
- `PBC_ring`, `PBC_torus`: periodic systems bent into rings

Documentation: https://pyfock-docs.bragitoff.com
Repository: https://github.com/manassharma07/PyFock
License: MIT
Author: Manas Sharma
"""

import os

# OpenBLAS worker threads busy-wait after every BLAS call before they go to sleep, and while
# they spin they compete with the Numba kernels that run next (e.g. the J/K build after the SCF
# diagonalization: up to ~50% slower). Let them sleep right away instead. OpenBLAS reads this
# when it is loaded, so it only takes effect if NumPy/SciPy are imported after PyFock; set it
# in the environment otherwise.
os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "4")

__version__ = "0.3.1"
__author__ = 'Manas Sharma'
__credits__ = 'Phys Whiz (bragitoff.com)'


#NOTE: The order in which these statements appear is very important.
# The Data import comes before Basis import because Basis requires stuff from
# Data, therefore it should be imported first.
from .Data import Data
from .Basis import Basis
from .Mol import Mol
from .Grids import Grids
from .DFT import DFT
from .DFT_NumGrad import DFT_NumGrad
from .DFT_Grad import DFT_Grad
from .FDE import FDE
from .sDFT import sDFT
from .MP2 import MP2
from .CCSD import CCSD
from .HF_atoms import HF_atoms
from . import Guess
from . import guess_projection
from . import Dispersion
from . import Charges
from . import Localization
# from .PBC_ring import ring


def __getattr__(name):
    # Lazy import of the ASE calculator (PEP 562) so that ASE remains an
    # optional dependency: `import pyfock` and all integral/DFT functionality
    # work without ASE installed; only accessing PyFockCalculator requires it.
    if name == "PyFockCalculator":
        try:
            from .ase_calculator import PyFockCalculator
        except ImportError as exc:
            raise ImportError(
                "PyFockCalculator requires the optional 'ase' package. "
                "Install it with: pip install ase"
            ) from exc
        return PyFockCalculator
    raise AttributeError(f"module 'pyfock' has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + ["PyFockCalculator"])
