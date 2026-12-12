# Speed settings of a GPU calculation: dynamic precision (see also the CPU example ex12)
#
#   dynamic_precision     (default True on the GPU) evaluate the XC term, and the exact exchange of
#                         hybrids, in single precision until the relative energy change falls below 5e-7,
#                         then in double precision: the converged energy is a double-precision one.
#                         Consumer GPUs compute much faster in single precision. Meta-GGAs and Skala
#                         always run in double precision.
#   max_memory_ints3c2e   memory (GB) for the three-center integrals kept on the device:
#                         None (default) keeps all of them, 0 recomputes them in every iteration
#   XC_algo               4 (default on the GPU) or 3
from timeit import default_timer as timer

from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='../Decane_C10H22.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

results = {}
for dynamic_precision in [True, False]:
    dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4, use_gpu=True)
    dft.dynamic_precision = dynamic_precision
    start = timer()
    energy, dmat = dft.scf()
    results[dynamic_precision] = (energy, timer() - start)

print('\nRan on the GPU:', dft.use_gpu)
print('dynamic precision: E = %.10f Ha  %.1f s' % results[True])
print('double precision:  E = %.10f Ha  %.1f s' % results[False])
