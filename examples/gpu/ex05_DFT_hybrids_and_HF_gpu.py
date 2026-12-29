"""Hybrid functionals and Hartree-Fock with density-fitted exact exchange (RI-K) on the GPU.

The CPU example ex05 with use_gpu=True: the SCF of B3LYP, PBE0 or HF runs entirely on the device, the
Coulomb and the exact-exchange matrices included, and is compared here with the same calculation on the
CPU. The exchange starts in single precision and switches to double precision near convergence
(dynamic precision), so the converged energy is a double-precision one. Design and timings:
docs/developers/ri_k_exchange.md (section 7).

On Windows set CUPY_ACCELERATORS= (empty) in the shell first if CuPy cannot find cl.exe.
"""
from timeit import default_timer as timer

from pyfock import Basis, DFT, Mol

xc = 'B3LYP'
# xc = 'PBE0'
# xc = 'HF'

mol = Mol(coordfile='../Decane_C10H22.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
# exact exchange needs a JK-fitting auxiliary basis (the J-fitting sets are too small for it)
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jkfit')})

results = {}
for use_gpu in [True, False]:
    dft = DFT(mol, basis, auxbasis, xc=xc, ncores=4, use_gpu=use_gpu)
    dft.sao = True
    start = timer()
    energy, dmat = dft.scf()
    device = 'GPU' if dft.use_gpu else 'CPU'
    results[device] = (energy, dft.Exx_energy, dft.niter, timer() - start)

print('\n%s / def2-SVP / def2-universal-jkfit' % xc)
for device, (energy, exx, niter, seconds) in results.items():
    print('%s: E = %.10f Ha, exact-exchange energy %.10f Ha, %d iterations, %.1f s' % (device, energy, exx, niter, seconds))
if len(results) == 2:
    print('|E(GPU) - E(CPU)| = %.2e Ha' % abs(results['GPU'][0] - results['CPU'][0]))
else:
    print('No GPU available: both calculations ran on the CPU.')
