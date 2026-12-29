# Settings that change the speed and the memory of a calculation, not its result
#
#   ncores                CPU threads for PyFock's kernels and for NumPy's BLAS
#   save_ao_values        keep the basis functions on the grid between SCF iterations:
#                         faster, needs more memory
#   max_memory_ints3c2e   memory (GB) for the stored three-center integrals of density fitting:
#                         None (default) stores all of them, 0 recomputes them in every iteration
#   DF_algo               density fitting of the Coulomb term: 12 (default, multipoles for distant pairs),
#                         11, 10 (see docs/developers/df_algo12_multipoles.md)
#   XC_algo               exchange-correlation term on the CPU: 3 (default), 2 (see docs/developers/xc_algo3.md)
#
# The SCF limits NumPy's BLAS threads (OpenBLAS, MKL) to ncores itself. Apple's Accelerate, which NumPy 2
# uses on macOS, reads its thread count only from VECLIB_MAXIMUM_THREADS when Python starts.
# The first SCF of a session also compiles PyFock's kernels, so run the script twice to compare the times.
from timeit import default_timer as timer

from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='Decane_C10H22.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

results = {}

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4)
start = timer()
energy, dmat = dft.scf()
results['defaults'] = (energy, timer() - start)

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4)
dft.save_ao_values = True
start = timer()
energy, dmat = dft.scf()
results['save_ao_values = True'] = (energy, timer() - start)

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4)
dft.max_memory_ints3c2e = 0
start = timer()
energy, dmat = dft.scf()
results['max_memory_ints3c2e = 0'] = (energy, timer() - start)

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4)
dft.DF_algo = 11
start = timer()
energy, dmat = dft.scf()
results['DF_algo = 11'] = (energy, timer() - start)

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4)
dft.XC_algo = 2
start = timer()
energy, dmat = dft.scf()
results['XC_algo = 2'] = (energy, timer() - start)

print()
for name, (energy, seconds) in results.items():
    print(f'{name:26s} E = {energy:.10f} Ha   {seconds:6.1f} s')
