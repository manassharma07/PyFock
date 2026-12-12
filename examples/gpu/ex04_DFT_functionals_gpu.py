# Exchange-correlation functionals on the GPU (the CPU example ex04 with use_gpu=True)
#
# Every natively implemented functional has its own GPU kernel: LDA ('LDA', 'SPZ', 'SPW', ...),
# GGA ('PBE', 'BLYP', ...), meta-GGA ('R2SCAN', 'TPSS', 'M06L', 'TASK') and the hybrids (gpu/ex05).
# The XC term starts in single precision and switches to double precision near convergence
# (dynamic precision, gpu/ex12); meta-GGAs run in double precision throughout.
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='../h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

energies = {}
for xc in ['LDA', 'PBE', 'R2SCAN']:
    dft = DFT(mol, basis, auxbasis, xc=xc, ncores=4, use_gpu=True)
    energies[xc], dmat = dft.scf()

print('\nRan on the GPU:', dft.use_gpu)
for xc, energy in energies.items():
    print(f'{xc:8s} {energy:.10f} Ha')
