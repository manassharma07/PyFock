"""Analytical nuclear gradients on the GPU (the CPU example ex16).

DFT_Grad follows the SCF: after an SCF with use_gpu=True the gradient is evaluated on the device as
well, every term except the ECP one. use_gpu passed to DFT_Grad overrides that, which is what this
example does to compare the two devices from one converged SCF. Without CuPy both run on the CPU.

The two agree to round-off; the GPU is faster once the molecule is big enough to fill it. Water is not:
try caffeine or larger. benchmarks_tests/benchmark_DFT_gradients_gpu.py does that systematically.
"""
from timeit import default_timer as timer

import numpy as np

from pyfock import Basis, DFT, DFT_Grad, Mol

xyz_file = '../h2o.xyz'
# xyz_file = '../Serotonin.xyz'

mol = Mol(coordfile=xyz_file)
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
auxbasis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-universal-jfit')})

dft = DFT(mol, basis, auxbasis, xc='PBE', ncores=4, use_gpu=True)
dft.conv_crit = 1e-9
dft.scf()

# The first call compiles the CUDA kernels, so time the second one.
DFT_Grad(dft, verbose=False, use_gpu=True).calculate()
start = timer()
gpu = DFT_Grad(dft, verbose=False, use_gpu=True).calculate()
t_gpu = timer() - start

start = timer()
cpu = DFT_Grad(dft, verbose=False, use_gpu=False).calculate()
t_cpu = timer() - start

print('SCF ran on the GPU:', dft.use_gpu)
print('Forces (Ha/Bohr):')
print(np.array2string(gpu['forces'], precision=8, suppress_small=False))
print('Gradient: CPU %.3f s, GPU %.3f s' % (t_cpu, t_gpu))
print('Largest difference GPU - CPU (Ha/Bohr): %.3e' % np.abs(gpu['gradient'] - cpu['gradient']).max())
