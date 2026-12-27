"""Range-separated hybrid functionals (CAM-B3LYP, the wB97 family, LC-BLYP) on the GPU.

The CPU example ex43 with use_gpu=True, for decane: both exchange matrices, the semilocal and the nonlocal part
of the functional and all terms of the gradient are evaluated on the device.

On Windows set CUPY_ACCELERATORS= (empty) in the shell first if CuPy cannot find cl.exe.
"""
from pyfock import Basis, DFT, DFT_Grad, Mol

xc = 'wB97M-V'
# xc = 'wB97X-V'
# xc = 'wB97X'
# xc = 'CAM-B3LYP'
# xc = 'LC-BLYP'
# xc = [428]    # HSE06 through LibXC (pip install pylibxc2), like any other range-separated hybrid of LibXC with erf

mol = Mol(coordfile='../Decane_C10H22.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc=xc, ncores=4, use_gpu=True)
dft.sao = True
energy, dmat = dft.scf()

# analytical nuclear gradient, all terms included
gradient = DFT_Grad(dft).calculate()['gradient']

short, long, omega = dft.exx_coef, dft.exx_coef + dft.exx_coef_lr, dft.exx_omega
print(f'\nExact exchange: {100*short:.1f} % at short range, {100*long:.1f} % at long range, omega = {omega} 1/Bohr')
print('Total energy (Ha):', energy)
print('Exact-exchange energy (Ha):', dft.Exx_energy)
print('Gradient (Ha/Bohr):')
print(gradient)
