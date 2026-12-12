# Geometry optimization with ASE on the GPU (the CPU example ex17 with use_gpu=True)
#
# Options of the calculator are passed to the DFT object, use_gpu included: every step runs the SCF and
# the gradient on the device. run_in_process=True keeps the CUDA context and the compiled kernels between
# steps instead of starting a fresh subprocess for each one. Needs: pip install "pyfock[ase]"
from ase import Atoms
from ase.optimize import BFGS

from pyfock import PyFockCalculator

water = Atoms('OHH', positions=[[0.000, 0.000, 0.119],
                                [0.000, 0.763, -0.477],
                                [0.000, -0.763, -0.477]])

water.calc = PyFockCalculator(
    functional='PBE',
    # functional='R2SCAN',
    basis='def2-SVP',
    # basis='def2-TZVP',
    auxbasis='def2-universal-jfit',
    ncores=4,
    sao=True,
    use_gpu=True,
    run_in_process=True,
    # D3 on the device as well (needs torch-dftd: pip install "pyfock[dispersion-gpu]"):
    # dispersion=True, dispersion_kwargs={'xc': 'pbe', 'backend': 'torch-dftd', 'device': 'cuda'},
    directory='ase_water_optimization_gpu',
)

opt = BFGS(water, trajectory='water_optimization_gpu.traj')
opt.run(fmax=0.02)

print('\nEnergy (eV):', water.get_potential_energy())
print('O-H (A): %.4f   H-O-H (deg): %.2f' % (water.get_distance(0, 1), water.get_angle(1, 0, 2)))
