import numpy as np

from pyfock import Integrals
from pyfock.Grids_cupy import gpu_available

from .Cube import cube_axes, write_cube_file


def write_density_cube(mol, basis, dmat, cube_file, nx=100, ny=100, nz=100, ncores=1, use_gpu=False,
                       quantity='density'):
    """
    Write the electron density of a molecule as a cube file.

    Parameters
    ----------
    mol : Mol
    basis : Basis
    dmat : (nbf, nbf) array
        Density matrix in the Cartesian AO basis, as returned by ``DFT.scf()`` (NumPy or CuPy), or the difference
        ``dmat_alpha - dmat_beta`` of a spin-polarized calculation for the spin density.
    cube_file : str
        Name of the file.
    nx, ny, nz : int
        Number of points along each axis. The box leaves 5 Bohr of space around the atoms.
    ncores : int
        Number of CPU threads.
    use_gpu : bool
        Evaluate the density on the GPU. Without CuPy or a CUDA device it is evaluated on the CPU.
    quantity : str
        Name of the quantity in the printed line, e.g. ``'spin density'``.
    """
    axes, origin, spacing = cube_axes(mol, nx, ny, nz)
    if use_gpu and gpu_available():
        rho = Integrals.density_on_regular_grid_cupy(basis, dmat, *axes, ncores=ncores)
    else:
        if use_gpu:
            print('No CUDA device is available. The density is evaluated on the CPU.', flush=True)
        dmat = dmat.get() if hasattr(dmat, 'get') else dmat
        rho = Integrals.density_on_regular_grid(basis, dmat, *axes, ncores=ncores)
    write_cube_file(cube_file, mol, rho, origin, spacing, nx, ny, nz, ncores=ncores)
    print(f'Cube file {cube_file}: {nx} x {ny} x {nz} points, integral of the {quantity} '
          f'{np.sum(rho) * np.prod(spacing):.8f}', flush=True)
