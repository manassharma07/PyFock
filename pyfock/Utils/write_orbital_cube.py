import numpy as np

from pyfock import Integrals
from pyfock.Grids_cupy import gpu_available

from .Cube import cube_axes, write_cube_file


def write_orbital_cube(mol, basis, mo_coeffs, cube_file, nx=100, ny=100, nz=100, ncores=1, use_gpu=False):
    """
    Write a molecular orbital of a molecule as a cube file.

    Parameters
    ----------
    mol : Mol
    basis : Basis
    mo_coeffs : (nbf,) array
        Coefficients of the orbital, a column of ``DFT.mo_coefficients`` (NumPy or CuPy), in the Cartesian or, from a
        calculation with ``sao = True``, in the spherical AO basis.
    cube_file : str
        Name of the file.
    nx, ny, nz : int
        Number of points along each axis. The box leaves 5 Bohr of space around the atoms.
    ncores : int
        Number of CPU threads.
    use_gpu : bool
        Evaluate the orbital on the GPU. Without CuPy or a CUDA device it is evaluated on the CPU.
    """
    axes, origin, spacing = cube_axes(mol, nx, ny, nz)
    coeffs = np.asarray(mo_coeffs.get() if hasattr(mo_coeffs, 'get') else mo_coeffs, dtype=np.float64).reshape(-1)
    if coeffs.shape[0] != basis.bfs_nao and coeffs.shape[0] == sum(2 * shell - 1 for shell in basis.shells):
        coeffs = basis.sph2cart_vector_blockwise(coeffs)
    if use_gpu and gpu_available():
        psi = Integrals.orbital_on_regular_grid_cupy(basis, coeffs, *axes, ncores=ncores)
    else:
        if use_gpu:
            print('No CUDA device is available. The orbital is evaluated on the CPU.', flush=True)
        psi = Integrals.orbital_on_regular_grid(basis, coeffs, *axes, ncores=ncores)
    write_cube_file(cube_file, mol, psi, origin, spacing, nx, ny, nz, ncores=ncores)
    print(f'Cube file {cube_file}: {nx} x {ny} x {nz} points, norm of the orbital '
          f'{np.sum(psi * psi) * np.prod(spacing):.8f}', flush=True)
