import numpy as np
from numba import njit, prange, jit
import numba
try:
    import cupy as cp
    from cupy import fuse
except Exception as e:
    # Handle the case when Cupy is not installed
    cp = None
    # Define a dummy fuse decorator for CPU version
    def fuse(kernel_name):
        def decorator(func):
            return func 
        return decorator
from numba import cuda
import math
from .cuda_compat import imax, imax3, imin

def pack_bfs_data(basis):
    """Pack the per-basis-function data of ``basis`` into the NumPy arrays the
    Numba AO kernels take, in their argument order.

    The ragged primitive lists are padded to the largest contraction length
    (the padding is never read: the kernels loop up to ``bfs_nprim[i]``).  Pack
    once and pass the result as ``bfs_data`` to :func:`eval_bfs` /
    :func:`eval_bfs_and_grad` when calling them repeatedly for the same basis.

    Returns
    -------
    tuple ``(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs,
    bfs_prim_norms, bfs_expnts, bfs_radius_cutoff)``
    """
    nbf = basis.bfs_nao
    bfs_coords = np.array(basis.bfs_coords)
    bfs_contr_prim_norms = np.array(basis.bfs_contr_prim_norms)
    bfs_lmn = np.array(basis.bfs_lmn)
    bfs_nprim = np.array(basis.bfs_nprim)
    maxnprim = max(basis.bfs_nprim)
    bfs_coeffs = np.zeros((nbf, maxnprim))
    bfs_expnts = np.zeros((nbf, maxnprim))
    bfs_prim_norms = np.zeros((nbf, maxnprim))
    for i in range(nbf):
        nprim = basis.bfs_nprim[i]
        bfs_coeffs[i, :nprim] = basis.bfs_coeffs[i][:nprim]
        bfs_expnts[i, :nprim] = basis.bfs_expnts[i][:nprim]
        bfs_prim_norms[i, :nprim] = basis.bfs_prim_norms[i][:nprim]
    bfs_radius_cutoff = np.array(basis.bfs_radius_cutoff, dtype=np.float64)
    return (bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, bfs_radius_cutoff)


def eval_bfs_and_grad(basis, coord, deriv=1, parallel=True, non_zero_indices=None, bfs_data=None):
    """Values and Cartesian gradients of the basis functions at the points
    ``coord`` (``n x 3``).  ``non_zero_indices`` restricts the evaluation to
    those functions (sparse kernels).  ``bfs_data`` is an optional pre-packed
    tuple from :func:`pack_bfs_data`; it saves re-packing the basis on every
    call.  With ``parallel=True`` the kernels use the thread count set with
    ``numba.set_num_threads`` before the call.

    Returns ``(values (n, nao), gradients (3, n, nao))``.
    """
    if bfs_data is None:
        bfs_data = pack_bfs_data(basis)
    bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, bfs_radius_cutoff = bfs_data

    if not parallel:
        numba.set_num_threads(1) # Set number of threads to 1
    if non_zero_indices is not None:
        bf_values, bf_grad_values = eval_bfs_and_grad_sparse_internal(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, coord, non_zero_indices)
    else:
        bf_values, bf_grad_values = eval_bfs_and_grad_internal(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, bfs_radius_cutoff, coord)

    return bf_values, bf_grad_values


def eval_bfs(basis, coord, parallel=True, non_zero_indices=None, bfs_data=None):
    """Values of the basis functions at the points ``coord`` (``n x 3``), shape
    ``(n, nao)``.  ``non_zero_indices`` restricts the evaluation to those
    functions (sparse kernel).  ``bfs_data`` is an optional pre-packed tuple
    from :func:`pack_bfs_data`; it saves re-packing the basis on every call.
    With ``parallel=True`` the kernels use the thread count set with
    ``numba.set_num_threads`` before the call.
    """
    if bfs_data is None:
        bfs_data = pack_bfs_data(basis)
    bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, bfs_radius_cutoff = bfs_data

    if not parallel:
        numba.set_num_threads(1) # Set number of threads to 1
    if non_zero_indices is not None:
        bf_values = eval_bfs_sparse_internal(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, coord, non_zero_indices)
    else:
        bf_values = eval_bfs_internal(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, bfs_radius_cutoff, coord)

    return bf_values


@njit(parallel=True, cache=True, fastmath=True, error_model="numpy", inline='always', nogil=True)
def eval_rho(bf_values, densmat):
    # Evaluates the value of density on a grid using the values of the basis functions 
    # at those grid points and the density matrix.
    # rho at the grid point m is given as:
    # \rho^m = \sum_{\mu}\sum_{\nu} D_{\mu \nu} \mu^m \nu^m
    rho = np.zeros((bf_values.shape[0]))
    ncoords = bf_values.shape[0] 
    nbfs = bf_values.shape[1]

    # The following is the fastest because here we utilize symmetry information and also skip calculation for small values
    #Loop over BFs
    for m in prange(ncoords):
        rho_temp = 0.0
        for i in prange(nbfs):
            mu = bf_values[m,i]
            if abs(mu)<1.0e-8: #A value of 8 is good for an accuracy of 7-8 decimal places.
                    continue
            for j in prange(i+1):
                dens = densmat[i,j]
                if abs(dens)<1.0e-8: #A value of 9 is good for an accuracy of 7-8 decimal places.
                    continue
                if i==j: # Diagonal terms
                    nu = mu
                    rho_temp += dens*mu*nu 
                else: # Non-diagonal terms
                    nu = bf_values[m,j]
                    if abs(nu)<1.0e-8: #A value of 8 is good for an accuracy of 7-8 decimal places.
                        continue
                    rho_temp += 2*dens*mu*nu 
        rho[m] = rho_temp
    return rho 

@njit(parallel=False, cache=True, fastmath=True, error_model="numpy", nogil=True, inline='always')
def eval_gto(alpha, coeff, lmn, x, y, z, exponent_dist_sq):
    # This function evaluates the value of a given Gaussian primitive 
    # with given values of alpha (exponent), coefficient, and angular momentum.
    # x,y,z contain the information of both grid point and bf center
    # x = coord_grid[0] - coord_bf_center[0]
    # y = coord_grid[1] - coord_bf_center[1]
    # z = coord_grid[2] - coord_bf_center[2]
    
    xl = x**lmn[0]
    ym = y**lmn[1]
    zn = z**lmn[2]
    exp = math.exp(-alpha*exponent_dist_sq)
    value = coeff*xl*ym*zn*exp
    
    return value


@njit(parallel=True, cache=True, nogil=True, fastmath=True, error_model="numpy")
def eval_bfs_internal(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, bfs_radius_cutoff, coord):
    #This function evaluates the value of all the given Basis functions on the grid (coord).
    # 'coord' should be a nx3 array
        
    nao = bfs_coords.shape[0]
    ncoord = coord.shape[0]
    result = np.zeros((ncoord, nao))

    #Loop over grid points
    for k in prange(ncoord):
        coord_grid = coord[k]
        #Loop over BFs
        for i in range(nao):
            value = 0.0
            coord_bf = bfs_coords[i]
            x = coord_grid[0]-coord_bf[0]
            y = coord_grid[1]-coord_bf[1]
            z = coord_grid[2]-coord_bf[2]
            if (np.sqrt(x**2+y**2+z**2)>bfs_radius_cutoff[i]):
                continue
            Ni = bfs_contr_prim_norms[i]
            lmni = bfs_lmn[i]
            exponent_dist_sq = x**2 + y**2 + z**2
            for ik in range(bfs_nprim[i]):
                dik = bfs_coeffs[i][ik] 
                Nik = bfs_prim_norms[i][ik]
                alphaik = bfs_expnts[i][ik]
                value += eval_gto(alphaik, Ni*Nik*dik, lmni, x, y, z, exponent_dist_sq)
            result[k,i] = value

    return result

@njit(parallel=False, cache=True, nogil=True, fastmath=True, error_model="numpy")
def eval_bfs_sparse_internal_serial(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, coord, bf_indices):
    # Serial version of eval_bfs_sparse_internal, safe to call concurrently
    # from multiple Python threads (e.g. the joblib-threading XC evaluation),
    # unlike the parallel=True variants which can crash Numba's workqueue
    # threading layer when entered concurrently.
    nao = bf_indices.shape[0]
    ncoord = coord.shape[0]
    result = np.zeros((ncoord, nao))

    # Loop over grid points
    for k in range(ncoord):
        coord_grid = coord[k]
        # Loop over BFs
        for i in range(nao):
            ibf = bf_indices[i]
            value = 0.0
            coord_bf = bfs_coords[ibf]
            x = coord_grid[0]-coord_bf[0]
            y = coord_grid[1]-coord_bf[1]
            z = coord_grid[2]-coord_bf[2]
            Ni = bfs_contr_prim_norms[ibf]
            lmni = bfs_lmn[ibf]
            exponent_dist_sq = x**2 + y**2 + z**2
            for ik in range(bfs_nprim[ibf]):
                dik = bfs_coeffs[ibf][ik]
                Nik = bfs_prim_norms[ibf][ik]
                alphaik = bfs_expnts[ibf][ik]
                value += eval_gto(alphaik, Ni*Nik*dik, lmni, x, y, z, exponent_dist_sq)
            result[k, i] = value

    return result


@njit(parallel=False, cache=True, nogil=True, fastmath=True, error_model="numpy")
def eval_bfs_internal_serial(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, bfs_radius_cutoff, coord):
    # Serial version of eval_bfs_internal (see eval_bfs_sparse_internal_serial
    # for why this exists).
    nao = bfs_coords.shape[0]
    ncoord = coord.shape[0]
    result = np.zeros((ncoord, nao))

    # Loop over grid points
    for k in range(ncoord):
        coord_grid = coord[k]
        # Loop over BFs
        for i in range(nao):
            value = 0.0
            coord_bf = bfs_coords[i]
            x = coord_grid[0]-coord_bf[0]
            y = coord_grid[1]-coord_bf[1]
            z = coord_grid[2]-coord_bf[2]
            if (np.sqrt(x**2+y**2+z**2)>bfs_radius_cutoff[i]):
                continue
            Ni = bfs_contr_prim_norms[i]
            lmni = bfs_lmn[i]
            exponent_dist_sq = x**2 + y**2 + z**2
            for ik in range(bfs_nprim[i]):
                dik = bfs_coeffs[i][ik]
                Nik = bfs_prim_norms[i][ik]
                alphaik = bfs_expnts[i][ik]
                value += eval_gto(alphaik, Ni*Nik*dik, lmni, x, y, z, exponent_dist_sq)
            result[k, i] = value

    return result


@njit(parallel=True, cache=True, nogil=True, fastmath=True, error_model="numpy")
def eval_bfs_sparse_internal(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, coord, bf_indices):
    # This function evaluates the values of the specific (significant) basis functions (bf_indices) on a set of grid points (coord).
    # 'coord' should be a nx3 array

    # This is essentially a "sparse" version of eval_bfs function. Therefore, instead of calculating the values of all basis functions
    # it only calculates the values of basis functions that are provided as list of indices (bf_indices)
    # The bf_indices list is generated by considering the extents of the basis functions
        
    nao = bf_indices.shape[0]
    ncoord = coord.shape[0]
    result = np.zeros((ncoord, nao))

    #Loop over grid points
    for k in prange(ncoord):
        coord_grid = coord[k]
        #Loop over BFs
        for i in prange(nao):
            # Actual index in original basis set
            ibf = bf_indices[i]
            value = 0.0
            coord_bf = bfs_coords[ibf]
            x = coord_grid[0]-coord_bf[0]
            y = coord_grid[1]-coord_bf[1]
            z = coord_grid[2]-coord_bf[2]
            Ni = bfs_contr_prim_norms[ibf]
            lmni = bfs_lmn[ibf]
            exponent_dist_sq = x**2 + y**2 + z**2
            for ik in range(bfs_nprim[ibf]):
                dik = bfs_coeffs[ibf][ik] 
                Nik = bfs_prim_norms[ibf][ik]
                alphaik = bfs_expnts[ibf][ik]
                value += eval_gto(alphaik, Ni*Nik*dik, lmni, x, y, z, exponent_dist_sq)
            result[k,i] = value

    return result


@njit(parallel=True, cache=True, nogil=True, fastmath=True, error_model="numpy")
def eval_bfs_and_grad_internal(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, bfs_radius_cutoff, coord):
    #This function evaluates the value of all the given Basis functions on the grid (coord).
    # 'coord' should be a nx3 array
        
    nao = bfs_coords.shape[0]
    ncoord = coord.shape[0]
    # result = np.zeros((4, ncoord, nao))
    result1 = np.zeros((ncoord,nao))
    result2 = np.zeros((3,ncoord,nao))

    #Loop over grid points
    for k in prange(ncoord):
        coord_grid = coord[k]
        #Loop over BFs
        for i in range(nao):
            value_ao = 0.0
            valuex = 0.0
            valuey = 0.0
            valuez = 0.0
            # values[0] = 0.0
            # values[1] = 0.0
            # values[2] = 0.0
            # values[3] = 0.0
            coord_bf = bfs_coords[i]
            x = coord_grid[0]-coord_bf[0]
            y = coord_grid[1]-coord_bf[1]
            z = coord_grid[2]-coord_bf[2]
            if (np.sqrt(x**2+y**2+z**2)>bfs_radius_cutoff[i]):
                continue
            Ni = bfs_contr_prim_norms[i]
            lmni = bfs_lmn[i]
            exponent_dist_sq = x**2 + y**2 + z**2
            #cutoff_radius = 0 #Cutoff radius for this basis function
            for ik in range(bfs_nprim[i]):
                dik = bfs_coeffs[i, ik] 
                Nik = bfs_prim_norms[i, ik]
                alphaik = bfs_expnts[i, ik]
                a,b,c,d = eval_gto_and_grad(alphaik, Ni*Nik*dik, lmni, x, y, z, exponent_dist_sq)
                value_ao = value_ao + a
                valuex += b
                valuey += c
                valuez += d
            result1[k,i] = value_ao
            result2[0,k,i] = valuex
            result2[1,k,i] = valuey
            result2[2,k,i] = valuez
            
    return result1, result2

@njit(parallel=False, cache=True, nogil=True, fastmath=True, error_model="numpy")
def eval_bfs_and_grad_internal_serial(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, bfs_radius_cutoff, coord):
    # Serial version of eval_bfs_and_grad_internal, safe to call concurrently
    # from multiple Python threads (see eval_bfs_sparse_internal_serial).
    nao = bfs_coords.shape[0]
    ncoord = coord.shape[0]
    result1 = np.zeros((ncoord, nao))
    result2 = np.zeros((3, ncoord, nao))

    # Loop over grid points
    for k in range(ncoord):
        coord_grid = coord[k]
        # Loop over BFs
        for i in range(nao):
            value_ao = 0.0
            valuex = 0.0
            valuey = 0.0
            valuez = 0.0
            coord_bf = bfs_coords[i]
            x = coord_grid[0]-coord_bf[0]
            y = coord_grid[1]-coord_bf[1]
            z = coord_grid[2]-coord_bf[2]
            if (np.sqrt(x**2+y**2+z**2)>bfs_radius_cutoff[i]):
                continue
            Ni = bfs_contr_prim_norms[i]
            lmni = bfs_lmn[i]
            exponent_dist_sq = x**2 + y**2 + z**2
            for ik in range(bfs_nprim[i]):
                dik = bfs_coeffs[i, ik]
                Nik = bfs_prim_norms[i, ik]
                alphaik = bfs_expnts[i, ik]
                a,b,c,d = eval_gto_and_grad(alphaik, Ni*Nik*dik, lmni, x, y, z, exponent_dist_sq)
                value_ao = value_ao + a
                valuex += b
                valuey += c
                valuez += d
            result1[k,i] = value_ao
            result2[0,k,i] = valuex
            result2[1,k,i] = valuey
            result2[2,k,i] = valuez

    return result1, result2


@njit(parallel=True, cache=True, nogil=True, fastmath=True, error_model="numpy")
def eval_bfs_and_grad_sparse_internal(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, coord, bf_indices):
    #This function evaluates the value of all the given Basis functions on the grid (coord).
    # 'coord' should be a nx3 array
        
    nao = bf_indices.shape[0]
    ncoord = coord.shape[0]
    # result = np.zeros((4, ncoord, nao))
    result1 = np.zeros((ncoord,nao))
    result2 = np.zeros((3,ncoord,nao))

    #Loop over grid points
    for k in prange(ncoord):
        coord_grid = coord[k]
        #Loop over BFs
        for i in range(nao):
            value_ao = 0.0
            valuex = 0.0
            valuey = 0.0
            valuez = 0.0
            ibf = bf_indices[i]
            coord_bf = bfs_coords[ibf]
            x = coord_grid[0]-coord_bf[0]
            y = coord_grid[1]-coord_bf[1]
            z = coord_grid[2]-coord_bf[2]
            Ni = bfs_contr_prim_norms[ibf]
            lmni = bfs_lmn[ibf]
            exponent_dist_sq = x**2 + y**2 + z**2
            for ik in range(bfs_nprim[ibf]): # Loop over primitives
                dik = bfs_coeffs[ibf, ik] 
                Nik = bfs_prim_norms[ibf, ik]
                alphaik = bfs_expnts[ibf, ik]
                a,b,c,d = eval_gto_and_grad(alphaik, Ni*Nik*dik, lmni, x, y, z, exponent_dist_sq)
                value_ao += a
                valuex += b
                valuey += c
                valuez += d
            result1[k,i] = value_ao
            result2[0,k,i] = valuex
            result2[1,k,i] = valuey
            result2[2,k,i] = valuez
            
    return result1, result2

@njit(parallel=False, cache=True, nogil=True, fastmath=True, error_model="numpy")
def eval_bfs_and_grad_sparse_internal_serial(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, coord, bf_indices):
    #This function evaluates the value of all the given Basis functions on the grid (coord).
    # 'coord' should be a nx3 array
        
    nao = bf_indices.shape[0]
    ncoord = coord.shape[0]
    # result = np.zeros((4, ncoord, nao))
    result1 = np.zeros((ncoord,nao))
    result2 = np.zeros((3,ncoord,nao))

    #Loop over grid points
    for k in prange(ncoord):
        coord_grid = coord[k]
        #Loop over BFs
        for i in range(nao):
            value_ao = 0.0
            valuex = 0.0
            valuey = 0.0
            valuez = 0.0
            ibf = bf_indices[i]
            coord_bf = bfs_coords[ibf]
            x = coord_grid[0]-coord_bf[0]
            y = coord_grid[1]-coord_bf[1]
            z = coord_grid[2]-coord_bf[2]
            Ni = bfs_contr_prim_norms[ibf]
            lmni = bfs_lmn[ibf]
            exponent_dist_sq = x**2 + y**2 + z**2
            for ik in range(bfs_nprim[ibf]): # Loop over primitives
                dik = bfs_coeffs[ibf, ik] 
                Nik = bfs_prim_norms[ibf, ik]
                alphaik = bfs_expnts[ibf, ik]
                a,b,c,d = eval_gto_and_grad(alphaik, Ni*Nik*dik, lmni, x, y, z, exponent_dist_sq)
                value_ao += a
                valuex += b
                valuey += c
                valuez += d
            result1[k,i] = value_ao
            result2[0,k,i] = valuex
            result2[1,k,i] = valuey
            result2[2,k,i] = valuez
            
    return result1, result2


# @njit(parallel=False, cache=True, fastmath=True, error_model="numpy", nogil=True, inline='always')
# def eval_gto_and_grad(alpha, coeff, lmn, x, y, z, exponent_dist_sq):
#     # https://www.wolframalpha.com/input?i=dy%2FdA+for+y%3D%28x-A%29%5E%28l%29*%28y-B%29%5E%28m%29*%28z-C%29%5E%28n%29*exp%28-alpha*%28%28x-A%29%5E%282%29%2B%28y-B%29%5E%282%29%2B%28z-C%29%5E%282%29%29+
#     # https://www.wolframalpha.com/input?i=derivative+of+%28x-A%29%5E%28l%29*%28y-B%29%5E%28m%29*%28z-C%29%5E%28n%29*exp%28-alpha*%28%28x-A%29%5E%282%29%2B%28y-B%29%5E%282%29%2B%28z-C%29%5E%282%29%29
#     # A very low-level way to calculate the ao values as well as their gradients simultaneously, without 
#     # running similar calls again and again.
#     # value = np.zeros((4))
#     # Prelims
#     # x = coord[0]-coordCenter[0]
#     # y = coord[1]-coordCenter[1]
#     # z = coord[2]-coordCenter[2]
#     xl = x**lmn[0]
#     ym = y**lmn[1]
#     zn = z**lmn[2]
#     exp = math.exp(-alpha*(exponent_dist_sq))
#     factor2 = coeff*exp

#     # AO Value
#     value0 = factor2*xl*ym*zn
#     # Grad x
#     if np.abs(x-0)<1e-14:
#         value1 = 0.0
#     else:
#         xl = x**(lmn[0]-1)
#         factor = (lmn[0]-2*alpha*x**2)
#         value1 = factor2*xl*ym*zn*factor
#     # Grad y
#     if np.abs(y-0)<1e-14:
#         value2 = 0.0
#     else:
#         xl = x**lmn[0]
#         ym = y**(lmn[1]-1)
#         factor = (lmn[1]-2*alpha*y**2)
#         value2 = factor2*xl*ym*zn*factor 
#     # Grad z 
#     if np.abs(z-0)<1e-14:
#         value3 = 0.0
#     else:
#         zn = z**(lmn[2]-1)
#         xl = x**lmn[0]
#         ym = y**lmn[1]  
#         factor = (lmn[2]-2*alpha*z**2)
#         value3 = factor2*xl*ym*zn*factor
        
#     return value0, value1, value2, value3
@njit(parallel=False, cache=True, fastmath=True, error_model="numpy", nogil=True, inline='always')
def eval_gto_and_grad(alpha, coeff, lmn, x, y, z, exponent_dist_sq):
    lx = lmn[0]
    ly = lmn[1]
    lz = lmn[2]

    xl = x**lx
    ym = y**ly
    zn = z**lz

    exp_term = math.exp(-alpha * exponent_dist_sq)
    pref = coeff * exp_term

    value0 = pref * xl * ym * zn

    # d/dx [x^lx y^ly z^lz exp(-alpha r^2)]
    if lx == 0:
        poly_dx = 0.0
    else:
        poly_dx = lx * x**(lx - 1) * ym * zn
    exp_dx = -2.0 * alpha * x * xl * ym * zn
    value1 = pref * (poly_dx + exp_dx)

    # d/dy [x^lx y^ly z^lz exp(-alpha r^2)]
    if ly == 0:
        poly_dy = 0.0
    else:
        poly_dy = ly * xl * y**(ly - 1) * zn
    exp_dy = -2.0 * alpha * y * xl * ym * zn
    value2 = pref * (poly_dy + exp_dy)

    # d/dz [x^lx y^ly z^lz exp(-alpha r^2)]
    if lz == 0:
        poly_dz = 0.0
    else:
        poly_dz = lz * xl * ym * z**(lz - 1)
    exp_dz = -2.0 * alpha * z * xl * ym * zn
    value3 = pref * (poly_dz + exp_dz)

    return value0, value1, value2, value3

@njit(parallel=False, cache=True, fastmath=True, error_model="numpy", nogil=True, inline='always')
def eval_gto_grad_and_hess(alpha, coeff, lmn, x, y, z, exponent_dist_sq):
    # Value, first and second Cartesian derivatives of a primitive GTO
    # chi = coeff * x^lx y^ly z^lz exp(-alpha r^2)  (x, y, z relative to center)
    lx = lmn[0]
    ly = lmn[1]
    lz = lmn[2]

    xl = x**lx
    ym = y**ly
    zn = z**lz

    exp_term = math.exp(-alpha * exponent_dist_sq)
    pref = coeff * exp_term

    # 1D factors and their first/second derivatives
    # f(x) = x^l exp part handled jointly at the end; here polynomial parts:
    # d/dx [x^l e] = (l x^(l-1) - 2 a x^(l+1)) e
    # d2/dx2 [x^l e] = (l(l-1) x^(l-2) - 2 a (2l+1) x^l + 4 a^2 x^(l+2)) e
    two_alpha = 2.0 * alpha

    if lx == 0:
        fx = 1.0
        dfx = -two_alpha * x
        d2fx = -two_alpha + two_alpha * two_alpha * x * x
    else:
        xlm1 = x**(lx - 1)
        fx = xl
        dfx = lx * xlm1 - two_alpha * x * xl
        if lx == 1:
            d2fx = -two_alpha * (2 * lx + 1) * xl + two_alpha * two_alpha * x * x * xl
        else:
            d2fx = lx * (lx - 1) * x**(lx - 2) - two_alpha * (2 * lx + 1) * xl + two_alpha * two_alpha * x * x * xl

    if ly == 0:
        fy = 1.0
        dfy = -two_alpha * y
        d2fy = -two_alpha + two_alpha * two_alpha * y * y
    else:
        ylm1 = y**(ly - 1)
        fy = ym
        dfy = ly * ylm1 - two_alpha * y * ym
        if ly == 1:
            d2fy = -two_alpha * (2 * ly + 1) * ym + two_alpha * two_alpha * y * y * ym
        else:
            d2fy = ly * (ly - 1) * y**(ly - 2) - two_alpha * (2 * ly + 1) * ym + two_alpha * two_alpha * y * y * ym

    if lz == 0:
        fz = 1.0
        dfz = -two_alpha * z
        d2fz = -two_alpha + two_alpha * two_alpha * z * z
    else:
        zlm1 = z**(lz - 1)
        fz = zn
        dfz = lz * zlm1 - two_alpha * z * zn
        if lz == 1:
            d2fz = -two_alpha * (2 * lz + 1) * zn + two_alpha * two_alpha * z * z * zn
        else:
            d2fz = lz * (lz - 1) * z**(lz - 2) - two_alpha * (2 * lz + 1) * zn + two_alpha * two_alpha * z * z * zn

    value = pref * fx * fy * fz
    grad_x = pref * dfx * fy * fz
    grad_y = pref * fx * dfy * fz
    grad_z = pref * fx * fy * dfz
    hess_xx = pref * d2fx * fy * fz
    hess_xy = pref * dfx * dfy * fz
    hess_xz = pref * dfx * fy * dfz
    hess_yy = pref * fx * d2fy * fz
    hess_yz = pref * fx * dfy * dfz
    hess_zz = pref * fx * fy * d2fz

    return value, grad_x, grad_y, grad_z, hess_xx, hess_xy, hess_xz, hess_yy, hess_yz, hess_zz


@njit(parallel=False, cache=True, nogil=True, fastmath=True, error_model="numpy")
def eval_bfs_grad_and_hess_sparse_internal_serial(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, coord, bf_indices):
    # Evaluates the value, gradient (3) and second derivatives (6: xx, xy, xz,
    # yy, yz, zz) of the given basis functions on the grid (coord).
    # 'coord' should be a nx3 array.
    nao = bf_indices.shape[0]
    ncoord = coord.shape[0]
    result1 = np.zeros((ncoord, nao))
    result2 = np.zeros((3, ncoord, nao))
    result3 = np.zeros((6, ncoord, nao))

    # Loop over grid points
    for k in range(ncoord):
        coord_grid = coord[k]
        # Loop over BFs
        for i in range(nao):
            value_ao = 0.0
            gradx = 0.0
            grady = 0.0
            gradz = 0.0
            hxx = 0.0
            hxy = 0.0
            hxz = 0.0
            hyy = 0.0
            hyz = 0.0
            hzz = 0.0
            ibf = bf_indices[i]
            coord_bf = bfs_coords[ibf]
            x = coord_grid[0] - coord_bf[0]
            y = coord_grid[1] - coord_bf[1]
            z = coord_grid[2] - coord_bf[2]
            Ni = bfs_contr_prim_norms[ibf]
            lmni = bfs_lmn[ibf]
            exponent_dist_sq = x**2 + y**2 + z**2
            for ik in range(bfs_nprim[ibf]):  # Loop over primitives
                dik = bfs_coeffs[ibf, ik]
                Nik = bfs_prim_norms[ibf, ik]
                alphaik = bfs_expnts[ibf, ik]
                v0, g1, g2, g3, h1, h2, h3, h4, h5, h6 = eval_gto_grad_and_hess(alphaik, Ni*Nik*dik, lmni, x, y, z, exponent_dist_sq)
                value_ao += v0
                gradx += g1
                grady += g2
                gradz += g3
                hxx += h1
                hxy += h2
                hxz += h3
                hyy += h4
                hyz += h5
                hzz += h6
            result1[k, i] = value_ao
            result2[0, k, i] = gradx
            result2[1, k, i] = grady
            result2[2, k, i] = gradz
            result3[0, k, i] = hxx
            result3[1, k, i] = hxy
            result3[2, k, i] = hxz
            result3[3, k, i] = hyy
            result3[4, k, i] = hyz
            result3[5, k, i] = hzz

    return result1, result2, result3


@njit(parallel=True, cache=True, nogil=True, fastmath=True, error_model="numpy")
def eval_bfs_sparse_vectorized_internal(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts, coord, bf_indices):
    # This function evaluates the values of the specific (significant) basis functions (bf_indices) on a set of grid points (coord).
    # 'coord' should be a nx3 array

    # This is essentially a "sparse" version of eval_bfs function. Therefore, instead of calculating the values of all basis functions
    # it only calculates the values of basis functions that are provided as list of indices (bf_indices)
    # The bf_indices list is generated by considering the extents of the basis functions
        
    nao = bf_indices.shape[0]
    ncoord = coord.shape[0]
    result = np.zeros((ncoord, nao))

    for i in prange(nao):
        # Actual index in original basis set
        ibf = bf_indices[i]
        coord_bf = bfs_coords[ibf]
        # x, y, z = coord - coord_bf
        x = coord[:,0] - coord_bf[0]
        y = coord[:,1] - coord_bf[1]
        z = coord[:,2] - coord_bf[2]
        Ni = bfs_contr_prim_norms[ibf]
        lmni = bfs_lmn[ibf]
        exp_sq_term = x**2 + y**2 + z**2
        xl = x**lmni[0]
        ym = y**lmni[1]
        zn = z**lmni[2]
        value = np.zeros(coord.shape[0], dtype=np.float64)
        for ik in range(bfs_nprim[ibf]):
            dik = bfs_coeffs[ibf][ik] 
            Nik = bfs_prim_norms[ibf][ik]
            alphaik = bfs_expnts[ibf][ik]
            value += eval_gto_vectorize(alphaik, Ni*Nik*dik, exp_sq_term, xl, ym, zn)
        result[:,i] = value

    return result

@njit(parallel=False, cache=True, fastmath=True, error_model="numpy", nogil=True, inline='always')
def eval_gto_vectorize(alpha, coeff, exp_sq_term, xl, ym, zn):
    # This function evaluates the value of a given Gaussian primitive 
    # with given values of alpha (exponent), coefficient, and angular momentum.
    exp = np.exp(-alpha*(exp_sq_term))
    value = coeff*xl*ym*zn*exp
    
    return value
# import cupyx
# @jit(nopython=False, parallel=True, forceobj=True, cache=True)
def eval_bfs_sparse_vectorized_internal_cupy(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, bfs_prim_norms, \
                                             bfs_expnts, coord, bf_indices, scratches):
    # This function evaluates the values of the specific (significant) basis functions (bf_indices) on a set of grid points (coord).
    # 'coord' should be a nx3 array

    # This is essentially a "sparse" version of eval_bfs function. Therefore, instead of calculating the values of all basis functions
    # it only calculates the values of basis functions that are provided as list of indices (bf_indices)
    # The bf_indices list is generated by considering the extents of the basis functions
    # with cupyx.profiler.profile():
    nao = bf_indices.shape[0]
    ncoord = coord.shape[0]
    result = cp.zeros((ncoord, nao))

    value = scratches[0][0:ncoord]
    x = scratches[1][0:ncoord]
    y = scratches[2][0:ncoord]
    z = scratches[3][0:ncoord]
    exp_sq_term = scratches[4][0:ncoord]
    xlymzn_ = scratches[5][0:ncoord]

    for i in range(nao):
        # Actual index in original basis set
        ibf = bf_indices[i]
        coord_bf = bfs_coords[ibf]
        Ni = bfs_contr_prim_norms[ibf]
        lmni = bfs_lmn[ibf]
        # x, y, z = coord - coord_bf
        cp.subtract(coord[:,0], coord_bf[0], out=x)
        cp.subtract(coord[:,1], coord_bf[1], out=y)
        cp.subtract(coord[:,2], coord_bf[2], out=z)
        exp_sq_term[:] = calc_norm(x, y, z)
        # xl = x**lmni[0]
        # ym = y**lmni[1]
        # zn = z**lmni[2]
        xlymzn_[:] = xlymzn(x, y, z, lmni[0], lmni[1], lmni[2])
        value[:] = 0.0
        for ik in range(bfs_nprim[ibf]):
            dik = bfs_coeffs[ibf][ik] 
            Nik = bfs_prim_norms[ibf][ik]
            alphaik = bfs_expnts[ibf][ik]
            cp.add(value, eval_gto_vectorize_cupy(alphaik, Ni*Nik*dik, exp_sq_term, xlymzn_), out=value)
            # result[:,i] += eval_gto_vectorize_cupy(alphaik, Ni*Nik*dik, exp_sq_term, xl, ym, zn)
        result[:,i] = value

    return result

# # IMPORTANT:
# # export NUMBA_CUDA_DRIVER="/usr/lib/wsl/lib/libcuda.so.1"
@cuda.jit(fastmath=True, cache=True)#(device=True)
def eval_bfs_sparse_internal_cuda(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, 
              bfs_prim_norms, bfs_expnts, coord, bf_indices, out):
    nao = bf_indices.shape[0]
    ncoord = coord.shape[0]
    indx, igrd = cuda.grid(2)
    if indx<nao and igrd<ncoord:
        ibf = bf_indices[indx]
        coord_bf = bfs_coords[ibf]
        coord_grid = coord[igrd]
        Ni = bfs_contr_prim_norms[ibf]
        lmni = bfs_lmn[ibf]
        x = coord_grid[0] - coord_bf[0]
        y = coord_grid[1] - coord_bf[1]
        z = coord_grid[2] - coord_bf[2]
        # x, y, z = coord_grid[:] - coord_bf[:]
        # exp_sq_term = x**2 + y**2 + z**2
        exp_sq_term = x*x + y*y + z*z
        # if exp_sq_term<40:
        xl = x**lmni[0]
        ym = y**lmni[1]
        zn = z**lmni[2]
        xlymzn = xl*ym*zn
        value = 0.0
        for iprim in range(bfs_nprim[ibf]):
            dik = bfs_coeffs[ibf, iprim] 
            Nik = bfs_prim_norms[ibf, iprim]
            alphaik = bfs_expnts[ibf, iprim]
            value += Nik*dik*math.exp(-alphaik*(exp_sq_term))

        out[igrd,indx] = Ni*xlymzn*value

@cuda.jit(fastmath=True, cache=True, max_registers=50)#(device=True)
def eval_bfs_and_grad_sparse_internal_cuda(bfs_coords, bfs_contr_prim_norms, bfs_nprim, bfs_lmn, bfs_coeffs, 
              bfs_prim_norms, bfs_expnts, coord, bf_indices, out_ao, out_ao_grad):
    nao = bf_indices.shape[0]
    ncoord = coord.shape[0]
    indx, igrd = cuda.grid(2)
    if indx<nao and igrd<ncoord:
        ibf = bf_indices[indx]
        coord_bf = bfs_coords[ibf]
        coord_grid = coord[igrd]
        Ni = bfs_contr_prim_norms[ibf]
        lmni = bfs_lmn[ibf]
        x = coord_grid[0] - coord_bf[0]
        y = coord_grid[1] - coord_bf[1]
        z = coord_grid[2] - coord_bf[2]
        # x, y, z = coord_grid[:] - coord_bf[:]
        # exp_sq_term = x**2 + y**2 + z**2
        x2 = x*x
        y2 = y*y
        z2 = z*z
        # exp_sq_term = x*x + y*y + z*z
        exp_sq_term = x2 + y2 + z2
        xl = x**lmni[0]
        ym = y**lmni[1]
        zn = z**lmni[2]
        # d/dx [x^l exp(-a r^2)] = (l x^(l-1) - 2 a x^(l+1)) exp(-a r^2).  The polynomial term
        # vanishes for l = 0 (never evaluate x**(-1)); for l >= 1 it must be kept even at x = 0,
        # where it is the whole derivative of a p function.  Same as the CPU eval_gto_and_grad.
        if lmni[0] == 0:
            poly_x = 0.0
        else:
            poly_x = lmni[0]*x**(lmni[0]-1)
        if lmni[1] == 0:
            poly_y = 0.0
        else:
            poly_y = lmni[1]*y**(lmni[1]-1)
        if lmni[2] == 0:
            poly_z = 0.0
        else:
            poly_z = lmni[2]*z**(lmni[2]-1)
        xlymzn = xl*ym*zn
        poly_x_ymzn = poly_x*ym*zn
        xl_poly_y_zn = xl*poly_y*zn
        xlym_poly_z = xl*ym*poly_z
        value0 = 0.0
        value1 = 0.0
        value2 = 0.0
        value3 = 0.0
        for iprim in range(bfs_nprim[ibf]):
            dik = bfs_coeffs[ibf, iprim] 
            Nik = bfs_prim_norms[ibf, iprim]
            alphaik = bfs_expnts[ibf, iprim]
            exp = math.exp(-alphaik*(exp_sq_term))
            factor2 = Ni*Nik*dik*exp

            # AO Value
            value0 += factor2*xlymzn
            # Grad x, y, z: polynomial term plus the -2 a x x^l exponent term
            value1 += factor2*(poly_x_ymzn - 2*alphaik*x*xlymzn)
            value2 += factor2*(xl_poly_y_zn - 2*alphaik*y*xlymzn)
            value3 += factor2*(xlym_poly_z - 2*alphaik*z*xlymzn)
            # # Grad x
            # if abs(x-0)<1e-14:
            #     value1 = 0.0
            # else:
            #     factor = (lmni[0]-2*alphaik*x2)
            #     value1 += factor2*xl_1ymzn*factor
            # # # Grad y
            # if abs(y-0)<1e-14:
            #     value2 = 0.0
            # else:
            #     factor = (lmni[1]-2*alphaik*y2)
            #     value2 += factor2*xlym_1zn*factor 
            # # Grad z 
            # if abs(z-0)<1e-14:
            #     value3 = 0.0
            # else:
            #     factor = (lmni[2]-2*alphaik*z2)
            #     value3 += factor2*xlymzn_1*factor

        out_ao[igrd,indx] = value0
        out_ao_grad[0,igrd,indx] = value1
        out_ao_grad[1,igrd,indx] = value2
        out_ao_grad[2,igrd,indx] = value3




# @guvectorize([(int64[:], int64, int64[:])], '(n),()->(n)')
# def g(x, y, res):
#     for i in range(x.shape[0]):
#         res[i] = x[i] + y
# from numba import guvectorize, vectorize
# from numba.types import float64, int64
# import cmath

# # IMPORTANT:
# # export NUMBA_CUDA_DRIVER="/usr/lib/wsl/lib/libcuda.so.1"
# @guvectorize(['void(int64, float64, int64, float64[:,:], float64[:,:], float64[:,:], float64[:], float64[:], float64[:])'],'(),(),(m,o),(m,o),(m,o),(n),(n) -> (n)', nopython=True, target='cuda')
# def g(ibf, Ni, nprim, bfs_coeffs, bfs_prim_norms, bfs_expnts, exp_sq_term, xlymzn_, res):
#     for ik in range(nprim):
#         dik = bfs_coeffs[ibf, ik] 
#         Nik = bfs_prim_norms[ibf, ik]
#         alphaik = bfs_expnts[ibf, ik]
        
#         # res[:] += Ni*Nik*dik*xlymzn_*cp.exp(-alphaik*(exp_sq_term))
#         res[:] = cmath.exp((exp_sq_term))

@fuse(kernel_name='calc_norm')
def calc_norm(x,y,z):
    return x**2 + y**2 + z**2

@fuse(kernel_name='xlymzn')
def xlymzn(x, y, z, l, m, n):
    return (x**l) * (y**m) * (z**n)

# @fuse
# def temp(coord, coord_bf, lmni):
#     x = coord[:,0] - coord_bf[0]
#     y = coord[:,1] - coord_bf[1]
#     z = coord[:,2] - coord_bf[2]
#     exp_sq_term = x**2 + y**2 + z**2
#     xl = x**lmni[0]
#     ym = y**lmni[1]
#     zn = z**lmni[2]
#     return xl,ym,zn, exp_sq_term

@fuse(kernel_name='eval_gto_vectorize_cupy')
def eval_gto_vectorize_cupy(alpha, coeff, exp_sq_term, xlymzn):
    # This function evaluates the value of a given Gaussian primitive 
    # with given values of alpha (exponent), coefficient, and angular momentum.
    value = coeff*xlymzn*cp.exp(-alpha*(exp_sq_term))
    # value = (coeff*(xl*ym*zn)[:,cp.newaxis])*cp.exp(-alpha*exp_sq_term[:,cp.newaxis])
    # value = exp
    
    return value

# Define parallelserial versions of the above functions for use in XC term evaluation, where the parallelization will be done over batches of grid points instead
# Seems like these don't work and the number of threads has to be manually set using numba.set_num_threads
# eval_bfs_sparse_internal = njit(parallel=True, cache=True, nogil=True, fastmath=True, error_model="numpy")(eval_bfs_sparse_internal_)
# eval_bfs_internal = njit(parallel=True, cache=True, nogil=True, fastmath=True, error_model="numpy")(eval_bfs_internal_)
# eval_bfs_sparse_internal_serial = njit(parallel=False, cache=True, nogil=True, fastmath=True, error_model="numpy")(eval_bfs_sparse_internal_)
# eval_bfs_internal_serial = njit(parallel=False, cache=True, nogil=True, fastmath=True, error_model="numpy")(eval_bfs_internal_)
# eval_bfs_and_grad_sparse_internal = njit(parallel=True, cache=True, nogil=True, fastmath=True, error_model="numpy")(eval_bfs_and_grad_sparse_internal_)
# eval_bfs_and_grad_internal = njit(parallel=True, cache=True, nogil=True, fastmath=True, error_model="numpy")(eval_bfs_and_grad_internal_)
# eval_bfs_and_grad_sparse_internal_serial = njit(parallel=False, cache=True, nogil=True, fastmath=True, error_model="numpy")(eval_bfs_and_grad_sparse_internal_)
# eval_bfs_and_grad_internal_serial = njit(parallel=False, cache=True, nogil=True, fastmath=True, error_model="numpy")(eval_bfs_and_grad_internal_)


@njit(parallel=False, cache=True, fastmath=True, error_model="numpy", nogil=True)
def nonzero_ao_indices_batch(coords, bfs_coords, bfs_radius_cutoff):
    """Reference (serial, brute-force) screening of one block of grid points.

    A basis function is significant for the block if at least one of its grid
    points lies within the function's radial cutoff.  Returns a length-``nbf``
    ``uint16`` buffer whose first ``count`` entries are the significant indices
    (ascending), and ``count``.  Kept as the reference implementation for the
    unit tests; :func:`nonzero_ao_indices` uses the parallel
    :func:`nonzero_ao_indices_mask` kernel, which gives identical results.
    """
    nbfs = bfs_coords.shape[0]
    ncoords = coords.shape[0]
    count = 0
    indices = np.zeros((nbfs), dtype='uint16')
    # Loop over the basis functions 
    for ibf in range(nbfs):
        coord_bf = bfs_coords[ibf]
        cutoff = bfs_radius_cutoff[ibf]
        # Loop over the grid points and check if the value of the basis function is greater than the threshold
        for igrd in range(ncoords):
            coord_grid = coords[igrd]
            x = coord_grid[0]-coord_bf[0]
            y = coord_grid[1]-coord_bf[1]
            z = coord_grid[2]-coord_bf[2]
            if (np.sqrt(x**2+y**2+z**2)<cutoff):
                indices[count] = ibf
                count = count + 1
                break

    # Return the indices array and the number of non-zero bfs
    return indices, count


@njit(parallel=True, cache=True, fastmath=True, error_model="numpy", nogil=True)
def nonzero_ao_indices_mask(coords, bfs_coords, bfs_radius_cutoff, blocksize, nblocks, ngrids):
    """Significance mask of shape ``(nblocks + 1, nbf)`` (``uint8``): entry
    ``[iblock, ibf]`` is 1 if some grid point of block ``iblock`` lies within
    the radial cutoff of basis function ``ibf``.

    The blocks are processed in parallel (``prange``; uses the thread count set
    with ``numba.set_num_threads``).  Each block is first enclosed in a bounding
    sphere (its centroid and the largest distance from it), which settles most
    block/function pairs without visiting any grid point: the block lies
    entirely beyond the cutoff (not significant) or entirely within it
    (significant).  Only the remaining pairs fall back to the per-point test,
    which is the same test as in :func:`nonzero_ao_indices_batch`, so the
    result is identical to the brute-force scan.  CPU counterpart of
    :func:`nonzero_ao_indices_batch_cuda`.
    """
    nbfs = bfs_coords.shape[0]
    mask = np.zeros((nblocks + 1, nbfs), dtype=np.uint8)
    margin = 1.0e-10  # keeps the sphere tests clear of rounding at the boundary
    for iblock in prange(nblocks + 1):
        offset = iblock * blocksize
        end = min(offset + blocksize, ngrids)
        npts = end - offset
        if npts > 0:
            # Bounding sphere of the block: centroid and largest distance from it
            cx = 0.0
            cy = 0.0
            cz = 0.0
            for igrd in range(offset, end):
                cx += coords[igrd, 0]
                cy += coords[igrd, 1]
                cz += coords[igrd, 2]
            cx /= npts
            cy /= npts
            cz /= npts
            rad2 = 0.0
            for igrd in range(offset, end):
                x = coords[igrd, 0] - cx
                y = coords[igrd, 1] - cy
                z = coords[igrd, 2] - cz
                d2 = x * x + y * y + z * z
                if d2 > rad2:
                    rad2 = d2
            rad = np.sqrt(rad2)
            for ibf in range(nbfs):
                bx = bfs_coords[ibf, 0]
                by = bfs_coords[ibf, 1]
                bz = bfs_coords[ibf, 2]
                cutoff = bfs_radius_cutoff[ibf]
                dist_centre = np.sqrt((cx - bx) ** 2 + (cy - by) ** 2 + (cz - bz) ** 2)
                if dist_centre - rad > cutoff + margin:
                    continue  # every point of the block is beyond the cutoff
                if dist_centre + rad < cutoff - margin:
                    mask[iblock, ibf] = 1  # every point of the block is within the cutoff
                    continue
                # Sphere straddles the cutoff: same per-point test as the reference kernel
                for igrd in range(offset, end):
                    x = coords[igrd, 0] - bx
                    y = coords[igrd, 1] - by
                    z = coords[igrd, 2] - bz
                    if np.sqrt(x * x + y * y + z * z) < cutoff:
                        mask[iblock, ibf] = 1
                        break
    return mask


def nonzero_ao_indices(basis, coords, blocksize, nblocks, ngrids):
    """For each block of ``blocksize`` grid points (``nblocks + 1`` blocks in
    total, the last one short or empty), find the basis functions that have a
    non-negligible value somewhere in the block, i.e. whose radial cutoff
    (``basis.bfs_radius_cutoff``) reaches at least one of its points.

    The work is done by the parallel :func:`nonzero_ao_indices_mask` kernel.

    Returns
    -------
    list_nonzero_indices : list of ``uint16`` arrays, one per block, ascending
    count_nonzero_indices : list of int, the number of entries of each array
    """
    nbfs = basis.bfs_nao
    if nbfs - 1 > np.iinfo(np.uint16).max:
        raise ValueError('nonzero_ao_indices stores basis-function indices as uint16: '
                         + str(nbfs) + ' basis functions exceed the supported '
                         + str(np.iinfo(np.uint16).max + 1) + '.')
    bfs_coords = np.ascontiguousarray(basis.bfs_coords, dtype=np.float64)
    bfs_radius_cutoff = np.ascontiguousarray(basis.bfs_radius_cutoff, dtype=np.float64)
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    mask = nonzero_ao_indices_mask(coords, bfs_coords, bfs_radius_cutoff, blocksize, nblocks, ngrids)
    list_nonzero_indices = []
    count_nonzero_indices = []
    for iblock in range(nblocks + 1):
        indices = np.flatnonzero(mask[iblock]).astype(np.uint16)
        list_nonzero_indices.append(indices)
        count_nonzero_indices.append(int(indices.shape[0]))
    return list_nonzero_indices, count_nonzero_indices


@cuda.jit(fastmath=True, cache=True)
def nonzero_ao_indices_batch_cuda(coords, bfs_coords, bfs_radius_cutoff, nblocks, blocksize, ngrids, nbfs, nonzero_indices_mask):
    iblock, ibf = cuda.grid(2)
    if iblock<(nblocks+1) and ibf<nbfs:
        coord_bf = bfs_coords[ibf]
        offset = iblock*blocksize
        # Loop over the grid points and check if the value of the basis function is greater than the threshold
        for igrd in range(offset,  imin(offset+blocksize, ngrids)):
            coord_grid = coords[igrd]
            x = coord_grid[0]-coord_bf[0]
            y = coord_grid[1]-coord_bf[1]
            z = coord_grid[2]-coord_bf[2]
            if (math.sqrt(x**2+y**2+z**2)<bfs_radius_cutoff[ibf]):
                nonzero_indices_mask[iblock, ibf] = 1
                break


def nonzero_ao_indices_cupy(basis, coords, blocksize, nblocks, ngrids, cp_stream=None):
    #TODO: Parallelize for multiple GPU case using joblib
    # For a given set of grids and the batch/block size
    # it calculates the list of indices for each block
    # that corresponds to the basis functions which 
    # have non-zero contributions to those batches/blocks.
    # It also returns the number of such significant bfs
    # for each block/batch.
    # NOTE: ONLY CUPY STREAMS ARE EXPECTED
    if cp_stream is None:
        device = 0
        cp.cuda.Device(device).use()
        cp_stream = cp.cuda.Stream(non_blocking = True)
        nb_stream = cuda.external_stream(cp_stream.ptr)
        cp_stream.use()
    else:
        nb_stream = cuda.external_stream(cp_stream.ptr)
        cp_stream.use()
    bfs_coords = cp.array([basis.bfs_coords])[0]
    bfs_radius_cutoff = cp.asarray(basis.bfs_radius_cutoff)
    # Calculate the value of basis functions for all grid points in batches
    # and find the indices of basis functions that have a significant contribution to those batches for each batch
    nonzero_indices_mask = cp.zeros((nblocks+1, basis.bfs_nao), dtype='uint8')

    coords = cp.asarray(coords, dtype=cp.float64)
    thread_x = min(nblocks+1, 4) #iblock
    thread_y = min(basis.bfs_nao, 128) #ibf
    blocks_per_grid = ((nblocks+1 + (thread_x - 1))//thread_x, (basis.bfs_nao + (thread_y - 1))//thread_y)
    # print(blocks_per_grid) 
    nonzero_ao_indices_batch_cuda[blocks_per_grid, (thread_x, thread_y), nb_stream](coords, bfs_coords, bfs_radius_cutoff, nblocks, blocksize, ngrids, basis.bfs_nao, nonzero_indices_mask)
    # cuda.synchronize()
    list_nonzero_indices = []
    count_nonzero_indices = []
    for iblock in range(nblocks+1):
        list_ = [a.astype(cp.uint16) for a in nonzero_indices_mask[iblock].nonzero()][0]
        list_nonzero_indices.append(list_)
        count_nonzero_indices.append(list_.shape[0])

    # cuda.synchronize()
    cp_stream.synchronize()
    cp.cuda.Stream.null.synchronize()
        # cp._default_memory_pool.free_all_blocks()
    
    return list_nonzero_indices, count_nonzero_indices

@cuda.jit(fastmath=True, cache=True, max_registers=64)
def eval_bfs_grad_and_hess_sparse_internal_cuda(bfs_coords, bfs_contr_prim_norms, bfs_nprim,
                                                bfs_lmn, bfs_coeffs, bfs_prim_norms, bfs_expnts,
                                                coord, bf_indices, out_ao, out_ao_grad,
                                                out_ao_hess):
    """Device version of :func:`eval_bfs_grad_and_hess_sparse_internal_serial`.

    Fills the AO values, the three first derivatives and the six independent second derivatives
    (ordered xx, xy, xz, yy, yz, zz) of the screened basis functions on a block of grid points.
    The XC gradient needs the Hessian for any non-LDA functional and for the grid-response term.
    """
    nao = bf_indices.shape[0]
    ncoord = coord.shape[0]
    indx, igrd = cuda.grid(2)
    if indx >= nao or igrd >= ncoord:
        return

    ibf = bf_indices[indx]
    x = coord[igrd, 0] - bfs_coords[ibf, 0]
    y = coord[igrd, 1] - bfs_coords[ibf, 1]
    z = coord[igrd, 2] - bfs_coords[ibf, 2]
    exponent_dist_sq = x * x + y * y + z * z

    Ni = bfs_contr_prim_norms[ibf]
    lx = bfs_lmn[ibf, 0]
    ly = bfs_lmn[ibf, 1]
    lz = bfs_lmn[ibf, 2]

    xl = x ** lx
    ym = y ** ly
    zn = z ** lz

    value = 0.0
    gx = 0.0
    gy = 0.0
    gz = 0.0
    hxx = 0.0
    hxy = 0.0
    hxz = 0.0
    hyy = 0.0
    hyz = 0.0
    hzz = 0.0

    for ik in range(bfs_nprim[ibf]):
        alpha = bfs_expnts[ibf, ik]
        pref = (Ni * bfs_prim_norms[ibf, ik] * bfs_coeffs[ibf, ik]
                * math.exp(-alpha * exponent_dist_sq))
        two_alpha = 2.0 * alpha
        four_alpha_sq = two_alpha * two_alpha

        # d/dx [x^l e] = (l x^(l-1) - 2 a x^(l+1)) e
        # d2/dx2 [x^l e] = (l(l-1) x^(l-2) - 2 a (2l+1) x^l + 4 a^2 x^(l+2)) e
        if lx == 0:
            fx = 1.0
            dfx = -two_alpha * x
            d2fx = -two_alpha + four_alpha_sq * x * x
        else:
            fx = xl
            dfx = lx * x ** (lx - 1) - two_alpha * x * xl
            d2fx = -two_alpha * (2 * lx + 1) * xl + four_alpha_sq * x * x * xl
            if lx > 1:
                d2fx += lx * (lx - 1) * x ** (lx - 2)

        if ly == 0:
            fy = 1.0
            dfy = -two_alpha * y
            d2fy = -two_alpha + four_alpha_sq * y * y
        else:
            fy = ym
            dfy = ly * y ** (ly - 1) - two_alpha * y * ym
            d2fy = -two_alpha * (2 * ly + 1) * ym + four_alpha_sq * y * y * ym
            if ly > 1:
                d2fy += ly * (ly - 1) * y ** (ly - 2)

        if lz == 0:
            fz = 1.0
            dfz = -two_alpha * z
            d2fz = -two_alpha + four_alpha_sq * z * z
        else:
            fz = zn
            dfz = lz * z ** (lz - 1) - two_alpha * z * zn
            d2fz = -two_alpha * (2 * lz + 1) * zn + four_alpha_sq * z * z * zn
            if lz > 1:
                d2fz += lz * (lz - 1) * z ** (lz - 2)

        value += pref * fx * fy * fz
        gx += pref * dfx * fy * fz
        gy += pref * fx * dfy * fz
        gz += pref * fx * fy * dfz
        hxx += pref * d2fx * fy * fz
        hxy += pref * dfx * dfy * fz
        hxz += pref * dfx * fy * dfz
        hyy += pref * fx * d2fy * fz
        hyz += pref * fx * dfy * dfz
        hzz += pref * fx * fy * d2fz

    out_ao[igrd, indx] = value
    out_ao_grad[0, igrd, indx] = gx
    out_ao_grad[1, igrd, indx] = gy
    out_ao_grad[2, igrd, indx] = gz
    out_ao_hess[0, igrd, indx] = hxx
    out_ao_hess[1, igrd, indx] = hxy
    out_ao_hess[2, igrd, indx] = hxz
    out_ao_hess[3, igrd, indx] = hyy
    out_ao_hess[4, igrd, indx] = hyz
    out_ao_hess[5, igrd, indx] = hzz
