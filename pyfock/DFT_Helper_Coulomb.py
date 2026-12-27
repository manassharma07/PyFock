import pyfock.Mol as Mol
import pyfock.Basis as Basis
import pyfock.Integrals as Integrals
import pyfock.Basis_cupy as Basis_cupy
from timeit import default_timer as timer
import numba
import numpy as np
from numpy.linalg import eig, multi_dot as dot
import scipy 
try:
    import cupy as cp
    from cupy import fuse
    import cupyx
    CUPY_AVAILABLE = True
except Exception as e:
    CUPY_AVAILABLE = False
    pass
from threadpoolctl import ThreadpoolController, threadpool_info, threadpool_limits
from opt_einsum import contract



def density_fitting_prelims_for_DFT_development(mol, basis, auxbasis, dftObj, T, dmat, use_gpu=False, keep_ints3c2e_in_gpu=True, threshold_schwarz=1e-9, strict_schwarz=False, rys=True, DF_algo=6, cholesky=True):
    startCoulomb = timer()
    if not rys:
        if DF_algo>4:
            print('ERROR: Density fitting algorithms 4 and higher are only supported if rys quadrature is enabled! Please pass rys=True to the scf function.')
            exit()
    
    # List of stuff that would be returned
    H = None # In case of strict schwarz and algorithm 6
    V = None
    ints3c2e = None
    ints2c2e = None
    ints2c2e_sph = None
    nsignificant = None
    indicesA = None
    indicesB = None
    indicesC = None
    offsets_3c2e = None
    indices = None
    ints4c2e_diag = None
    sqrt_ints4c2e_diag = None
    sqrt_diag_ints2c2e = None
    indices_dmat_tri = None
    indices_dmat_tri_2 = None
    df_coeff0 = None
    Qpq = None
    cho_decomp_ints2c2e = None
    durationDF_cholesky = 0

    # With SAOs the auxiliary functions are spherical, represented in the Cartesian ones: the metric
    # becomes P V P^T with the block-diagonal projector P = sph2cart_basis() @ cart2sph_basis() (per shell
    # pinv(T_l) T_l, the identity for s and p shells), applied shell by shell in place
    # (Basis.spherical_projection_inplace, Basis_cupy on the GPU) without the dense transformation matrices.

    # exact (RI) exchange is needed for HF and for global hybrid functionals
    rihf = (isinstance(dftObj.xc, str) and dftObj.xc == 'HF') or getattr(dftObj, 'exx_coef', 0.0) > 0
    diag_pseudo_cart = None
    print('Stricter version of Schwarz screening: ', strict_schwarz, flush=True)
    print('\nCalculating three centered two electron and two-centered two-electron integrals...\n\n', flush=True)
    if rys:
        start2c2e = timer()
        if not use_gpu:
            ints2c2e = Integrals.rys_2c2e_symm(auxbasis)
            if dftObj.sao:
                eps = 1e-12
                if rihf and DF_algo == 11:
                    # RI-HF with DF_algo=11 fits in the spherical space (CAO --> SAO, shell block by
                    # shell block); of the pseudo-Cartesian metric P V P^T only the diagonal (Schwarz
                    # bounds) is needed, and it only involves the diagonal shell blocks.
                    diag_pseudo_cart = auxbasis.spherical_projection_diagonal(ints2c2e) + eps
                    ints2c2e = ints2c2e_sph = auxbasis.cart2sph_operator_blockwise(ints2c2e)
                else:
                    # CAO --> SAO --> CAO, so that the Cartesian functions lose the extra information
                    # they had: P V P^T, in place
                    auxbasis.spherical_projection_inplace(ints2c2e)
                    diag = np.arange(ints2c2e.shape[0])
                    ints2c2e[diag, diag] += eps
        else:
            ints2c2e = Integrals.rys_2c2e_symm_cupy(auxbasis)
            if dftObj.sao:
                eps = 1e-12
                if rihf and DF_algo == 11:
                    # RI-HF fits in the spherical space on the GPU as well (Integrals.df_algo11_exchange_cupy);
                    # of the pseudo-Cartesian metric only the diagonal (Schwarz bounds of the plan) is needed.
                    diag_pseudo_cart = cp.asnumpy(Basis_cupy.spherical_projection_diagonal_cupy(ints2c2e, auxbasis)) + eps
                    ints2c2e = ints2c2e_sph = Basis_cupy.cart2sph_operator_cupy(ints2c2e, auxbasis)
                else:
                    # P V P^T in place, as on the CPU
                    Basis_cupy.spherical_projection_inplace_cupy(ints2c2e, auxbasis)
                    diag = cp.arange(ints2c2e.shape[0])
                    ints2c2e[diag, diag] += eps
        duration2c2e = timer() - start2c2e
        print('Time taken for two-centered two-electron integrals '+str(round(duration2c2e, 2))+' seconds.\n', flush=True)
        if DF_algo==4: #Triangular version
            ints3c2e = Integrals.rys_3c2e_tri(basis, auxbasis)
            # ints3c2e_pyscf = Integrals.rys_3c2e_tri(basis, auxbasis)
            # print(ints3c2e_pyscf.shape)
        elif DF_algo==5:
            print('\n\nPerforming Schwarz screening...')
            # threshold_schwarz = 1e-11
            print('Threshold ', threshold_schwarz)
            startSchwarz = timer()
            nints3c2e_tri = int(basis.bfs_nao*(basis.bfs_nao+1)/2.0)*auxbasis.bfs_nao
            nints3c2e = basis.bfs_nao*basis.bfs_nao*auxbasis.bfs_nao
            # This is based on Schwarz inequality screening
            # Diagonal elements of ERI 4c2e array
            ints4c2e_diag = Integrals.schwarz_helpers.eri_4c2e_diag(basis)
            # Calculate the indices of the ints3c2e array based on Schwarz inequality
            indices_temp = Integrals.schwarz_helpers.calc_indices_3c2e_schwarz(ints4c2e_diag, ints2c2e, basis.bfs_nao, auxbasis.bfs_nao, threshold_schwarz)
            print('Size of temporary array used to calculate the significant indices of 3c2e ERI in GB ', indices_temp.nbytes/1e9, flush=True)
            if basis.bfs_nao<65500 and auxbasis.bfs_nao<65500:
                indices = [a.astype(np.uint16) for a in indices_temp.nonzero()] # Will work as long as the no. of max(Bfs,auxbfs) is less than 65535
            else:
                indices = [a.astype(np.uint32) for a in indices_temp.nonzero()] # Will work as long as the no. of Bfs/auxbfs is less than 4294967295
            
            # Get rid of temp variables
            indices_temp=0
            
            print('Size of permanent array storing the significant indices of 3c2e ERI in GB ', indices[0].nbytes/1e9+indices[1].nbytes/1e9+indices[2].nbytes/1e9, flush=True)

            nsignificant = len(indices[0])
            print('No. of elements in the standard three-centered two electron ERI tensor: ', nints3c2e, flush=True)
            print('No. of elements in the triangular three-centered two electron ERI tensor: ', nints3c2e_tri, flush=True)
            print('No. of significant triplets based on Schwarz inequality and triangularity: ' + str(nsignificant) + ' or '+str(np.round(nsignificant/nints3c2e*100,1)) + '% of original', flush=True)
            print('Schwarz screening done!')
            durationSchwarz = timer() - startSchwarz
            print('Time taken '+str(round(durationSchwarz, 2))+' seconds.\n', flush=True)
            
            ints3c2e = Integrals.schwarz_helpers.rys_3c2e_tri_schwarz(basis, auxbasis, indices[0], indices[1], indices[2])
            # ints3c2e = Integrals.schwarz_helpers.rys_3c2e_tri_schwarz_sparse(basis, auxbasis, indices[0], indices[1], indices[2])
            # print('here')
            # indices_ssss = []
            # for itemp in range(indices[0].shape[0]):
            #     i = indices[0][itemp]
            #     j = indices[1][itemp] 
            #     offset = int(i*(i+1)/2)
            #     indices_ssss.append(j + offset)
            # coords = np.array([np.array(indices_ssss), indices[2]])
            # print(coords)
            # print(indices)
            # ints3c2e = sparse.COO(coords, ints3c2e, shape=(int(basis.bfs_nao*(basis.bfs_nao+1)/2.0), auxbasis.bfs_nao))
            # print('here')
            # Get rid of variables no longer needed
            indices=0
        elif DF_algo==6:
            # TODO: The Schwarz can also be made more efficient (work on this)
            # Takes a lot of time and most of the stuff is only done serially
            # Also gets slower with more number of cores
            print('\n\nPerforming Schwarz screening...')
            # threshold_schwarz = 1e-09
            print('Threshold ', threshold_schwarz)
            startSchwarz = timer()
            nints3c2e_tri = int(basis.bfs_nao*(basis.bfs_nao+1)/2.0)*auxbasis.bfs_nao
            nints3c2e = basis.bfs_nao*basis.bfs_nao*auxbasis.bfs_nao
            # This is based on Schwarz inequality screening
            # Diagonal elements of ERI 4c2e array
            duration_4c2e_diag = 0.0
            start_4c2e_diag = timer()
            ints4c2e_diag = Integrals.schwarz_helpers.eri_4c2e_diag(basis)
            duration_4c2e_diag = timer() - start_4c2e_diag
            print('Time taken to evaluate the "diagonal" of 4c2e ERI tensor: ', round(duration_4c2e_diag, 2))
            
            # Calculate the square roots required for 
            duration_square_roots = 0.0
            start_square_roots = timer()
            sqrt_ints4c2e_diag = np.sqrt(np.abs(ints4c2e_diag))
            sqrt_diag_ints2c2e = np.sqrt(np.abs(np.diag(ints2c2e)))
            duration_square_roots = timer() - start_square_roots
            print('Time taken to evaluate the square roots needed: ', round(duration_square_roots, 2))
            # print(ints4c2e_diag.max())
            # print(ints4c2e_diag.min())
            # print(ints2c2e.max())
            # print(np.diag(ints2c2e).min())

            # Create a mask for dmat based on sqrt_ints4c2e_diag
            # Create a boolean mask for elements satisfying the condition
            # mask = sqrt_ints4c2e_diag**2 < 1e-17

            # bfs_coords = np.array([basis.bfs_coords])[0]
            # bfs_radius_cutoff = np.array([basis.bfs_radius_cutoff])[0]
            auxbfs_lm = np.array(auxbasis.bfs_lm)

            # Calculate the indices of the ints3c2e array based on Schwarz inequality
            # indices_temp = Integrals.schwarz_helpers.calc_indices_3c2e_schwarz(ints4c2e_diag, ints2c2e, basis.bfs_nao, auxbasis.bfs_nao, threshold_schwarz)
            # print('Size of temporary array used to calculate the significant indices of 3c2e ERI in GB ', indices_temp.nbytes/1e9, flush=True)
            # print('here2')
            # if basis.bfs_nao<65500 and auxbasis.bfs_nao<65500:
            #     indices = [a.astype(np.uint16) for a in indices_temp.nonzero()] # Will work as long as the no. of max(Bfs,auxbfs) is less than 65535
            # else:
            #     indices = [a.astype(np.uint32) for a in indices_temp.nonzero()] # Will work as long as the no. of Bfs/auxbfs is less than 4294967295
            chunksize = int(1e9) # Results in 2 GB chunks
            duration_indices_calc = 0.0
            duration_concatenation = 0.0
            start_indices_calc = timer()
            # indices_temp = []
            ijk = [0, 0, 0]
            if chunksize<nints3c2e_tri:
                nchunks = nints3c2e_tri//chunksize + 1
            else:
                nchunks=1
            indicesA = None
            for ichunk in range(nchunks):
                # indices_temp = Integrals.schwarz_helpers.calc_indices_3c2e_schwarz2(sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, min(chunksize, nints3c2e_tri), basis.bfs_nao, auxbasis.bfs_nao, ijk[0], ijk[1], ijk[2], threshold_schwarz, strict_schwarz)
                # The following leads to slightly more savings in terms of number of integrals calculated and stored as well as the number of indices to be stored
                indices_temp = Integrals.schwarz_helpers.calc_indices_3c2e_schwarz_fine(sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, min(chunksize, nints3c2e_tri), basis.bfs_nao, auxbasis.bfs_nao, ijk[0], ijk[1], ijk[2], threshold_schwarz, strict_schwarz, auxbfs_lm)
                
                ijk = indices_temp[3]
                count = indices_temp[4]
                # start_concatenation = timer()
                if indicesA is not None and count>0:
                    indicesA = np.concatenate([indicesA, indices_temp[0][0:count]])
                    indicesB = np.concatenate([indicesB, indices_temp[1][0:count]])
                    indicesC = np.concatenate([indicesC, indices_temp[2][0:count]])
                else:
                    
                    indicesA = indices_temp[0][0:count]
                    indicesB = indices_temp[1][0:count]
                    indicesC = indices_temp[2][0:count]
                # duration_concatenation += timer() - start_concatenation
                # Get rid of temp variables
                    del indices_temp
                    
                # Break out of the for loop if the nol. of significant triplets found is less than the chunksize 
                # This is because, it means that there are no more significant triplets to be found from all possible configurations. 
                if count<chunksize: 
                    break
            
            duration_indices_calc += timer() - start_indices_calc
            print('Time for significant indices evaluation: ', round(duration_indices_calc, 2))
            # print('Time for array concatenation: ', duration_concatenation)

            # Get rid of temp variables
            count = None
            indices_temp = None
            ijk = None
            del indices_temp
            del ijk
            del count
            
            print('Size of permanent array storing the significant indices of 3c2e ERI in GB ', indicesA.nbytes/1e9+indicesB.nbytes/1e9+indicesC.nbytes/1e9, flush=True)

            nsignificant = len(indicesA)
            print('No. of elements in the standard three-centered two electron ERI tensor: ', nints3c2e, flush=True)
            print('No. of elements in the triangular three-centered two electron ERI tensor: ', nints3c2e_tri, flush=True)
            print('No. of significant triplets based on Schwarz inequality and triangularity: ' + str(nsignificant) + ' or '+str(np.round(nsignificant/nints3c2e*100,1)) + '% of original', flush=True)
            print('Schwarz screening done!')
            durationSchwarz = timer() - startSchwarz
            print('Total time taken for Schwarz screening '+str(round(durationSchwarz, 2))+' seconds.\n', flush=True)
            
            ints3c2e = Integrals.schwarz_helpers.rys_3c2e_tri_schwarz_sparse(basis, auxbasis, indicesA, indicesB, indicesC)

            if strict_schwarz:
                start_strict_schwarz_nuc_mat = timer()
                if not use_gpu:
                    V = Integrals.nuc_mat_symm(basis, mol, None, sqrt_ints4c2e_diag)
                else:
                    V = Integrals.nuc_mat_symm_cupy(basis, mol, None, None, sqrt_ints4c2e_diag) 
                    # V = cp.asarray(Integrals.nuc_mat_symm(basis, mol, None, sqrt_ints4c2e_diag))
                H = T + V
                duration_strict_schwarz_nuc_mat = timer() - start_strict_schwarz_nuc_mat
                print('Time taken to evaluate the nuclear potential matrix with strict Schwarz screening: ', round(duration_strict_schwarz_nuc_mat, 2), flush=True)
            # The following uses joblib to parallelize instead
            # ints3c2e = Integrals.schwarz_helpers.rys_3c2e_tri_schwarz_sparse2(basis, auxbasis, indicesA, indicesB, indicesC, ncores)
            # print(ints3c2e)

            # Some tests to see how many useless integrals are still being evaluated after Schwarz screening
            # mask = np.abs(ints3c2e) < 1e-8
            # count_below_threshold = np.count_nonzero(mask)

            # print("Number of elements below 1e-9:", count_below_threshold)
            # print('Percentage of total 3c2e integrals: ', np.round(count_below_threshold/nints3c2e*100,1))
            # ints3c2e[mask] = 0.0
            
            
        elif DF_algo==7:
            print('\n\nPerforming Schwarz screening...')
            # threshold_schwarz = 1e-11
            print('Threshold ', threshold_schwarz)
            startSchwarz = timer()
            nints3c2e_tri = int(basis.bfs_nao*(basis.bfs_nao+1)/2.0)*auxbasis.bfs_nao
            nints3c2e = basis.bfs_nao*basis.bfs_nao*auxbasis.bfs_nao
            # This is based on Schwarz inequality screening
            # Diagonal elements of ERI 4c2e array
            ints4c2e_diag = Integrals.schwarz_helpers.eri_4c2e_diag(basis)
            bfs_shell_index = np.array([basis.bfs_shell_index], dtype=np.uint16)[0]
            print(bfs_shell_index)
            auxbfs_shell_index = np.array([auxbasis.bfs_shell_index], dtype=np.uint16)[0]
            bfs_nbfshell = np.array([basis.bfs_nbfshell], dtype=np.uint8)[0]
            auxbfs_nbfshell = np.array([auxbasis.bfs_nbfshell], dtype=np.uint8)[0]
            # Calculate significant shell indices
            chunksize = int(1e9)
            # indices_temp = []
            ijk = [0, 0, 0]
            if chunksize<nints3c2e_tri:
                nchunks = nints3c2e_tri//chunksize + 1
            else:
                nchunks=1
            indicesA = None
            for ichunk in range(nchunks):
                indices_temp = Integrals.schwarz_helpers.calc_indices_3c2e_schwarz_shells(ints4c2e_diag, ints2c2e, min(chunksize, nints3c2e_tri), basis.bfs_nao, auxbasis.bfs_nao, ijk[0], ijk[1], ijk[2], bfs_shell_index, auxbfs_shell_index, threshold_schwarz)
                ijk = indices_temp[3]
                count = indices_temp[4]
                if indicesA is not None and count>0:
                    indicesA_shell = np.concatenate([indicesA, indices_temp[0][0:count]])
                    indicesB_shell = np.concatenate([indicesB, indices_temp[1][0:count]])
                    indicesC_shell = np.concatenate([indicesC, indices_temp[2][0:count]])
                else:
                    
                    indicesA_shell = indices_temp[0][0:count]
                    indicesB_shell = indices_temp[1][0:count]
                    indicesC_shell = indices_temp[2][0:count]
                # Break out of the for loop if the nol. of significant triplets found is less than the chunksize 
                # This is because, it means that there are no more significant triplets to be found from all possible configurations. 
                if count<chunksize: 
                    break

            # Get rid of temp variables
            indices_temp=0
            ijk = 0
            
            print('Size of permanent array storing the significant shell indices of 3c2e ERI in GB ', indicesA_shell.nbytes/1e9+indicesB_shell.nbytes/1e9+indicesC_shell.nbytes/1e9, flush=True)
            print(indicesA_shell)
            print(len(indicesA_shell))
            print(indicesB_shell)
            print(len(indicesB_shell))
            print(indicesC_shell)
            print(len(indicesC_shell))
            nsignificant = np.sum(np.multiply(np.multiply(bfs_nbfshell[indicesA_shell], bfs_nbfshell[indicesB_shell]), auxbfs_nbfshell[indicesC_shell]))
            print(bfs_nbfshell[indicesA_shell]) 
            print(np.sum(basis.shells))
            print(np.sum(auxbasis.shells))
            print('No. of elements in the standard three-centered two electron ERI tensor: ', nints3c2e, flush=True)
            print('No. of elements in the triangular three-centered two electron ERI tensor: ', nints3c2e_tri, flush=True)
            print('No. of significant triplets based on Schwarz inequality and triangularity: ' + str(nsignificant) + ' or '+str(np.round(nsignificant/nints3c2e*100,1)) + '% of original', flush=True)
            print('Schwarz screening done!')
            durationSchwarz = timer() - startSchwarz
            print('Time taken '+str(round(durationSchwarz, 2))+' seconds.\n', flush=True)
            

            ints3c2e = Integrals.schwarz_helpers.rys_3c2e_tri_schwarz_sparse(basis, auxbasis, indicesA, indicesB, indicesC)
        elif DF_algo==8:
            print('\n\nCalculating total no. of non-negligible three-centered two electron integrals based on Schwarz inequality...')
            print('Schwarz threshold ', threshold_schwarz)
            startSchwarz = timer()
            nints3c2e_tri = int(basis.bfs_nao*(basis.bfs_nao+1)/2.0)*auxbasis.bfs_nao
            nints3c2e = basis.bfs_nao*basis.bfs_nao*auxbasis.bfs_nao
            # This is based on Schwarz inequality screening
            # Diagonal elements of ERI 4c2e array
            duration_4c2e_diag = 0.0
            start_4c2e_diag = timer()
            ints4c2e_diag = Integrals.schwarz_helpers.eri_4c2e_diag(basis)
            duration_4c2e_diag = timer() - start_4c2e_diag
            print('Time taken to evaluate the "diagonal" of 4c2e ERI tensor: ', round(duration_4c2e_diag, 2))
            
            # Calculate the square roots required for 
            duration_square_roots = 0.0
            start_square_roots = timer()
            sqrt_ints4c2e_diag = np.sqrt(np.abs(ints4c2e_diag))
            sqrt_diag_ints2c2e = np.sqrt(np.abs(np.diag(ints2c2e)))
            duration_square_roots = timer() - start_square_roots
            print('Time taken to evaluate the square roots needed: ', round(duration_square_roots, 2))

            start_indices_calc = timer()
            count_significant = Integrals.schwarz_helpers.calc_count_3c2e_schwarz(sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, basis.bfs_nao, auxbasis.bfs_nao, threshold_schwarz)
            
            duration_indices_calc = timer() - start_indices_calc
            print('Time for total significant integral count calculation: ', round(duration_indices_calc, 2))
            # print('Time for array concatenation: ', duration_concatenation)

            
            print('No. of elements in the standard three-centered two electron ERI tensor: ', nints3c2e, flush=True)
            print('No. of elements in the triangular three-centered two electron ERI tensor: ', nints3c2e_tri, flush=True)
            print('No. of significant triplets based on Schwarz inequality and triangularity: ' + str(count_significant) + ' or '+str(np.round(count_significant/nints3c2e*100,1)) + '% of original', flush=True)
            print('Schwarz screening partially done!')
            durationSchwarz = timer() - startSchwarz
            print('Total time taken for Schwarz screening (partial) '+str(round(durationSchwarz, 2))+' seconds.\n', flush=True)
            
            # The following works alright, except it is not very parallel efficient (this uses prange)
            ints3c2e = Integrals.schwarz_helpers.rys_3c2e_tri_schwarz_sparse_algo8(basis, auxbasis, count_significant, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold_schwarz)
        elif DF_algo==9:
            print('\n\nPerforming Schwarz screening...')
            print('Threshold ', threshold_schwarz)
            startSchwarz = timer()
            nints3c2e_tri = int(basis.bfs_nao*(basis.bfs_nao+1)/2.0)*auxbasis.bfs_nao
            nints3c2e = basis.bfs_nao*basis.bfs_nao*auxbasis.bfs_nao
            # This is based on Schwarz inequality screening
            # Diagonal elements of ERI 4c2e array
            duration_4c2e_diag = 0.0
            start_4c2e_diag = timer()
            ints4c2e_diag = Integrals.schwarz_helpers.eri_4c2e_diag(basis)
            duration_4c2e_diag = timer() - start_4c2e_diag
            print('Time taken to evaluate the "diagonal" of 4c2e ERI tensor: ', round(duration_4c2e_diag, 2))
            
            # Calculate the square roots required for 
            duration_square_roots = 0.0
            start_square_roots = timer()
            sqrt_ints4c2e_diag = np.sqrt(np.abs(ints4c2e_diag))
            sqrt_diag_ints2c2e = np.sqrt(np.abs(np.diag(ints2c2e)))
            duration_square_roots = timer() - start_square_roots
            print('Time taken to evaluate the square roots needed: ', round(duration_square_roots, 2))

            chunksize = int(1e9) # Results in 2 GB chunks
            duration_indices_calc = 0.0
            duration_concatenation = 0.0
            start_indices_calc = timer()
            # indices_temp = []
            ijk = [0, 0, 0]
            if chunksize<nints3c2e_tri:
                nchunks = nints3c2e_tri//chunksize + 1
            else:
                nchunks=1
            indicesB = None
            for ichunk in range(nchunks):
                indices_temp = Integrals.schwarz_helpers.calc_indices_3c2e_schwarz3(sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, min(chunksize, nints3c2e_tri), basis.bfs_nao, auxbasis.bfs_nao, ijk[0], ijk[1], ijk[2], threshold_schwarz)
                ijk = indices_temp[3]
                count = indices_temp[4]
                print(count)
                # start_concatenation = timer()
                if indicesB is not None and count>0:
                    offset = np.concatenate([offset, indices_temp[0][0:np.argmax(indices_temp[0])]])
                    indicesB = np.concatenate([indicesB, indices_temp[1][0:count]])
                    indicesC = np.concatenate([indicesC, indices_temp[2][0:count]])
                else:
                    
                    offset = indices_temp[0][0:np.argmax(indices_temp[0])]
                    indicesB = indices_temp[1][0:count]
                    indicesC = indices_temp[2][0:count]
                # duration_concatenation += timer() - start_concatenation
                # Break out of the for loop if the nol. of significant triplets found is less than the chunksize 
                # This is because, it means that there are no more significant triplets to be found from all possible configurations. 
                if count<chunksize: 
                    break
            
            duration_indices_calc += timer() - start_indices_calc
            print('Time for significant indices evaluation: ', duration_indices_calc)
            # print('Time for array concatenation: ', duration_concatenation)

            # Get rid of temp variables
            indices_temp=0
            ijk = 0
            
            print('Size of permanent array storing the significant indices of 3c2e ERI in GB ', offset.nbytes/1e9+indicesB.nbytes/1e9+indicesC.nbytes/1e9, flush=True)

            nsignificant = len(indicesB)
            print('No. of elements in the standard three-centered two electron ERI tensor: ', nints3c2e, flush=True)
            print('No. of elements in the triangular three-centered two electron ERI tensor: ', nints3c2e_tri, flush=True)
            print('No. of significant triplets based on Schwarz inequality and triangularity: ' + str(nsignificant) + ' or '+str(np.round(nsignificant/nints3c2e*100,1)) + '% of original', flush=True)
            print('Schwarz screening done!')
            durationSchwarz = timer() - startSchwarz
            print('Total time taken for Schwarz screening '+str(round(durationSchwarz, 2))+' seconds.\n', flush=True)
            
            # print(offset)
            ints3c2e = Integrals.schwarz_helpers.rys_3c2e_tri_schwarz_sparse_algo9(basis, auxbasis, offset, indicesB, indicesC)
            # The following uses joblib to parallelize instead
            # ints3c2e = Integrals.schwarz_helpers.rys_3c2e_tri_schwarz_sparse2(basis, auxbasis, indicesA, indicesB, indicesC, ncores)
            
            # print(ints3c2e)

            # Some tests to see how many useless integrals are still being evaluated after Schwarz screening
            # mask = np.abs(ints3c2e) < 1e-9
            # count_below_threshold = np.count_nonzero(mask)

            # print("Number of elements below 1e-9:", count_below_threshold)
            # print('Percentage of total calculated: ', count_below_threshold/nsignificant*100)
            # ints3c2e[mask] = 0.0
        elif DF_algo==10:
            # Default algorithm. The screened (ij|P) are kept in the sparse triangular
            # layout of Integrals.df_algo10_helpers (see that module's docstring).
            print('\n\nPerforming Schwarz screening...')
            print('Threshold ', threshold_schwarz)
            startSchwarz = timer()
            nints3c2e_tri = int(basis.bfs_nao*(basis.bfs_nao+1)/2.0)*auxbasis.bfs_nao
            nints3c2e = basis.bfs_nao*basis.bfs_nao*auxbasis.bfs_nao
            # Diagonal elements (ij|ij) of the 4c2e ERI tensor for the Schwarz inequality
            start_4c2e_diag = timer()
            if not use_gpu:
                ints4c2e_diag = Integrals.schwarz_helpers.eri_4c2e_diag(basis)
            else:
                ints4c2e_diag = Integrals.df_algo10_helpers_cupy.eri_4c2e_diag_cupy(basis, cp_stream=cp.cuda.get_current_stream())
            duration_4c2e_diag = timer() - start_4c2e_diag
            print('Time taken to evaluate the "diagonal" of 4c2e ERI tensor: ', round(duration_4c2e_diag, 2))

            # Square roots of the Schwarz bounds sqrt((ij|ij)) and sqrt((P|P))
            start_square_roots = timer()
            if use_gpu:
                sqrt_ints4c2e_diag = cp.sqrt(cp.abs(ints4c2e_diag))
                sqrt_diag_ints2c2e = cp.sqrt(cp.abs(cp.diag(ints2c2e)))
                sqrt_ints4c2e_diag_np = cp.asnumpy(sqrt_ints4c2e_diag)
                sqrt_diag_ints2c2e_np = cp.asnumpy(sqrt_diag_ints2c2e)
            else:
                sqrt_ints4c2e_diag = np.sqrt(np.abs(ints4c2e_diag))
                sqrt_diag_ints2c2e = np.sqrt(np.abs(np.diag(ints2c2e)))
                sqrt_ints4c2e_diag_np = sqrt_ints4c2e_diag
                sqrt_diag_ints2c2e_np = sqrt_diag_ints2c2e
            if dftObj.sao:
                # Spherical aux functions: screen whole shells so that every stored
                # (ij|P~) block stays inside the spherical subspace of the projected metric.
                sqrt_diag_ints2c2e_np = Integrals.df_algo10_helpers.aux_shell_max_bounds(sqrt_diag_ints2c2e_np, auxbasis)
                sqrt_diag_ints2c2e = cp.asarray(sqrt_diag_ints2c2e_np) if use_gpu else sqrt_diag_ints2c2e_np
            duration_square_roots = timer() - start_square_roots
            print('Time taken to evaluate the square roots needed: ', round(duration_square_roots, 2))

            # Number of significant aux functions of every lower-triangular AO pair
            # (offsets into the sparse array); no aux indices are stored.
            start_indices_calc = timer()
            indicesA, indicesB = np.tril_indices_from(dmat)
            offsets_3c2e, nsignificant = Integrals.df_algo10_helpers.calc_offsets_3c2e_schwarz(sqrt_ints4c2e_diag_np, sqrt_diag_ints2c2e_np, threshold_schwarz, strict_schwarz, indicesA, indicesB)
            duration_indices_calc = timer() - start_indices_calc
            print('Time for significant indices evaluation: ', duration_indices_calc)
            print('Size of permanent array storing the significant indices of 3c2e ERI in GB ', indicesA.nbytes/1e9+indicesB.nbytes/1e9+offsets_3c2e.nbytes/1e9, flush=True)
            print('No. of elements in the standard three-centered two electron ERI tensor: ', nints3c2e, flush=True)
            print('No. of elements in the triangular three-centered two electron ERI tensor: ', nints3c2e_tri, flush=True)
            print('No. of significant triplets based on Schwarz inequality and triangularity: ' + str(nsignificant) + ' or '+str(np.round(nsignificant/nints3c2e*100,1)) + '% of original', flush=True)
            print('Schwarz screening done!')
            durationSchwarz = timer() - startSchwarz
            print('Total time taken for Schwarz screening '+str(round(durationSchwarz, 2))+' seconds.\n', flush=True)

            # Screened three-center integrals. With SAOs the auxiliary d/f/g shells are
            # projected onto their spherical subspaces inside the kernel.
            if use_gpu:
                ints3c2e = Integrals.df_algo10_helpers_cupy.rys_3c2e_tri_schwarz_sparse_algo10_cupy(basis, auxbasis, indicesA, indicesB, offsets_3c2e, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold_schwarz, strict_schwarz, nsignificant, sao=dftObj.sao, cp_stream=cp.cuda.get_current_stream())
                if not keep_ints3c2e_in_gpu:
                    ints3c2e = cp.asnumpy(ints3c2e)
            else:
                ints3c2e = Integrals.df_algo10_helpers.rys_3c2e_tri_schwarz_sparse_algo10(basis, auxbasis, indicesA, indicesB, offsets_3c2e, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold_schwarz, strict_schwarz, nsignificant, sao=dftObj.sao)
            
            if strict_schwarz:
                start_strict_schwarz_nuc_mat = timer()
                if not use_gpu:
                    V = Integrals.nuc_mat_symm(basis, mol, None, sqrt_ints4c2e_diag)
                else:
                    V = Integrals.nuc_mat_symm_cupy(basis, mol, None, None, sqrt_ints4c2e_diag) 
                    # V = cp.asarray(Integrals.nuc_mat_symm(basis, mol, None, sqrt_ints4c2e_diag))
                H = T + V
                duration_strict_schwarz_nuc_mat = timer() - start_strict_schwarz_nuc_mat
                print('Time taken to evaluate the nuclear potential matrix with strict Schwarz screening: ', round(duration_strict_schwarz_nuc_mat, 2), flush=True)
            
        elif DF_algo==11:
            # Shell-blocked Rys evaluation with block-sparse storage (Integrals.df_algo11_helpers).
            print('\n\nPerforming Schwarz screening (shell-blocked DF_algo=11)...')
            print('Threshold ', threshold_schwarz)
            startSchwarz = timer()
            start_4c2e_diag = timer()
            if use_gpu:
                if max(basis.shells) - 1 > 4:
                    # The legacy CUDA Schwarz diagonal silently omits pairs
                    # requiring >10 roots. The CPU diagonal has an analytic
                    # fallback for these h/i pairs; keep its screening bounds.
                    ints4c2e_diag = cp.asarray(Integrals.schwarz_helpers.eri_4c2e_diag(basis))
                else:
                    ints4c2e_diag = Integrals.df_algo10_helpers_cupy.eri_4c2e_diag_cupy(basis, cp_stream=cp.cuda.get_current_stream())
                xp = cp
                build_plan = Integrals.df_algo11_helpers_cupy.build_plan_cupy
                if not keep_ints3c2e_in_gpu:
                    print('DF_algo=11 keeps cached blocks on the GPU; use max_memory_ints3c2e to limit device storage.', flush=True)
            else:
                ints4c2e_diag = Integrals.schwarz_helpers.eri_4c2e_diag(basis)
                xp = np
                build_plan = Integrals.df_algo11_helpers.build_plan
            sqrt_ints4c2e_diag = xp.sqrt(xp.abs(ints4c2e_diag))
            if diag_pseudo_cart is not None:
                sqrt_diag_ints2c2e = np.sqrt(np.abs(diag_pseudo_cart))
            else:
                sqrt_diag_ints2c2e = xp.sqrt(xp.abs(xp.diag(ints2c2e)))
            print('Time taken to evaluate the "diagonal" of 4c2e ERI tensor: ', round(timer() - start_4c2e_diag, 2))
            durationSchwarz = timer() - startSchwarz
            print('Total time taken for Schwarz screening '+str(round(durationSchwarz, 2))+' seconds.\n', flush=True)
            start_plan = timer()
            max_memory_plan = dftObj.max_memory_ints3c2e
            if rihf and max_memory_plan is not None:
                print('RI-HF with DF_algo=11 keeps every significant block in memory: max_memory_ints3c2e is ignored.', flush=True)
                max_memory_plan = None
            ints3c2e = build_plan(basis, auxbasis, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e,
                                                              threshold_schwarz, strict_schwarz, sao=dftObj.sao,
                                                              max_memory_gb=max_memory_plan)
            print(ints3c2e.summary(), flush=True)
            print('Time taken for the shell-blocked three-center integrals: ', round(timer() - start_plan, 2), flush=True)
            if rihf:
                # RI-HF: orthonormalize the stored rows in the fit metric once (Integrals.df_algo11_exchange on
                # the CPU, Integrals.df_algo11_exchange_cupy on the GPU); J and K are then built from these rows
                # and the raw blocks are released.
                start_exchange = timer()
                metric_fit = ints2c2e_sph if dftObj.sao else ints2c2e
                if use_gpu:
                    ints3c2e.exchange = Integrals.df_algo11_exchange_cupy.build_exchange_cupy(ints3c2e, basis, auxbasis, metric_fit,
                                                                                                sao=dftObj.sao, release_plan_values=True)
                else:
                    ints3c2e.exchange = Integrals.df_algo11_exchange.build_exchange(ints3c2e, basis, auxbasis, metric_fit,
                                                                                      sao=dftObj.sao, release_plan_values=True)
                print(ints3c2e.exchange.summary(), flush=True)
                print('Time taken to orthonormalize the three-center rows for RI-HF: ', round(timer() - start_exchange, 2), flush=True)
            if strict_schwarz:
                start_strict_schwarz_nuc_mat = timer()
                V = (Integrals.nuc_mat_symm_cupy(basis, mol, None, None, sqrt_ints4c2e_diag)
                     if use_gpu else Integrals.nuc_mat_symm(basis, mol, None, sqrt_ints4c2e_diag))
                H = T + V
                print('Time taken to evaluate the nuclear potential matrix with strict Schwarz screening: ', round(timer() - start_strict_schwarz_nuc_mat, 2), flush=True)

        elif DF_algo==12:
            # Near field: shell-blocked Rys blocks (as DF_algo=11); far field: multipole expansions
            # (Integrals.df_algo12_helpers; Integrals.df_algo12_helpers_cupy on the GPU).
            if rihf:
                raise NotImplementedError('RI exact exchange needs the complete three-center blocks: use DF_algo=11 for HF and hybrid functionals.')
            print('\n\nPerforming Schwarz screening (multipole-accelerated DF_algo=12)...')
            print('Threshold ', threshold_schwarz)
            startSchwarz = timer()
            start_4c2e_diag = timer()
            if use_gpu:
                if max(basis.shells) - 1 > 4:
                    # As in DF_algo=11: the legacy CUDA Schwarz diagonal silently omits pairs
                    # requiring >10 roots; the CPU diagonal has an analytic fallback for them.
                    ints4c2e_diag = cp.asarray(Integrals.schwarz_helpers.eri_4c2e_diag(basis))
                else:
                    ints4c2e_diag = Integrals.df_algo10_helpers_cupy.eri_4c2e_diag_cupy(basis, cp_stream=cp.cuda.get_current_stream())
                xp = cp
                build_plan = Integrals.df_algo12_helpers_cupy.build_plan_cupy
                if not keep_ints3c2e_in_gpu:
                    print('DF_algo=12 keeps the cached near-field blocks and the far-field moments on the GPU; '
                          'use max_memory_ints3c2e to limit device storage.', flush=True)
            else:
                ints4c2e_diag = Integrals.schwarz_helpers.eri_4c2e_diag(basis)
                xp = np
                build_plan = Integrals.df_algo12_helpers.build_plan
            sqrt_ints4c2e_diag = xp.sqrt(xp.abs(ints4c2e_diag))
            sqrt_diag_ints2c2e = xp.sqrt(xp.abs(xp.diag(ints2c2e)))
            print('Time taken to evaluate the "diagonal" of 4c2e ERI tensor: ', round(timer() - start_4c2e_diag, 2))
            durationSchwarz = timer() - startSchwarz
            print('Total time taken for Schwarz screening '+str(round(durationSchwarz, 2))+' seconds.\n', flush=True)
            start_plan = timer()
            ints3c2e = build_plan(basis, auxbasis, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e,
                                  threshold_schwarz, strict_schwarz, sao=dftObj.sao,
                                  max_memory_gb=dftObj.max_memory_ints3c2e,
                                  options=getattr(dftObj, 'multipole_options', None))
            print(ints3c2e.summary(), flush=True)
            print('Time taken for the near-field three-center integrals and far-field moments: ', round(timer() - start_plan, 2),
                  ' (' + ', '.join('%s %.2f' % (k, v) for k, v in ints3c2e.timings.items() if k != 'total') + ')', flush=True)
            if strict_schwarz:
                start_strict_schwarz_nuc_mat = timer()
                V = (Integrals.nuc_mat_symm_cupy(basis, mol, None, None, sqrt_ints4c2e_diag)
                     if use_gpu else Integrals.nuc_mat_symm(basis, mol, None, sqrt_ints4c2e_diag))
                H = T + V
                print('Time taken to evaluate the nuclear potential matrix with strict Schwarz screening: ', round(timer() - start_strict_schwarz_nuc_mat, 2), flush=True)

        else:
            ints3c2e = Integrals.rys_3c2e_symm(basis, auxbasis, schwarz=True, threshold_schwarz=threshold_schwarz)
            
        
    else:
        start2c2e = timer()
        ints2c2e = Integrals.conv_2c2e_symm(auxbasis)
        if dftObj.sao:
            eps = 1e-12
            diag = np.arange(ints2c2e.shape[0])
            ints2c2e[diag, diag] += eps
        duration2c2e = timer() - start2c2e
        print('Time taken for two-centered two-electron integrals '+str(round(duration2c2e, 2))+' seconds.\n', flush=True)
        ints3c2e = Integrals.conv_3c2e_symm(basis, auxbasis)
        


    #### Dask array stuff (Doesn't work)
    # ints3c2e_dask = da.from_array(ints3c2e, chunks=(1000, 1000, 1500)) # Around 11 Gigs
    # ints3c2e_dask = da.from_array(ints3c2e, chunks=(400, 400, 400))
    # ints2c2e_dask = da.from_array(ints2c2e, chunks=(400, 400))
    # # ints3c2e = 0
    # temp_dask = da.from_array(ints3c2e.reshape(basis.bfs_nao*basis.bfs_nao, auxbasis.bfs_nao).T, chunks=(400, 400))
    # df_coeff0 = da.linalg.solve(ints2c2e_dask, temp_dask)


    # Compute the intermediate DF coefficients (df_coeff0) 
    if DF_algo==1:
        if dftObj.sao:
            # Only the aux bfs of the 3c2e tensor: CAO --> SAO --> CAO (the projector P), so that
            # they lose the extra information that the CAO basis had
            ints3c2e = _project_auxiliary_index(auxbasis, ints3c2e)
        #The following solve step is very sloww and makes the Coulomb time much longer.
        df_coeff0 = scipy.linalg.solve(ints2c2e, ints3c2e.T)
        
        
        
        print('Three Center Two electron ERI size in GB ',ints3c2e.nbytes/1e9, flush=True)
        print('Two Center Two electron ERI size in GB ',ints2c2e.nbytes/1e9, flush=True)
        print('Intermediate Auxiliary Density fitting coefficients size in GB ',df_coeff0.nbytes/1e9, flush=True)

    if DF_algo==2:
        ##### New version, that as far as I can understand doesn't involve any creation of new arrays of the size of int3c2e array
        ##### This is done by not storing the result of scipy solve in an array but rather overwriting the original array.
        ##### A lot of reshaping is involved, but it is checked that it does not result in copies of arrays by using 
        ##### np.shares_memory(a,b) https://stackoverflow.com/questions/69447431/numpy-reshape-copying-data-or-not
        if dftObj.sao:
            ints3c2e = _project_auxiliary_index(auxbasis, ints3c2e)
        try:
            metric_sqrt = scipy.linalg.cholesky(ints2c2e, lower=True)
            use_triangular_metric_sqrt = True
        except scipy.linalg.LinAlgError:
            metric_sqrt = np.real_if_close(scipy.linalg.sqrtm(ints2c2e), tol=1000)
            use_triangular_metric_sqrt = False
        # print('Sqrt done!')
        ints3c2e_reshape = ints3c2e.reshape(basis.bfs_nao*basis.bfs_nao, auxbasis.bfs_nao).T
        # print('Reshape done!')
        # print(np.shares_memory(ints3c2e_reshape, ints3c2e))
        if use_triangular_metric_sqrt:
            ints3c2e_reshape = scipy.linalg.solve_triangular(metric_sqrt, ints3c2e_reshape, \
                                    lower=True, overwrite_b=True)
        else:
            ints3c2e_reshape = scipy.linalg.solve(metric_sqrt, ints3c2e_reshape, \
                                    assume_a='pos', overwrite_a=False, overwrite_b=True)
        # print('Solve done!')
        Qpq =  ints3c2e_reshape.reshape(auxbasis.bfs_nao, basis.bfs_nao, basis.bfs_nao)
        # print(np.shares_memory(Qpq, ints3c2e_reshape))
        # print(np.shares_memory(Qpq, ints3c2e))
        # print('Reshape done!')
        print('Two Center Two electron ERI size in GB ',ints2c2e.nbytes/1e9, flush=True)
        print('Intermediate Auxiliary Density fitting coefficients size in GB ',Qpq.nbytes/1e9, flush=True)


    if DF_algo==3: # Best algorithm (Memory efficient and fast without any prefactor linalg.solve)
        #https://aip.scitation.org/doi/pdf/10.1063/1.1567253
        if dftObj.sao:
            ints3c2e = _project_auxiliary_index(auxbasis, ints3c2e)
        print('Two Center Two electron ERI size in GB ',ints2c2e.nbytes/1e9, flush=True)
        print('Three Center Two electron ERI size in GB ',ints3c2e.nbytes/1e9, flush=True)
    if DF_algo==4 or DF_algo==5 or DF_algo==6 or DF_algo==8 or DF_algo==10:
        indices_dmat_tri = np.tril_indices_from(dmat) # Lower triangular including diagonal
        indices_dmat_tri_2 = np.tril_indices_from(dmat, k=-1) # lower tri, without the diagonal
        print('Two Center Two electron ERI size in GB ',ints2c2e.nbytes/1e9, flush=True)
        print('Three Center Two electron ERI size in GB ',ints3c2e.nbytes/1e9, flush=True)
    if DF_algo==12:
        print('Two Center Two electron ERI size in GB ',ints2c2e.nbytes/1e9, flush=True)
        print('Three Center Two electron ERI (cached near-field blocks) size in GB ', ints3c2e.memory_gb, flush=True)
        print('Far-field multipole moments size in GB ', ints3c2e.moments_gb, flush=True)
        if use_gpu:
            print('GPU direct-batch workspace size in GB ', ints3c2e.temporary_memory_gb, flush=True)
    if DF_algo==11:
        print('Two Center Two electron ERI size in GB ',ints2c2e.nbytes/1e9, flush=True)
        if getattr(ints3c2e, 'exchange', None) is not None:
            print('Three Center Two electron ERI (orthonormalized RI-HF rows) size in GB ', ints3c2e.exchange.memory_gb, flush=True)
        else:
            print('Three Center Two electron ERI (cached shell-pair blocks) size in GB ', ints3c2e.memory_gb, flush=True)




    print('Three-centered two electron evaluation done!', flush=True)


    if cholesky and getattr(ints3c2e, 'exchange', None) is not None:
        # RI-HF rows of DF_algo=11 are orthonormalized in the fit metric: the fitting
        # coefficients are gamma itself and no solve with the metric is needed.
        cholesky = False
    if cholesky:
        startDF_cholesky = timer()
        if use_gpu:
            # Factor once on the device (cuSOLVER potrf); every iteration then needs only two
            # triangular solves instead of an LU factorization of the whole metric.
            cho_decomp_ints2c2e = metric_cholesky_cupy(ints2c2e)
            cp.cuda.get_current_stream().synchronize()
            if cho_decomp_ints2c2e is None:
                print('Warning: the Cholesky factorization of the two-centered two-electron integrals failed on the GPU '
                      '(the metric is not numerically positive definite); the fitting coefficients are obtained with an '
                      'LU factorization in every iteration instead.', flush=True)
            elif DF_algo in (10, 11, 12) and not rihf:
                # The SCF needs only the factor from here on (no RI exchange); keeping the naux x naux
                # metric as well would double the device memory of the fit.
                ints2c2e = None
        else:
            cho_decomp_ints2c2e = scipy.linalg.cho_factor(ints2c2e)
        durationDF_cholesky = timer() - startDF_cholesky
        print('Time taken for Cholesky factorization of two-centered two-electron integrals '+str(round(durationDF_cholesky, 2))+' seconds.\n', flush=True)


    durationCoulomb = timer() - startCoulomb
    print('Time taken for Coulomb term related calculations (integrals, screening, prelims..) with the density fitting approximation  '+str(round(durationCoulomb, 2))+' seconds.\n', flush=True)
    result = [
        H,
        V,
        ints3c2e,
        ints2c2e,
        nsignificant,
        indicesA,
        indicesB,
        indicesC,
        offsets_3c2e,
        indices,
        ints4c2e_diag,
        sqrt_ints4c2e_diag,
        sqrt_diag_ints2c2e,
        indices_dmat_tri,
        indices_dmat_tri_2,
        df_coeff0,
        Qpq,
        cho_decomp_ints2c2e,
        durationDF_cholesky,
        durationCoulomb
    ]

    return result

def Jmat_from_density_fitting(dmat, DF_algo, cholesky, cho_decomp_ints2c2e, df_coeff0, Qpq, ints3c2e, ints2c2e, indices_dmat_tri, indices_dmat_tri_2, indicesA, indicesB, indicesC, offsets_3c2e, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold, strict_schwarz, basis, auxbasis, use_gpu, keep_ints3c2e_in_gpu, durationDF_gamma, ncores, durationDF_coeff, durationDF_Jtri, durationDF):
    Ecoul_temp = 0
    startDF = timer()
    # Using DF calculate the density fitting coefficients of the auxiliary basis
    if DF_algo==1:
        df_coeff = contract('ijk,jk', df_coeff0, dmat)
        J = contract('ijk,k',ints3c2e,df_coeff)
    if DF_algo==2:
        df_coeff = contract('ijk,jk', Qpq, dmat) # Not exactly the same thing as above (not the auxiliary density coeffs)
        J = contract('ijk,i',Qpq,df_coeff)
    if DF_algo==3: # Fastest      
        df_coeff = contract('pqP,pq->P', ints3c2e, dmat) # This is actually the gamma_alpha (and not df_coeff (c_alpha)) in this paper (https://aip.scitation.org/doi/pdf/10.1063/1.1567253)
        df_coeff = scipy.linalg.solve(ints2c2e, df_coeff, assume_a='pos', overwrite_a=False, overwrite_b=True) # This gives the actual df coeff
        J = contract('ijk,k', ints3c2e, df_coeff)
    if DF_algo==4 or DF_algo==5: # Fastest and triangular (half the memory of algo 3)
        dmat_temp = dmat.copy()
        dmat_temp[indices_dmat_tri_2] = 2*dmat[indices_dmat_tri_2] # Double the non-diagonal elements of the triangular density matrix
        dmat_tri = dmat_temp[indices_dmat_tri]
        df_coeff = contract('pP,p->P', ints3c2e, dmat_tri) # This is actually the gamma_alpha (and not df_coeff (c_alpha)) in this paper (https://aip.scitation.org/doi/pdf/10.1063/1.1567253)
        scipy.linalg.solve(ints2c2e, df_coeff, assume_a='pos', overwrite_a=False, overwrite_b=True)
        J_tri = contract('pP,P', ints3c2e, df_coeff)
        # https://stackoverflow.com/questions/17527693/transform-the-upper-lower-triangular-part-of-a-symmetric-matrix-2d-array-into
        J = np.zeros((basis.bfs_nao, basis.bfs_nao))
        J[indices_dmat_tri] = J_tri
        J += J.T - np.diag(np.diag(J))
    if DF_algo==6: 
        dmat_temp = dmat.copy()
        dmat_temp[indices_dmat_tri_2] = 2*dmat[indices_dmat_tri_2] # Double the non-diagonal elements of the triangular density matrix
        dmat_tri = dmat_temp[indices_dmat_tri]
        startDF_gamma = timer()
        # df_coeff_1 = contract('pP,p->P', ints3c2e, dmat_tri) # This is actually the gamma_alpha (and not df_coeff (c_alpha)) in this paper (https://aip.scitation.org/doi/pdf/10.1063/1.1567253)
        gamma_alpha = Integrals.schwarz_helpers.df_coeff_calculator(ints3c2e, dmat_tri, indicesA, indicesB, indicesC, auxbasis.bfs_nao, ncores) # This is actually the gamma_alpha (and not df_coeff (c_alpha)) in this paper (https://aip.scitation.org/doi/pdf/10.1063/1.1567253)
        durationDF_gamma += timer() - startDF_gamma
        startDF_coeff = timer()
        with threadpool_limits(limits=ncores, user_api='blas'):
            # print('Density fitting', controller.info())
            if not cholesky:
                df_coeff = scipy.linalg.solve(ints2c2e, gamma_alpha, assume_a='pos', overwrite_a=False, overwrite_b=False)
            else:
                df_coeff = scipy.linalg.cho_solve(cho_decomp_ints2c2e, gamma_alpha, overwrite_b=False, check_finite=True)
        durationDF_coeff += timer() - startDF_coeff
        with threadpool_limits(limits=ncores, user_api='blas'):
            Ecoul_temp = np.dot(df_coeff, gamma_alpha) # (rho^~|rho^~) Coulomb energy due to interactions b/w auxiliary density
        startDF_Jtri = timer()
        #J_tri = contract('pP,P', ints3c2e, df_coeff)
        J_tri = Integrals.schwarz_helpers.J_tri_calculator(ints3c2e, df_coeff, indicesA, indicesB, indicesC, int(basis.bfs_nao*(basis.bfs_nao+1)/2))
        # https://stackoverflow.com/questions/17527693/transform-the-upper-lower-triangular-part-of-a-symmetric-matrix-2d-array-into
        with threadpool_limits(limits=ncores, user_api='blas'):
            J = np.zeros((basis.bfs_nao, basis.bfs_nao))
            J[indices_dmat_tri] = J_tri
            J += J.T - np.diag(np.diag(J))
        durationDF_Jtri += timer() - startDF_Jtri
    if DF_algo==8: 
        dmat_temp = dmat.copy()
        dmat_temp[indices_dmat_tri_2] = 2*dmat[indices_dmat_tri_2] # Double the non-diagonal elements of the triangular density matrix
        dmat_tri = dmat_temp[indices_dmat_tri]
        startDF_gamma = timer()
        # df_coeff_1 = contract('pP,p->P', ints3c2e, dmat_tri) # This is actually the gamma_alpha (and not df_coeff (c_alpha)) in this paper (https://aip.scitation.org/doi/pdf/10.1063/1.1567253)
        gamma_alpha = Integrals.schwarz_helpers.df_coeff_calculator_algo8(ints3c2e, dmat_tri, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold_schwarz, basis.bfs_nao, auxbasis.bfs_nao) # This is actually the gamma_alpha (and not df_coeff (c_alpha)) in this paper (https://aip.scitation.org/doi/pdf/10.1063/1.1567253)
        durationDF_gamma += timer() - startDF_gamma
        startDF_coeff = timer()
        with threadpool_limits(limits=ncores, user_api='blas'):
            # print('Density fitting', controller.info())
            df_coeff = scipy.linalg.solve(ints2c2e, gamma_alpha, assume_a='pos', overwrite_a=False, overwrite_b=False)
        durationDF_coeff += timer() - startDF_coeff
        with threadpool_limits(limits=ncores, user_api='blas'):
            Ecoul_temp = np.dot(df_coeff, gamma_alpha) # (rho^~|rho^~) Coulomb energy due to interactions b/w auxiliary density
        startDF_Jtri = timer()
        #J_tri = contract('pP,P', ints3c2e, df_coeff)
        J_tri = Integrals.schwarz_helpers.J_tri_calculator_algo8(ints3c2e, df_coeff, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold_schwarz, basis.bfs_nao, auxbasis.bfs_nao, int(basis.bfs_nao*(basis.bfs_nao+1)/2))
        # https://stackoverflow.com/questions/17527693/transform-the-upper-lower-triangular-part-of-a-symmetric-matrix-2d-array-into
        with threadpool_limits(limits=ncores, user_api='blas'):
            J = np.zeros((basis.bfs_nao, basis.bfs_nao))
            J[indices_dmat_tri] = J_tri
            J += J.T - np.diag(np.diag(J))
        durationDF_Jtri += timer() - startDF_Jtri
    if DF_algo==10:
        # Default algorithm: sparse (ij|P) in the layout of Integrals.df_algo10_helpers.
        dmat_temp = dmat.copy()
        dmat_temp[indices_dmat_tri_2] = 2*dmat[indices_dmat_tri_2] # Double the non-diagonal elements of the triangular density matrix
        dmat_tri = dmat_temp[indices_dmat_tri]
        startDF_gamma = timer()
        # gamma_alpha = sum_ij D_ij (ij|alpha); not yet the fitting coefficients c_alpha
        # (https://aip.scitation.org/doi/pdf/10.1063/1.1567253)
        if use_gpu:
            # Keep gamma, solve and J on the caller's stream. Creating a new
            # non-blocking stream for J can race the asynchronous metric solve.
            ints3c2e_cp = cp.asarray(ints3c2e)
            dmat_tri_cp = cp.array(dmat_tri)
            offsets_3c2e_cp = cp.array(offsets_3c2e)
            sqrt_ints4c2e_diag_cp = cp.array(sqrt_ints4c2e_diag)
            sqrt_diag_ints2c2e_cp = cp.array(sqrt_diag_ints2c2e)
            gamma_alpha = Integrals.df_algo10_helpers_cupy.df_coeff_calculator_algo10_cupy(ints3c2e_cp, dmat_tri_cp, basis.bfs_nao, offsets_3c2e_cp, auxbasis.bfs_nao, sqrt_ints4c2e_diag_cp, sqrt_diag_ints2c2e_cp, threshold, strict_schwarz, cp_stream=cp.cuda.get_current_stream())
        else:
            gamma_alpha = Integrals.df_algo10_helpers.df_coeff_calculator_algo10(ints3c2e, dmat_tri, indicesA, indicesB, offsets_3c2e, auxbasis.bfs_nao, sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold, strict_schwarz, ncores)
        durationDF_gamma += timer() - startDF_gamma
        startDF_coeff = timer()
        with threadpool_limits(limits=ncores, user_api='blas'):
            if use_gpu:
                df_coeff = _fit_coefficients_cupy(gamma_alpha, ints2c2e, cholesky, cho_decomp_ints2c2e)
            elif not cholesky:
                df_coeff = scipy.linalg.solve(ints2c2e, gamma_alpha, overwrite_a=False, overwrite_b=False)
            else:
                df_coeff = scipy.linalg.cho_solve(cho_decomp_ints2c2e, gamma_alpha, overwrite_b=False, check_finite=True)
        durationDF_coeff += timer() - startDF_coeff
        if use_gpu:
            Ecoul_temp = cp.dot(df_coeff, gamma_alpha)
        else:
            with threadpool_limits(limits=ncores, user_api='blas'):
                Ecoul_temp = np.dot(df_coeff, gamma_alpha) # (rho^~|rho^~) Coulomb energy due to interactions b/w auxiliary density
        startDF_Jtri = timer()
        # J_ij = sum_alpha (ij|alpha) c_alpha for the lower triangle, then symmetrized
        if use_gpu:
            df_coeff_cp = cp.asarray(df_coeff)
            J_tri = Integrals.df_algo10_helpers_cupy.J_tri_calculator_algo10_cupy(ints3c2e_cp, df_coeff_cp, int(basis.bfs_nao*(basis.bfs_nao+1)/2), basis.bfs_nao, offsets_3c2e_cp, sqrt_ints4c2e_diag_cp, sqrt_diag_ints2c2e_cp, threshold, auxbasis.bfs_nao, strict_schwarz, cp_stream=cp.cuda.get_current_stream())
            J = cp.zeros((basis.bfs_nao, basis.bfs_nao))
            J[indices_dmat_tri] = J_tri
            J += J.T - cp.diag(cp.diag(J))
        else:
            J_tri = Integrals.df_algo10_helpers.J_tri_calculator_algo10(ints3c2e, df_coeff, indicesA, indicesB, offsets_3c2e, int(basis.bfs_nao*(basis.bfs_nao+1)/2), sqrt_ints4c2e_diag, sqrt_diag_ints2c2e, threshold, strict_schwarz)
            # https://stackoverflow.com/questions/17527693/transform-the-upper-lower-triangular-part-of-a-symmetric-matrix-2d-array-into
            with threadpool_limits(limits=ncores, user_api='blas'):
                J = np.zeros((basis.bfs_nao, basis.bfs_nao))
                J[indices_dmat_tri] = J_tri
                J += J.T - np.diag(np.diag(J))
        durationDF_Jtri += timer() - startDF_Jtri
    if DF_algo==11:
        # Shell-blocked plan (Integrals.df_algo11_helpers): cached blocks are contracted from
        # memory, uncached shell pairs are re-evaluated on the fly in both passes.
        plan = ints3c2e
        exchange = getattr(plan, 'exchange', None)
        if exchange is not None:
            # RI-HF: the stored rows are orthonormalized in the fit metric, so the fit
            # coefficients are gamma itself (no solve) and gamma.gamma is the DF energy term.
            # The rows live where they were built: on the device (CuPy in, CuPy out) or on the host.
            on_gpu = isinstance(exchange, Integrals.df_algo11_exchange_cupy.DFAlgo11ExchangeGPU)
            startDF_gamma = timer()
            if on_gpu:
                gamma_alpha = Integrals.df_algo11_exchange_cupy.gamma_from_exchange_cupy(exchange, dmat)
            else:
                gamma_alpha = Integrals.df_algo11_exchange.gamma_from_exchange(exchange, dmat)
            durationDF_gamma += timer() - startDF_gamma
            df_coeff = gamma_alpha
            Ecoul_temp = cp.dot(gamma_alpha, gamma_alpha) if on_gpu else np.dot(gamma_alpha, gamma_alpha)
            startDF_Jtri = timer()
            if on_gpu:
                J = Integrals.df_algo11_exchange_cupy.J_from_exchange_cupy(exchange, gamma_alpha)
            else:
                J = Integrals.df_algo11_exchange.J_from_exchange(exchange, gamma_alpha)
            durationDF_Jtri += timer() - startDF_Jtri
        else:
            startDF_gamma = timer()
            gamma_alpha = (Integrals.df_algo11_helpers_cupy.gamma_from_plan_cupy(plan, dmat)
                           if use_gpu else Integrals.df_algo11_helpers.gamma_from_plan(plan, dmat))
            plan.last_fit = (dmat, gamma_alpha)   # see DFT.df_fit
            durationDF_gamma += timer() - startDF_gamma
            startDF_coeff = timer()
            with threadpool_limits(limits=ncores, user_api='blas'):
                if use_gpu:
                    df_coeff = _fit_coefficients_cupy(gamma_alpha, ints2c2e, cholesky, cho_decomp_ints2c2e)
                elif not cholesky:
                    df_coeff = scipy.linalg.solve(ints2c2e, gamma_alpha, overwrite_a=False, overwrite_b=False)
                else:
                    df_coeff = scipy.linalg.cho_solve(cho_decomp_ints2c2e, gamma_alpha, overwrite_b=False, check_finite=True)
            durationDF_coeff += timer() - startDF_coeff
            with threadpool_limits(limits=ncores, user_api='blas'):
                Ecoul_temp = (cp.dot(df_coeff, gamma_alpha) if use_gpu else np.dot(df_coeff, gamma_alpha))
            startDF_Jtri = timer()
            J = (Integrals.df_algo11_helpers_cupy.J_from_plan_cupy(plan, df_coeff)
                 if use_gpu else Integrals.df_algo11_helpers.J_from_plan(plan, df_coeff))
            durationDF_Jtri += timer() - startDF_Jtri
    if DF_algo==12:
        # Near field from the stored blocks, far field through the multipole expansions
        # (Integrals.df_algo12_helpers; Integrals.df_algo12_helpers_cupy on the GPU).
        plan = ints3c2e
        startDF_gamma = timer()
        gamma_alpha = (Integrals.df_algo12_helpers_cupy.gamma_from_plan_cupy(plan, dmat)
                       if use_gpu else Integrals.df_algo12_helpers.gamma_from_plan(plan, dmat))
        plan.last_fit = (dmat, gamma_alpha)   # see DFT.df_fit
        durationDF_gamma += timer() - startDF_gamma
        startDF_coeff = timer()
        with threadpool_limits(limits=ncores, user_api='blas'):
            if use_gpu:
                df_coeff = _fit_coefficients_cupy(gamma_alpha, ints2c2e, cholesky, cho_decomp_ints2c2e)
            elif not cholesky:
                df_coeff = scipy.linalg.solve(ints2c2e, gamma_alpha, overwrite_a=False, overwrite_b=False)
            else:
                df_coeff = scipy.linalg.cho_solve(cho_decomp_ints2c2e, gamma_alpha, overwrite_b=False, check_finite=True)
        durationDF_coeff += timer() - startDF_coeff
        Ecoul_temp = (cp.dot(df_coeff, gamma_alpha) if use_gpu else np.dot(df_coeff, gamma_alpha))
        startDF_Jtri = timer()
        J = (Integrals.df_algo12_helpers_cupy.J_from_plan_cupy(plan, df_coeff)
             if use_gpu else Integrals.df_algo12_helpers.J_from_plan(plan, df_coeff))
        durationDF_Jtri += timer() - startDF_Jtri
    durationDF = durationDF + timer() - startDF

    # Free memory
    if use_gpu:
        if not keep_ints3c2e_in_gpu:
            ints3c2e_cp = None
        dmat_tri_cp = None
        offsets_3c2e_cp = None
        sqrt_ints4c2e_diag_cp = None
        sqrt_diag_ints2c2e_cp = None
        df_coeff_cp = None
        cp.cuda.Device(0).use()
        cp._default_memory_pool.free_all_blocks()
    return J, durationDF, durationDF_coeff, durationDF_gamma, durationDF_Jtri, Ecoul_temp


def metric_cholesky_cupy(metric):
    """
    Cholesky factor of the fit metric on the device, for :func:`metric_solve_cupy`.

    Returns ``U`` with ``metric = U^T U``, or None when the metric is not numerically positive
    definite (the caller then solves with an LU factorization). cuSOLVER's ``potrf`` (via
    ``cupy.linalg.cholesky``) returns the lower factor ``L`` in row-major order; its transpose
    ``U = L^T`` is the same memory in column-major order, which is the layout cuBLAS ``trsm``
    reads, so the solves in every SCF iteration never copy the factor.
    """
    try:
        with cupyx.errstate(linalg='raise'):
            L = cp.linalg.cholesky(metric)
    except np.linalg.LinAlgError:
        return None
    if not bool(cp.isfinite(L.diagonal()).all()):
        return None
    return L.T


def metric_solve_cupy(U, b):
    """Solve ``metric x = b`` (CuPy) with ``metric = U^T U`` from :func:`metric_cholesky_cupy`."""
    from cupyx.scipy.linalg import solve_triangular
    y = solve_triangular(U, b, trans='T', lower=False)
    return solve_triangular(U, y, trans='N', lower=False, overwrite_b=True)


def _fit_coefficients_cupy(gamma_alpha, ints2c2e, cholesky, cho_decomp_ints2c2e):
    """Fitting coefficients ``c = metric^-1 gamma`` on the device, synchronized (for the timers)."""
    if cholesky and cho_decomp_ints2c2e is not None:
        df_coeff = metric_solve_cupy(cho_decomp_ints2c2e, cp.asarray(gamma_alpha, dtype=cp.float64))
    else:
        df_coeff = cp.linalg.solve(ints2c2e, gamma_alpha)
    cp.cuda.get_current_stream().synchronize()
    return df_coeff


def _project_auxiliary_index(auxbasis, ints3c2e):
    """
    ``(ij|P) <- sum_Q P_PQ (ij|Q)`` for a dense three-center tensor with the auxiliary index last: the
    projector of :meth:`pyfock.Basis.Basis.spherical_projection_inplace` on that index only (in place when
    the tensor is C-contiguous).
    """
    flat = np.ascontiguousarray(ints3c2e).reshape(-1, ints3c2e.shape[-1])
    auxbasis.spherical_projection_inplace(flat, rows=False)
    return flat.reshape(ints3c2e.shape)


def _density_matrix_factor(dmat, tol=1e-10):
    """
    Return L such that ``dmat ~= L @ L.T`` for the occupied-density subspace.

    RI-HF exchange is much cheaper if it is built through a low-rank density
    factor instead of contracting the full AO density matrix.  For RHF/closed
    shell densities this factor has roughly nocc columns.
    """
    dmat_sym = np.asarray((dmat + dmat.T) * 0.5, dtype=np.float64)
    occ, vec = scipy.linalg.eigh(dmat_sym, check_finite=False)
    max_occ = np.max(occ) if occ.size else 0.0
    if max_occ <= 0.0:
        return np.zeros((dmat_sym.shape[0], 0), dtype=dmat_sym.dtype)

    keep = occ > max(tol, tol * max_occ)
    if not np.any(keep):
        return np.zeros((dmat_sym.shape[0], 0), dtype=dmat_sym.dtype)
    return vec[:, keep] * np.sqrt(occ[keep])


def _density_matrix_factor_cupy(dmat, tol=1e-10):
    """CuPy version of :func:`_density_matrix_factor` (the eigendecomposition runs on the device)."""
    dmat_sym = cp.asarray(dmat, dtype=cp.float64)
    dmat_sym = (dmat_sym + dmat_sym.T) * 0.5
    occ, vec = cp.linalg.eigh(dmat_sym)
    max_occ = float(occ.max()) if occ.size else 0.0
    if max_occ <= 0.0:
        return cp.zeros((dmat_sym.shape[0], 0), dtype=cp.float64)
    keep = occ > max(tol, tol * max_occ)
    if not bool(keep.any()):
        return cp.zeros((dmat_sym.shape[0], 0), dtype=cp.float64)
    return vec[:, keep] * cp.sqrt(occ[keep])


def long_range_exchange_rows(dftObj, basis, auxbasis, omega, sqrt_ints4c2e_diag, threshold_schwarz, strict_schwarz):
    """
    The three-center rows of ``erf(omega r) / r`` for the long-range exchange of a range-separated hybrid
    (Integrals.long_range_exchange, on the GPU Integrals.long_range_exchange_cupy). ``sqrt_ints4c2e_diag`` is the
    Schwarz diagonal of the Coulomb integrals, or None when the DF algorithm has not evaluated it.
    """
    start = timer()
    print('\n\nLong-range exchange: three-center integrals of erf(omega r)/r with omega = %.4f...' % omega, flush=True)
    if dftObj.use_gpu:
        build = Integrals.long_range_exchange_cupy.build_long_range_exchange_cupy
    else:
        build = Integrals.long_range_exchange.build_long_range_exchange
        if sqrt_ints4c2e_diag is None or np.ndim(sqrt_ints4c2e_diag) != 2:
            sqrt_ints4c2e_diag = np.sqrt(np.abs(Integrals.schwarz_helpers.eri_4c2e_diag(basis)))
    rows = build(basis, auxbasis, sqrt_ints4c2e_diag, omega, threshold_schwarz, strict_schwarz, sao=dftObj.sao)
    print('%d of %d auxiliary functions selected for the fit; three-center rows: %.3f GB'
          % (rows.fit.nfit, rows.fit.naux, rows.memory_gb), flush=True)
    print('Time taken for the three-center integrals of the long-range exchange: ', round(timer() - start, 2), flush=True)
    return rows


def Kmat_from_rows(exchange, dmat, dmat_factor=None, dtype=None):
    """The exchange matrix from orthonormalized three-center rows (of the Coulomb or the attenuated operator); the
    arguments are those of :func:`Kmat_from_density_fitting`."""
    if isinstance(exchange, Integrals.df_algo11_exchange_cupy.DFAlgo11ExchangeGPU):
        if dmat_factor is None:
            dmat_factor = _density_matrix_factor_cupy(dmat)
        return Integrals.df_algo11_exchange_cupy.K_from_exchange_cupy(exchange, dmat_factor, dtype=dtype)
    if dmat_factor is None:
        dmat_factor = _density_matrix_factor(dmat)
    return Integrals.df_algo11_exchange.K_from_exchange(exchange, dmat_factor)


def Kmat_from_density_fitting(dmat, DF_algo, df_coeff0, Qpq, ints3c2e, ints2c2e, dmat_factor=None, dtype=None):
    """
    Build the RI Hartree-Fock exchange matrix for full-tensor DF algorithms.

    DF_algo=1 stores both (ij|P) and (P|Q)^-1 (Q|ij).
    DF_algo=2 stores the orthonormalized three-center tensor Q_Pij.
    DF_algo=3 stores only (ij|P), so it solves against the DF metric here.
    DF_algo=11 uses the screened, metric-orthonormalized shell-pair rows of
    Integrals.df_algo11_exchange (built in density_fitting_prelims_for_DFT_development);
    when they were built on the GPU (Integrals.df_algo11_exchange_cupy) ``dmat`` and
    ``dmat_factor`` may be CuPy arrays, everything stays on the device and ``K`` is a CuPy
    array. ``dtype`` (float32/float64, GPU only) is the precision of the exchange
    contraction; ``K`` is float64 either way.
    ``dmat_factor`` (nao, nocc) with ``dmat = dmat_factor @ dmat_factor.T`` (e.g. the
    occupied MO coefficients scaled by sqrt(occupation)) skips the eigendecomposition of dmat.
    """
    if DF_algo==11:
        exchange = getattr(ints3c2e, 'exchange', None)
        if exchange is None:
            raise ValueError('RI-HF with DF_algo=11 needs the orthonormalized rows built by density_fitting_prelims_for_DFT_development (xc must be \'HF\' when the integrals are built).')
        if isinstance(exchange, Integrals.df_algo11_exchange_cupy.DFAlgo11ExchangeGPU):
            if dmat_factor is None:
                dmat_factor = _density_matrix_factor_cupy(dmat)
            return Integrals.df_algo11_exchange_cupy.K_from_exchange_cupy(exchange, dmat_factor, dtype=dtype)
    if dmat_factor is None:
        dmat_factor = _density_matrix_factor(dmat)
    if dmat_factor.shape[1] == 0:
        return np.zeros_like(dmat)

    if DF_algo==1:
        left = contract('Pij,io->Pjo', df_coeff0, dmat_factor, optimize=True)
        right = contract('klP,ko->Plo', ints3c2e, dmat_factor, optimize=True)
        return contract('Pjo,Plo->jl', left, right, optimize=True)
    if DF_algo==2:
        transformed = contract('Pij,io->Pjo', Qpq, dmat_factor, optimize=True)
        return contract('Pjo,Plo->jl', transformed, transformed, optimize=True)
    if DF_algo==3:
        nbf = ints3c2e.shape[0]
        naux = ints3c2e.shape[2]
        df_coeff = scipy.linalg.solve(
            ints2c2e,
            ints3c2e.reshape(nbf*nbf, naux).T,
            assume_a='pos',
            overwrite_a=False,
            overwrite_b=False,
        ).reshape(naux, nbf, nbf)
        left = contract('Pij,io->Pjo', df_coeff, dmat_factor, optimize=True)
        right = contract('klP,ko->Plo', ints3c2e, dmat_factor, optimize=True)
        return contract('Pjo,Plo->jl', left, right, optimize=True)
    if DF_algo==11:
        return Integrals.df_algo11_exchange.K_from_exchange(exchange, dmat_factor)
    raise ValueError('RI-HF exchange is currently implemented only for DF_algo=1, 2, 3, or 11.')
