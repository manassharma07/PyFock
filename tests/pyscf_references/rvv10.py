"""The nonlocal correlation rVV10 for the reference calculations, independent of PyFock.

PySCF has the kernel of VV10 only (it also evaluates its functional "SCAN_RVV10" with that one), so the reference
scripts of the rVV10 functionals add the term here: the double sum over the grid written out in NumPy, straight from
the energy expression of R. Sabatini, T. Gorni and S. de Gironcoli, Phys. Rev. B 87, 041108(R) (2013), with

    E = sum_i m_i [ beta + 1/2 sum_j m_j Phi_ij ] ,
    Phi_ij = -3 / [ 2 kappa_i^(3/2) kappa_j^(3/2) (q_i R^2 + 1) (q_j R^2 + 1) (q_i R^2 + q_j R^2 + 2) ] ,  q = w / kappa ,

and its derivatives with respect to the density and the squared density gradient by the chain rule.
"""
import numpy as np
from pyscf import dft, lib
from pyscf.grad import rks as rks_grad


def functional(coords, weights, rho, sigma, b, C):
    """Energy per electron, ``dE/drho`` and ``dE/dsigma`` at every point."""
    keep = rho >= 1e-8
    r, s, m, x = rho[keep], sigma[keep], (weights * rho)[keep], coords[keep]
    beta = (3 / b**2) ** 0.75 / 32
    w = np.sqrt(C * (s / r**2) ** 2 + 4 * np.pi * r / 3)
    kappa = b * 1.5 * np.pi * (r / (9 * np.pi)) ** (1 / 6)
    q = w / kappa
    a = kappa**-1.5
    phi_sum = np.empty_like(r)          # sum_j m_j Phi_ij
    dq_sum = np.empty_like(r)           # sum_j m_j dPhi_ij/dq_i
    for i0 in range(0, len(r), 500):
        i = slice(i0, i0 + 500)
        r2 = ((x[i, None, :] - x[None, :, :]) ** 2).sum(axis=2)
        zi = q[i, None] * r2 + 1
        zj = q[None, :] * r2 + 1
        phi = -1.5 * a[i, None] * a[None, :] / (zi * zj * (zi + zj))
        phi_sum[i] = phi @ m
        dq_sum[i] = (-phi * r2 * (1 / zi + 1 / (zi + zj))) @ m
    # E depends on the density of point i through m_i, a_i (~ rho^(-1/4)) and q_i
    dw_drho = (4 * np.pi / 3 - 4 * C * s**2 / r**5) / (2 * w)
    dw_dsigma = C * s / (r**4 * w)
    exc, vrho, vsigma = np.zeros((3, len(rho)))
    exc[keep] = beta + 0.5 * phi_sum
    vrho[keep] = beta + phi_sum - 0.25 * phi_sum + r * dq_sum * (dw_drho - w / (6 * r)) / kappa
    vsigma[keep] = r * dq_sum * dw_dsigma / kappa
    return exc, vrho, vsigma


def add_rvv10(mf, b, C, level=1):
    """The Kohn-Sham object ``mf`` with the rVV10 term on a grid of its own (its functional must not have one)."""
    grids = dft.gen_grid.Grids(mf.mol)
    grids.level = level
    grids.build()

    def density(dm):
        ao = dft.numint.eval_ao(mf.mol, grids.coords, deriv=1)
        rho = dft.numint.eval_rho(mf.mol, ao, dm, xctype="GGA")
        exc, vrho, vsigma = functional(grids.coords, grids.weights, rho[0], (rho[1:4] ** 2).sum(axis=0), b, C)
        # half of the potential's matrix element; the other half is its transpose
        factor = grids.weights * np.array([0.5 * vrho, *(2 * vsigma * rho[1:4])])
        return grids.weights @ (rho[0] * exc), ao, factor

    class WithRVV10(mf.__class__):
        def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
            dm = self.make_rdm1() if dm is None else dm
            veff = super().get_veff(mol, dm, dm_last, vhf_last, hermi)
            energy, ao, factor = density(np.asarray(dm))
            v = ao[0].T @ np.einsum("xg,xgi->gi", factor, ao)
            return lib.tag_array(veff + v + v.T, ecoul=veff.ecoul, exc=veff.exc + energy, vj=veff.vj, vk=veff.vk)

        def nonlocal_gradient(self):
            """The rVV10 term of the nuclear gradient on a fixed grid."""
            dm = self.make_rdm1()
            _, _, factor = density(dm)
            ao = dft.numint.eval_ao(self.mol, grids.coords, deriv=2)
            v = np.zeros((3, *dm.shape))
            rks_grad._gga_grad_sum_(v, self.mol, ao, factor, None, self.mol.ao_loc_nr())
            return np.array([
                -2 * np.einsum("xij,ij->x", v[:, first:last], dm[first:last])
                for _, _, first, last in self.mol.aoslice_by_atom()
            ])

    result = mf.view(WithRVV10)
    result.nlc = False
    return result
