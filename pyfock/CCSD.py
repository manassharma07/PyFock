"""
Coupled cluster with single and double excitations (CCSD) and with perturbative triples, CCSD(T), with density fitting.

>>> from pyfock import Basis, CCSD, DFT, Mol
>>> hf = DFT(mol, basis, auxbasis, xc='HF', ncores=4)
>>> hf.scf()
>>> cc = CCSD(hf, triples=True)
>>> energy = cc.run()

docs/developers/coupled_cluster.md has the equations and the algorithms.

G. D. Purvis and R. J. Bartlett, J. Chem. Phys. 76, 1910 (1982) [CCSD]; K. Raghavachari, G. W. Trucks, J. A. Pople and
M. Head-Gordon, Chem. Phys. Lett. 157, 479 (1989) [(T)]; H. Koch, O. Christiansen, R. Kobayashi, P. Jørgensen and T. Helgaker,
Chem. Phys. Lett. 228, 233 (1994) [integrals dressed with the singles]; P. Pulay, Chem. Phys. Lett. 73, 393 (1980) [DIIS];
T. J. Lee and P. R. Taylor, Int. J. Quantum Chem. Symp. 23, 199 (1989) [T1 diagnostic]; A. G. Taube and R. J. Bartlett,
J. Chem. Phys. 128, 164101 (2008) [frozen natural orbitals]; E. Solomonik and J. Demmel, Comput. Methods Appl. Math. 21, 211
(2021) [products of symmetric tensors, used for the triples].
"""
from timeit import default_timer as timer

import numpy as np
import psutil

from . import Correlation_Helper as common
from . import CCSD_Helper as kernels
from . import MP2_Helper

__all__ = ['CCSD']


class CCSD:
    """
    CCSD and CCSD(T) energies from the orbitals of a closed-shell Hartree-Fock calculation.

    Parameters
    ----------
    hf : DFT
        The Hartree-Fock calculation, ``DFT(mol, basis, auxbasis, xc='HF')``, with or without density fitting. If ``scf()``
        has not been called yet, :meth:`run` does it.
    auxbasis : Basis, optional
        Auxiliary basis set for the correlation energy (one of the ``...-rifit`` sets, not the one of the SCF). Default: the
        def2 set for the orbital basis set, see :func:`pyfock.Correlation_Helper.default_auxbasis`.
    triples : bool
        True adds the perturbative triples: CCSD(T).
    frozen_core : bool or int
        True leaves the core orbitals out of the correlation, False correlates all electrons, a number freezes that many of
        the lowest orbitals.
    ncores : int, optional
        Number of threads. Default: that of ``hf``.
    """

    def __init__(self, hf, auxbasis=None, triples=False, frozen_core=True, ncores=None):
        self.hf = hf
        """The Hartree-Fock calculation."""
        self.auxbasis = auxbasis
        """Auxiliary basis set for the correlation energy."""
        self.triples = triples
        """True calculates the perturbative triples after the CCSD iterations."""
        self.frozen_core = frozen_core
        """True, False, or the number of the lowest orbitals that are not correlated."""
        self.ncores = hf.ncores if ncores is None else ncores
        """Number of threads."""
        self.conv_crit = 1e-7
        """The iterations stop when the correlation energy changes by less than this (Hartree) ..."""
        self.conv_crit_amplitudes = 1e-5
        """... and the norm of the change of the amplitudes is below this."""
        self.max_itr = 50
        """Largest number of iterations."""
        self.diis_space = 8
        """Number of iterations that the DIIS extrapolation uses. A smaller number saves memory."""
        self.fno_threshold = None
        """Threshold for frozen natural orbitals. If it is set, for example to 1e-5, the virtual orbitals are replaced by the
        natural orbitals of the MP2 density, and those with an occupation below the threshold are left out. The MP2 energy that
        is lost in this way is added to the result (:attr:`E_fno`). Default: None, all virtual orbitals."""
        self.precision = 'mixed'
        """``'mixed'`` does the matrix products of the iterations and the triples in single precision; the leading integrals,
        the amplitudes and the energies are in double precision. This is about twice as fast and changes the energy by about
        1e-8 Hartree. ``'double'`` uses double precision throughout."""
        self.triples_algo = None
        """``'tiles'`` needs half the operations, ``'ijk'`` less memory. Default: None, ``'tiles'`` if the memory is
        sufficient."""
        self.max_memory = None
        """Largest size in GB of the integrals over four virtual orbitals that are held in memory. Default: 60 % of what is
        free. The other ones are evaluated in every iteration."""

        self.converged = False
        """True if the iterations have converged."""
        self.niter = 0
        """Number of iterations."""
        self.E_mp2 = None
        """MP2 correlation energy, the energy of the first amplitudes (Hartree)."""
        self.E_ccsd = None
        """CCSD correlation energy (Hartree), without :attr:`E_fno`."""
        self.E_triples = None
        """Energy of the perturbative triples (Hartree)."""
        self.E_fno = 0.0
        """MP2 correlation energy of the natural orbitals that were left out (Hartree); 0 without ``fno_threshold``."""
        self.E_corr = None
        """Correlation energy: the sum of :attr:`E_ccsd`, :attr:`E_triples` and :attr:`E_fno` (Hartree)."""
        self.Total_energy = None
        """Hartree-Fock energy plus :attr:`E_corr` (Hartree)."""
        self.t1 = None
        """Singles amplitudes ``t1[i, a]`` in the basis of the correlated occupied and the virtual orbitals."""
        self.t2 = None
        """Doubles amplitudes ``t2[i, j, a, b]``."""
        self.T1_diagnostic = None
        """Norm of the singles divided by the square root of the number of correlated electrons. Above about 0.02, a single
        determinant may be a poor starting point, and the results less reliable."""
        self.nfrozen = None
        """Number of frozen core orbitals."""
        self.timings = {}
        """Wall times of the steps in seconds."""

    def run(self):
        """Calculate the CCSD or CCSD(T) energy, print the results and return the total energy (Hartree)."""
        if self.precision not in ('mixed', 'double'):
            raise ValueError("precision is 'mixed' or 'double'.")
        if self.triples_algo not in (None, 'tiles', 'ijk'):
            raise ValueError("triples_algo is 'tiles', 'ijk' or None.")
        self.name = 'CCSD(T)' if self.triples else 'CCSD'
        start = timer()
        spins = common.reference_orbitals(self.hf, self.frozen_core, self.name)
        hf_time = timer() - start
        if len(spins) != 1:
            raise NotImplementedError(f'{self.name} is available for closed shells only. MP2 also takes open shells.')
        orbitals = spins[0]
        if orbitals.nocc < 1 or orbitals.nvir < 1:
            raise ValueError(f'{self.name} needs at least one correlated occupied and one virtual orbital; there are '
                             f'{orbitals.nocc} and {orbitals.nvir}.')
        if self.auxbasis is None:
            self.auxbasis, auxname = common.default_auxbasis(self.hf.mol, self.hf.basis)
        else:
            auxname = 'as given'
        self.nfrozen = orbitals.nfrozen
        self.converged = False
        self.E_triples = None
        self.E_fno = 0.0
        self.timings = {}
        real = np.float32 if self.precision == 'mixed' else np.float64
        with common.Threads(self.ncores) as threads:
            t0 = timer()
            fitted = common.FittedIntegrals(self.hf.basis, self.auxbasis, threads.n)
            self._print_header(orbitals, auxname, fitted.naux)
            if self.fno_threshold is None:
                self._check_memory(orbitals.nocc, orbitals.nvir, fitted.naux, real)
                Bo, Bvv = fitted.over_all_orbitals(orbitals, real)
            else:
                orbitals, Bo, e_mp2 = self._natural_orbitals(orbitals, fitted, threads.n, real)
                Bvv = fitted.over_orbitals(orbitals.C_vir, orbitals.C_vir, real)
            self.timings['fitted integrals'] = timer() - t0
            with common.Threads(threads.n, blas=1):
                equations = _Equations(orbitals, Bo, Bvv, threads.n, real, self.max_memory)
                del Bo, Bvv
                self._iterate(equations)
                if self.fno_threshold is not None:
                    self.E_fno = e_mp2 - self.E_mp2
                    self.E_mp2 = e_mp2
                if self.triples and self.converged:
                    self.E_triples = equations.triples(self.t1, self.t2, self.triples_algo)
                self.timings.update(equations.times)
        self.T1_diagnostic = float(np.linalg.norm(self.t1) / np.sqrt(2 * orbitals.nocc))
        self.E_corr = self.E_ccsd + self.E_fno + (0.0 if self.E_triples is None else self.E_triples)
        self.Total_energy = float(self.hf.Total_energy) + self.E_corr
        self._print_results(timer() - start - hf_time)
        return self.Total_energy

    def _natural_orbitals(self, orbitals, fitted, nthreads, real):
        """
        Replace the virtual orbitals by the MP2 natural orbitals with an occupation above the threshold, chosen such that they
        diagonalize the Fock matrix. Returns the orbitals, their fitted integrals and the MP2 energy with all orbitals.
        """
        no, nv = orbitals.nocc, orbitals.nvir
        Bo = fitted.over_orbitals(orbitals.C_occ, orbitals.C)
        with common.Threads(nthreads, blas=1):
            energy, density = MP2_Helper.virtual_density(nthreads, Bo[:, no:].astype(real), orbitals.e_occ, orbitals.e_vir)
        occupations, natural = np.linalg.eigh(density)
        keep = occupations > self.fno_threshold
        if not np.any(keep):
            raise ValueError(f'No natural orbital has an occupation above fno_threshold = {self.fno_threshold}.')
        natural = natural[:, keep]
        energies, rotation = np.linalg.eigh(natural.T @ (orbitals.e_vir[:, None] * natural))
        natural = natural @ rotation
        orbitals.C = np.ascontiguousarray(np.hstack([orbitals.C_occ, orbitals.C_vir @ natural]))
        orbitals.energies = np.concatenate([orbitals.e_occ, energies])
        orbitals.nvir = natural.shape[1]
        print(f'Natural orbitals: {orbitals.nvir} of {nv} virtual orbitals have an occupation above {self.fno_threshold:g}\n',
              flush=True)
        self._check_memory(no, orbitals.nvir, fitted.naux, real)
        # rotate the integrals one occupied orbital at a time
        rotated = np.empty((no, no + orbitals.nvir, fitted.naux))
        for i in range(no):
            rotated[i, :no] = Bo[i, :no]
            np.dot(natural.T, Bo[i, no:], out=rotated[i, no:])
        return orbitals, rotated, energy

    def _check_memory(self, no, nv, naux, real):
        """Stop before the calculation if the amplitudes do not fit into the memory."""
        size = np.dtype(real).itemsize
        doubles = no * no * nv * nv * (3 * 8 + 14 * size + self.diis_space * (8 + size) / 2)
        fitted = naux * ((no + nv) ** 2 + 4 * no * nv) * size
        self.memory = (doubles + fitted) / 1e9
        free = psutil.virtual_memory().available / 1e9
        if self.memory > 0.95 * free:
            raise MemoryError(f'{self.name} with {no} occupied and {nv} virtual orbitals needs at least {self.memory:.1f} GB, '
                              f'{free:.1f} GB are free. fno_threshold reduces the number of virtual orbitals.')

    def _iterate(self, eq):
        t1 = np.zeros((eq.no, eq.nv))
        t2 = np.empty((eq.no, eq.no, eq.nv, eq.nv))
        kernels.first_doubles(eq.ovov, eq.e_occ, eq.e_vir, t2)
        new2 = np.empty_like(t2)
        self.E_mp2 = energy = float(kernels.correlation_energy(eq.ovov, t1, t2))
        print(f"{'Iteration':>9}{'Correlation energy':>22}{'Change':>13}{'Amplitudes':>13}{'Time (s)':>11}")
        print(f'{0:>9}{energy:>22.10f}', flush=True)
        diis = _Extrapolation(self.diis_space, eq.no, eq.nv, eq.real)
        for self.niter in range(1, self.max_itr + 1):
            start = timer()
            new1, norm = eq.update(t1, t2, new2)
            t0 = timer()
            t1 = diis.next(t1, t2, new1, new2)
            before, energy = energy, float(kernels.correlation_energy(eq.ovov, t1, t2))
            eq.clock('extrapolation and energy', t0)
            print(f'{self.niter:>9}{energy:>22.10f}{energy - before:>13.2e}{norm:>13.2e}{timer() - start:>11.2f}', flush=True)
            if abs(energy - before) < self.conv_crit and norm < self.conv_crit_amplitudes:
                self.converged = True
                break
        self.E_ccsd, self.t1, self.t2 = energy, t1, t2
        if self.converged:
            print(f'CCSD Converged after {self.niter} iterations.\n', flush=True)
        else:
            print(f'WARNING: CCSD has not converged after {self.niter} iterations. The energies are those of the last iteration'
                  + (', and the triples are not calculated.' if self.triples else '.') + '\n', flush=True)

    def _print_header(self, orbitals, auxname, naux):
        print('\n' + common.LINE + f'\n{self.name}\n' + common.LINE + '\n')
        print(f'Frozen core orbitals: {orbitals.nfrozen}')
        print(f'Correlated occupied orbitals: {orbitals.nocc}')
        print(f'Virtual orbitals: {orbitals.nvir}')
        print(f'Auxiliary functions: {naux} ({auxname})\n', flush=True)

    def _print_results(self, t_total):
        label = 40
        lines = [('Hartree-Fock Energy', float(self.hf.Total_energy)), ('MP2 Correlation Energy', self.E_mp2),
                 ('CCSD Correlation Energy', self.E_ccsd)]
        if self.fno_threshold is not None:
            lines.append(('Natural Orbital Correction (MP2)', self.E_fno))
        lines.append(('CCSD Total Energy', float(self.hf.Total_energy) + self.E_ccsd + self.E_fno))
        if self.E_triples is not None:
            lines += [('Triples Energy (T)', self.E_triples), ('CCSD(T) Correlation Energy', self.E_corr),
                      ('CCSD(T) Total Energy', self.Total_energy)]
        for name, value in lines:
            print(f'{name:<{label}}{value:>20.10f}')
        print(f"{'T1 Diagnostic':<{label}}{self.T1_diagnostic:>20.6f}")
        print(common.LINE)
        triples = sum(t for name, t in self.timings.items() if name.startswith('triples'))
        iterations = sum(self.timings.values()) - triples - self.timings['fitted integrals']
        print(f"{'Fitted integrals':<{label}}{self.timings['fitted integrals']:>10.2f} s")
        print(f"{'CCSD iterations':<{label}}{iterations:>10.2f} s")
        if self.E_triples is not None:
            print(f"{'Triples':<{label}}{triples:>10.2f} s")
        print(f"{'Time taken for ' + self.name:<{label}}{t_total:>10.2f} s\n", flush=True)


class _Extrapolation:
    """
    DIIS extrapolation of the amplitudes; the error of a set of amplitudes is the change that the iteration made to it.

    The doubles are stored for the pairs ``i >= j`` of occupied orbitals.
    """

    def __init__(self, space, no, nv, real):
        self.space = max(1, int(space))
        pairs = no * (no + 1) // 2
        self.vectors = np.empty((self.space, pairs, nv * nv))
        self.errors = np.empty((self.space, pairs, nv * nv), dtype=real)
        self.singles = np.empty((self.space, no, nv))
        self.singles_errors = np.empty((self.space, no, nv))
        self.G = np.zeros((self.space, self.space))
        self.count = 0

    def next(self, t1, t2, new1, new2):
        """The singles for the next iteration; the doubles replace ``t2``."""
        k = self.count % self.space
        self.count += 1
        n = min(self.count, self.space)
        kernels.store_vectors(t2, new2, self.vectors[k], self.errors[k])
        self.singles[k] = new1
        self.singles_errors[k] = new1 - t1
        row = kernels.error_products(self.errors, n, k)
        row += np.einsum('mia,ia->m', self.singles_errors[:n], self.singles_errors[k])
        self.G[k, :n] = self.G[:n, k] = row
        # minimize |sum c e| with sum c = 1; the scaling keeps the equations well conditioned when the errors become small
        scale = 1.0 / np.sqrt(np.diag(self.G)[:n])
        c = np.zeros(n)
        if np.all(np.isfinite(scale)):
            values, vectors = np.linalg.eigh(self.G[:n, :n] * scale * scale[:, None])
            keep = values > 1e-12 * values[-1]
            c = scale * (vectors[:, keep] @ ((vectors[:, keep].T @ scale) / values[keep]))
            c /= c.sum()
        else:
            c[k] = 1.0
        kernels.combine_vectors(self.vectors, c, t2)
        return np.einsum('m,mia->ia', c, self.singles[:n])


class _Equations:
    """
    The integrals of a closed-shell molecule and one iteration of the CCSD equations (:meth:`update`).

    ``real`` is the precision of the matrix products.
    """

    def __init__(self, orbitals, Bo, Bvv, nthreads, real, max_memory=None):
        self.no, self.nv = no, nv = orbitals.nocc, orbitals.nvir
        self.nthreads = nthreads
        self.real = real
        self.e_occ, self.e_vir = orbitals.e_occ.copy(), orbitals.e_vir.copy()
        self.naux = Bo.shape[2]
        self.times = {}
        self.buffers = {}
        ov = np.ascontiguousarray(Bo[:, no:]).reshape(no * nv, self.naux)
        self.ovov = np.empty((no * nv, no * nv))
        kernels.product(nthreads, ov, ov, self.ovov)
        self.ovov = self.ovov.reshape(no, nv, no, nv)
        self.Boo = Bo[:, :no].astype(real)
        self.Bov = ov.astype(real).reshape(no, nv, self.naux)
        self.Bov_t = np.ascontiguousarray(ov.T.astype(real))
        self.Bvv = Bvv
        self.X = np.empty((no, nv, no, nv), dtype=real)
        kernels.exchange_order(self.ovov, self.X)
        self._ladder_blocks(max_memory)

    def _ladder_blocks(self, max_memory):
        """Evaluate the integrals of the ladder; those that do not fit into the memory are evaluated in every iteration."""
        start = timer()
        no, nv, size = self.no, self.nv, np.dtype(self.real).itemsize
        pairs, holes = nv * (nv + 1) // 2, no * (no + 1) // 2
        self.hole_rows = np.empty((holes, pairs), dtype=self.real), np.empty((holes, pairs - nv), dtype=self.real)
        kernels.hole_ladder_integrals(self.ovov, *self.hole_rows)
        budget = 0.6 * psutil.virtual_memory().available if max_memory is None else max_memory * 1e9
        row = 2 * pairs * size
        rows = no * nv + pairs
        limit = rows if rows * row <= budget else max(no + nv, int(min(budget / 4, 2e9) // row))
        self.blocks = []
        a1 = nv
        while a1 > 0:
            a0 = a1 - 1
            while a0 > 0 and kernels.ladder_row(a1, 0, no) - kernels.ladder_row(a0 - 1, 0, no) <= limit:
                a0 -= 1
            self.blocks.append([a0, a1, None])
            a1 = a0
        # one block of memory is for those that are not stored
        used = 0 if len(self.blocks) == 1 else limit * row
        for block in self.blocks:
            need = (kernels.ladder_row(block[1], 0, no) - kernels.ladder_row(block[0], 0, no)) * row
            if used + need > budget and len(self.blocks) > 1:
                continue
            used += need
            block[2] = self._ladder_integrals(*block[:2])
        self.stored = sum(1 for b in self.blocks if b[2] is not None)
        self.ladder_memory = used
        self.clock('ladder integrals', start)

    def _ladder_integrals(self, a0, a1, buffers=None):
        pairs = self.nv * (self.nv + 1) // 2
        n = kernels.ladder_row(a1, 0, self.no) - kernels.ladder_row(a0, 0, self.no)
        if buffers is None:
            W = np.empty((n, pairs), dtype=self.real), np.empty((n, pairs - self.nv), dtype=self.real)
        else:
            W = self.buffer('W+', n, pairs), self.buffer('W-', n, pairs - self.nv)
        kernels.ladder_integrals(self.nthreads, a0, a1, self.Bvv, self.Bov, *W)
        return W

    def clock(self, name, start):
        self.times[name] = self.times.get(name, 0.0) + timer() - start

    def buffer(self, name, *shape):
        """A work array that the next iteration uses again."""
        size = int(np.prod(shape, dtype=np.int64))
        have = self.buffers.get(name)
        if have is None or have.size < size:
            self.buffers[name] = have = np.empty(size, dtype=self.real)
        return have[:size].reshape(shape)

    def product(self, name, A, B):
        """``A B^T`` in the work array ``name``."""
        C = self.buffer(name, A.shape[0], B.shape[0])
        kernels.product(self.nthreads, A, B, C)
        return C

    def pair_sum(self, name, A, B):
        """``sum_l A[l] B[l]^T`` in the work array ``name``."""
        C = self.buffer(name, A.shape[1], B.shape[1])
        kernels.sum_of_products(self.nthreads, A, B, C)
        return C.astype(np.float64)

    def update(self, t1, t2, new2):
        """
        One iteration: returns the new singles and the norm of the change of the amplitudes; the new doubles are written to
        ``new2``. docs/developers/coupled_cluster.md has the equations.
        """
        no, nv, naux = self.no, self.nv, self.naux
        ov, oo = no * nv, no * no
        Boo, Bov, Bvv = self.Boo, self.Bov, self.Bvv
        ladd = lambda x, f, y: kernels.scaled_sum(1.0, x, f, y, x)

        # Fitted integrals dressed with the singles (Dov without the bare part) and the Fock matrix without the orbital energies
        start = timer()
        t = t1.astype(self.real)
        tt = np.ascontiguousarray(t.T)
        Aov, Aoo = self.buffer('Aov', no, nv, naux), self.buffer('Aoo', no, no, naux)
        kernels.dress_occupied(t, Bvv, Aov)
        kernels.dress_occupied(t, Bov, Aoo)
        Doo = np.ascontiguousarray(Boo + Aoo.transpose(1, 0, 2))
        Dov, Dvv = self.buffer('Dov', no, nv, naux), self.buffer('Dvv', nv, nv, naux)
        kernels.dress_pairs(tt, Aov, Doo, Dov)
        kernels.dress_virtual(tt, Bov, Bvv, Dvv)
        gamma = 2 * (t.reshape(1, ov) @ Bov.reshape(ov, naux))
        Fov = self.product('c1', Bov.reshape(ov, naux), gamma).reshape(no, nv).astype(np.float64)
        Fvo = Fov.T - self.pair_sum('c2', Aov, Boo)
        Fov -= self.pair_sum('c2', Aoo, Bov)
        Foo = self.product('c1', Boo.reshape(oo, naux), gamma).reshape(no, no) - self.pair_sum('c2', Aoo, Boo)
        Fvv = self.product('c1', Bvv.reshape(nv * nv, naux), gamma).reshape(nv, nv) - self.pair_sum('c2', Aov, Bov)
        Fvo += Fvv @ t1.T - t1.T @ Foo - t1.T @ Fov @ t1.T
        Foo += Fov @ t1.T
        Fvv -= t1.T @ Fov
        self.clock('dressing with singles', start)

        # Singles, and the products of the doubles with the fitted integrals
        start = timer()
        t2r = self.buffer('t2', no, no, nv, nv)
        kernels.convert(t2, t2r)
        T, S, U = (self.buffer(name, ov, ov) for name in 'TSU')
        kernels.ring_matrices(t2r, T, S, U)
        Z = self.product('Z', U, self.Bov_t).reshape(no, nv, naux)
        R1 = Fvo.T + self.product('c1', Dvv.reshape(nv, nv * naux), Z.reshape(no, nv * naux)).T
        R1 -= self.pair_sum('c2', Z, Doo).T
        R1 += self.product('c1', U, Fov.reshape(1, ov).astype(self.real)).reshape(no, nv)
        Gvv = (Fvv - self.pair_sum('c2', Z, Bov)).astype(self.real)
        Goo = Foo + self.product('c1', Bov.reshape(no, nv * naux), Z.reshape(no, nv * naux))
        D = Dov.reshape(ov, naux)
        ladd(D, 1.0, Z.reshape(ov, naux))
        half_D = Z.reshape(ov, naux)
        kernels.scaled_sum(1.0, Bov.reshape(ov, naux), 0.5, D, half_D)
        ring = self.product('ring', half_D, D)
        self.clock('products with fitted integrals', start)

        # Rings with exchange-type integrals: P [T (X (S - T) - J)] and, with i and j exchanged, S (J - X S / 2)
        start = timer()
        X = self.X.reshape(ov, ov)
        J = self.buffer('J', ov, ov)
        kernels.ring_integrals(Doo, Dvv, J)
        E = U
        kernels.scaled_sum(1.0, S, -1.0, T, E)
        N = self.product('N', E, X)
        ladd(N, -1.0, J)
        ladd(ring, 1.0, self.product('ring2', T, N))
        N = self.product('N', S, X)
        kernels.scaled_sum(1.0, J, -0.5, N, N)
        ring_x = self.product('ring2', S, N)
        self.clock('rings', start)

        # Ladders
        start = timer()
        pairs, holes = nv * (nv + 1) // 2, no * (no + 1) // 2
        Tp, Tm = self.buffer('T+', holes, pairs), self.buffer('T-', holes - no, pairs - nv)
        kernels.pack_amplitudes(t2r, Tp, Tm)
        Mvv, Mvo = self.buffer('Mvv', no, no, nv, nv), self.buffer('Mvo', no, no, nv, no)
        for a0, a1, W in self.blocks:
            if W is None:
                W = self._ladder_integrals(a0, a1, self.buffers)
            kernels.unpack_ladder(a0, a1, self.product('L+', W[0], Tp), self.product('L-', W[1], Tm), Mvv, Mvo)
        Moo = np.empty((no, no, no, no), dtype=self.real)
        kernels.unpack_hole_ladder(self.product('L+', self.hole_rows[0], Tp), self.product('L-', self.hole_rows[1], Tm), Moo)
        self.clock('ladder', start)

        # Terms with one or two occupied summation indices
        start = timer()
        Woo = Moo + self.product('c1', Doo.reshape(oo, naux), Doo.reshape(oo, naux)).reshape(no, no, no, no).transpose(1, 3, 0, 2)
        half = self.buffer('half', no, no, nv, nv)
        part = self.buffer('part', no, no, nv, nv)
        kernels.product_over_rows(self.nthreads, np.ascontiguousarray(0.5 * Woo.astype(self.real)).reshape(oo, oo),
                                  t2r.reshape(oo, nv * nv), half.reshape(oo, nv * nv))
        Mvo -= 0.5 * np.matmul(tt, Moo)
        ladd(half, -1.0, self.product('part', Mvo.reshape(oo * nv, no), tt).reshape(part.shape))
        ladd(half, 1.0, self.product('part', t2r.reshape(oo * nv, nv), Gvv).reshape(part.shape))
        kernels.rotate_second(np.ascontiguousarray(Goo.T.astype(self.real)), t2r, part)
        ladd(half, -1.0, part)
        self.clock('other terms', start)

        start = timer()
        norm = kernels.new_doubles(t2, self.ovov, Mvv, half, ring.reshape(no, nv, no, nv), ring_x.reshape(no, nv, no, nv),
                                   self.e_occ, self.e_vir, new2)
        new1 = R1 / (self.e_occ[:, None] - self.e_vir)
        self.clock('new amplitudes', start)
        return new1, float(np.sqrt(norm + np.sum((new1 - t1) ** 2)))

    def triples(self, t1, t2, algo=None):
        """Energy of the perturbative triples. The integrals of the iterations are deleted first."""
        no, nv, naux, real = self.no, self.nv, self.naux, self.real
        start = timer()
        self.blocks = self.hole_rows = self.X = self.Bov_t = None
        self.buffers.clear()
        size = np.dtype(real).itemsize
        tile = kernels.triples_tile(no)
        pad = -(-no // kernels.LANES) * kernels.LANES
        if algo is None:
            need = size * (no * nv ** 2 * (nv + no) + 5 * (no * nv) ** 2 + no ** 3 * nv ** 2 + 3 * self.nthreads * (tile * no) ** 3)
            algo = 'tiles' if need < 0.8 * psutil.virtual_memory().available else 'ijk'
        Bov, Bvv = self.Bov.reshape(no * nv, naux), self.Bvv.reshape(nv * nv, naux)
        ovoo = self.product('ovoo', Bov, self.Boo.reshape(no * no, naux)).reshape(no, nv, no, no)
        t1, t2r, ovov = t1.astype(real), np.empty(t2.shape, dtype=real), np.empty(self.ovov.shape, dtype=real)
        kernels.convert(t2, t2r)
        kernels.convert(self.ovov, ovov)
        e_occ, e_vir = self.e_occ.astype(real), self.e_vir.astype(real)
        if algo == 'tiles':
            Bvo = np.ascontiguousarray(self.Bov.transpose(1, 0, 2)).reshape(nv * no, naux)
            M, N = np.empty((nv, nv, no, nv + no), dtype=real), np.empty((nv, no * no, nv + no), dtype=real)
            U, K = np.empty((nv, nv, no, no * no), dtype=real), np.empty((nv, nv, no, pad), dtype=real)
            kernels.triples_factors(Bvo, self.Bvv, t2r, ovoo, ovov, M, N, U, K)
            self.clock('triples: integrals', start)
            start = timer()
            parts = kernels.triples_by_tiles(self.nthreads, tile, t1, M, N, U, K, e_occ, e_vir)
        else:
            ovvv = self.product('ovvv', Bov, Bvv).reshape(no, nv, nv, nv)
            tl = np.empty((no, nv, nv, no), dtype=real)
            kernels.hole_order(t2r, tl)
            self.clock('triples: integrals', start)
            start = timer()
            parts = kernels.triples(self.nthreads, t1, t2r, tl, ovvv, ovoo, ovov, e_occ, e_vir)
        self.clock('triples', start)
        return float(parts[0] + parts[1])
