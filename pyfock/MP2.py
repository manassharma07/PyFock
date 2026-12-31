"""
Second-order Møller-Plesset perturbation theory (MP2) with density fitting.

>>> from pyfock import Basis, DFT, MP2, Mol
>>> hf = DFT(mol, basis, auxbasis, xc='HF', ncores=4)
>>> hf.scf()
>>> mp2 = MP2(hf)
>>> energy = mp2.run()

docs/developers/coupled_cluster.md has the details.

C. Møller and M. S. Plesset, Phys. Rev. 46, 618 (1934); M. Feyereisen, G. Fitzgerald and A. Komornicki, Chem. Phys. Lett. 208,
359 (1993) [density fitting]; S. Grimme, J. Chem. Phys. 118, 9095 (2003) [spin-component scaling]; Y. Jung, R. C. Lochan,
A. D. Dutoi and M. Head-Gordon, J. Chem. Phys. 121, 9793 (2004) [scaled opposite-spin MP2].
"""
from timeit import default_timer as timer

import numpy as np
import psutil

from . import Correlation_Helper as common
from . import MP2_Helper as kernels

__all__ = ['MP2']

BLOCK_BYTES = 2 * 1024 ** 2
"""Size of the integrals ``(ia|jb)`` that a thread forms with one matrix product."""


class MP2:
    """
    MP2 correlation energy from the orbitals of a Hartree-Fock calculation, closed-shell or spin-polarized.

    Parameters
    ----------
    hf : DFT
        The Hartree-Fock calculation, ``DFT(mol, basis, auxbasis, xc='HF')``, with or without density fitting. If ``scf()``
        has not been called yet, :meth:`run` does it.
    auxbasis : Basis, optional
        Auxiliary basis set for the correlation energy (one of the ``...-rifit`` sets, not the one of the SCF). Default: the
        def2 set for the orbital basis set, see :func:`pyfock.Correlation_Helper.default_auxbasis`.
    frozen_core : bool or int
        True leaves the core orbitals out of the correlation, False correlates all electrons, a number freezes that many of
        the lowest orbitals.
    ncores : int, optional
        Number of threads. Default: that of ``hf``.
    """

    def __init__(self, hf, auxbasis=None, frozen_core=True, ncores=None):
        self.hf = hf
        """The Hartree-Fock calculation."""
        self.auxbasis = auxbasis
        """Auxiliary basis set for the correlation energy."""
        self.frozen_core = frozen_core
        """True, False, or the number of the lowest orbitals that are not correlated."""
        self.ncores = hf.ncores if ncores is None else ncores
        """Number of threads."""
        self.precision = 'mixed'
        """``'mixed'`` forms the integrals ``(ia|jb)`` in single precision and everything else in double precision, which is
        twice as fast and changes the energy by less than 1e-7 Hartree; ``'double'`` uses double precision throughout."""
        self.max_memory = None
        """Largest size in GB of the half-transformed integrals that are held at a time. Default: half of the free memory.
        With less memory the integrals over the basis functions are evaluated several times."""

        self.E_corr = None
        """MP2 correlation energy (Hartree)."""
        self.E_same_spin = None
        """Part of the correlation energy from pairs of electrons with the same spin (Hartree)."""
        self.E_opposite_spin = None
        """Part of the correlation energy from pairs of electrons with opposite spin (Hartree)."""
        self.Total_energy = None
        """Hartree-Fock energy plus MP2 correlation energy (Hartree)."""
        self.E_scs = None
        """Spin-component scaled (SCS) MP2 correlation energy, 1.2 times the opposite-spin and 1/3 of the same-spin part."""
        self.E_sos = None
        """Scaled opposite-spin (SOS) MP2 correlation energy, 1.3 times the opposite-spin part."""
        self.pair_energies = None
        """Correlation energy of every pair of occupied orbitals of a closed shell, ``(nocc, nocc)``; the sum is
        :attr:`E_corr`."""
        self.nfrozen = None
        """Number of frozen orbitals (of each spin)."""

    def run(self):
        """Calculate the MP2 energy, print the results and return the total energy (Hartree)."""
        if self.precision not in ('mixed', 'double'):
            raise ValueError("precision is 'mixed' or 'double'.")
        start = timer()
        spins = common.reference_orbitals(self.hf, self.frozen_core, 'MP2')
        hf_time = timer() - start
        if self.auxbasis is None:
            self.auxbasis, auxname = common.default_auxbasis(self.hf.mol, self.hf.basis)
        else:
            auxname = 'as given'
        self.nfrozen = spins[0].nfrozen
        dtype = np.float32 if self.precision == 'mixed' else np.float64
        with common.Threads(self.ncores) as threads:
            t0 = timer()
            fitted = common.FittedIntegrals(self.hf.basis, self.auxbasis, threads.n)
            self._print_header(spins, auxname, fitted.naux)
            size = sum(s.nocc * s.nvir for s in spins) * fitted.naux * np.dtype(dtype).itemsize
            free = psutil.virtual_memory().available
            if size > 0.9 * free:
                raise MemoryError(f'MP2 needs {size / 1e9:.1f} GB for the fitted integrals, {free / 1e9:.1f} GB are free.')
            limit = 0.5 * (free - size) if self.max_memory is None else self.max_memory * 1e9
            B = [fitted.over_orbitals(s.C_occ, s.C_vir, dtype, limit) for s in spins]
            t1 = timer()
            with common.Threads(threads.n, blas=1):
                same, opposite = self._energies(spins, B, threads.n)
            t2 = timer()
        self.E_same_spin, self.E_opposite_spin = float(same), float(opposite)
        self.E_corr = self.E_same_spin + self.E_opposite_spin
        self.E_scs = 1.2 * self.E_opposite_spin + self.E_same_spin / 3.0
        self.E_sos = 1.3 * self.E_opposite_spin
        self.Total_energy = float(self.hf.Total_energy) + self.E_corr
        self._print_results(t1 - t0, t2 - t1, timer() - start - hf_time)
        return self.Total_energy

    def _energies(self, spins, B, nthreads):
        """Same-spin and opposite-spin parts of the correlation energy."""
        def pairs(left, right, same_spin):
            l, r = spins[left], spins[right]
            if min(l.nocc, l.nvir, r.nocc, r.nvir) == 0:
                return np.zeros((2, l.nocc, r.nocc))
            block = max(1, min(r.nocc, BLOCK_BYTES // (B[left].itemsize * l.nvir * r.nvir)))
            return kernels.pair_energies(nthreads, B[left], B[right], l.e_occ, l.e_vir, r.e_occ, r.e_vir, same_spin, block)

        if len(spins) == 1:
            direct, crossed = pairs(0, 0, True)
            self.pair_energies = 2.0 * direct - crossed
            return np.sum(direct) - np.sum(crossed), np.sum(direct)
        same = 0.0
        for spin in range(2):
            direct, crossed = pairs(spin, spin, True)
            same += 0.5 * (np.sum(direct) - np.sum(crossed))
        return same, np.sum(pairs(0, 1, False)[0])

    def _print_header(self, spins, auxname, naux):
        def numbers(name):
            values = [getattr(s, name) for s in spins]
            return str(values[0]) if len(values) == 1 else f'{values[0]} (alpha), {values[1]} (beta)'
        print('\n' + common.LINE + '\nMP2\n' + common.LINE + '\n')
        print('Frozen core orbitals: ' + numbers('nfrozen'))
        print('Correlated occupied orbitals: ' + numbers('nocc'))
        print('Virtual orbitals: ' + numbers('nvir'))
        print(f'Auxiliary functions: {naux} ({auxname})\n', flush=True)

    def _print_results(self, t_integrals, t_energy, t_total):
        label = 40
        for name, value in (('Hartree-Fock Energy', float(self.hf.Total_energy)),
                            ('MP2 Same-Spin Energy', self.E_same_spin),
                            ('MP2 Opposite-Spin Energy', self.E_opposite_spin),
                            ('MP2 Correlation Energy', self.E_corr),
                            ('SCS-MP2 Correlation Energy', self.E_scs),
                            ('SOS-MP2 Correlation Energy', self.E_sos),
                            ('MP2 Total Energy', self.Total_energy)):
            print(f'{name:<{label}}{value:>20.10f}')
        print(common.LINE)
        print(f"{'Fitted integrals':<{label}}{t_integrals:>10.2f} s")
        print(f"{'Pair energies':<{label}}{t_energy:>10.2f} s")
        print(f"{'Time taken for MP2':<{label}}{t_total:>10.2f} s\n", flush=True)
