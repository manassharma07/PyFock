"""Spin-polarized SCF and analytical gradient on the GPU against the CPU: accuracy and speed.

The open shell is the icosyl radical C20H41 (doublet): icosane without one hydrogen atom of a methyl group. The
closed-shell icosane runs beside it with the same settings, which shows what the second spin costs on each device.

For every molecule the script reports the SCF energy on both devices, the number of iterations, the wall times of the
SCF and of the gradient, and the largest difference between the two gradients. The GPU calculations are timed on
their second run: the first one compiles the kernels and grows the memory pool of CuPy. One more GPU run measures the
peak of the device memory that CuPy has handed out (the pool itself keeps more).

Run it as::

    python benchmark_spin_polarized_gpu.py
    python benchmark_spin_polarized_gpu.py --xc B3LYP --basis def2-SVP
    python benchmark_spin_polarized_gpu.py --molecule Decane_C10H22 --xc PBE0

HF and hybrids are density-fitted with def2-universal-jkfit, every other functional with def2-universal-jfit, as DFT
chooses by default. PYFOCK_NCORES sets the number of CPU threads (default 8).
"""

import argparse
import contextlib
import io
import os

ncores = int(os.environ.get('PYFOCK_NCORES', 8))
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(variable, str(ncores))
os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "4")  # idle OpenBLAS threads sleep instead of spinning

import numpy as np
from timeit import default_timer as timer

from pyfock import Basis, DFT, DFT_Grad, Mol

STRUCTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'structures')


def molecules(name):
    """The closed-shell molecule ``name`` of ``structures/`` and its radical without the last hydrogen atom."""
    closed = Mol(coordfile=os.path.join(STRUCTURES, name + '.xyz'))
    atoms = [[symbol, *coords] for symbol, coords in zip(closed.atomicSpecies, closed.coords)]
    last_hydrogen = max(i for i, atom in enumerate(atoms) if atom[0] == 'H')
    radical = Mol(atoms=atoms[:last_hydrogen] + atoms[last_hydrogen + 1:])
    return [('radical', radical), ('closed shell', closed)]


def peak_device_memory(mol, xc, basis_name, conv_crit):
    """Peak of the device memory in use (GB) during one SCF and gradient on the GPU, from the allocations of CuPy."""
    from cupy.cuda import memory_hook

    class Peak(memory_hook.MemoryHook):
        name = 'Peak'
        used = peak = 0

        def malloc_postprocess(self, **kwargs):
            self.used += kwargs['mem_size']
            self.peak = max(self.peak, self.used)

        def free_postprocess(self, **kwargs):
            self.used -= kwargs['mem_size']

    with Peak() as hook:
        run(mol, xc, basis_name, conv_crit, True)
    return hook.peak / 1e9


def run(mol, xc, basis_name, conv_crit, use_gpu):
    """One SCF and one gradient: energy, iterations, gradient, the two wall times and whether it ran on the GPU."""
    basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})
    dft = DFT(mol, basis, xc=xc, conv_crit=conv_crit, ncores=ncores, use_gpu=use_gpu)
    dft.sao = True
    with contextlib.redirect_stdout(io.StringIO()):
        start = timer()
        energy = dft.scf()[0]
        t_scf = timer() - start
        start = timer()
        gradient = DFT_Grad(dft, verbose=False).calculate()['gradient']
        t_grad = timer() - start
    return float(energy), dft.niter, gradient, t_scf, t_grad, bool(dft.use_gpu)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--molecule', default='Icosane_C20H42', help='xyz basename in structures/ (default: %(default)s)')
    parser.add_argument('--basis', default='def2-SVP')
    parser.add_argument('--xc', default='PBE')
    parser.add_argument('--conv-crit', type=float, default=1e-7)
    parser.add_argument('--repeats', type=int, default=2, help='timed runs per device after the warm-up; the fastest counts')
    args = parser.parse_args(argv)

    print('=' * 110)
    print('Spin-polarized SCF and gradient, GPU vs CPU | %s | %s/%s | %d CPU threads'
          % (args.molecule, args.xc, args.basis, ncores))
    print('=' * 110)
    print('%-13s %-4s %18s %5s %9s %9s' % ('molecule', 'dev', 'energy (Ha)', 'iter', 'SCF (s)', 'grad (s)'))
    for label, mol in molecules(args.molecule):
        results = {}
        for use_gpu in (False, True):
            if use_gpu:
                run(mol, args.xc, args.basis, args.conv_crit, True)       # compiles the kernels
            best = None
            for _ in range(args.repeats):
                result = run(mol, args.xc, args.basis, args.conv_crit, use_gpu)
                if best is None or result[3] + result[4] < best[3] + best[4]:
                    best = result
            results[use_gpu] = best
            print('%-13s %-4s %18.10f %5d %9.2f %9.2f' % (label, 'GPU' if best[5] else 'CPU', *best[:2], *best[3:5]),
                  flush=True)
        cpu, gpu = results[False], results[True]
        print('%-13s GPU - CPU: energy %.1e Ha, gradient %.1e Ha/Bohr; speed-up: SCF %.1f, gradient %.1f'
              % (label, gpu[0] - cpu[0], np.abs(gpu[2] - cpu[2]).max(), cpu[3] / gpu[3], cpu[4] / gpu[4]), flush=True)
        if gpu[5]:
            print('%-13s peak device memory in use: %.2f GB' % (label, peak_device_memory(mol, args.xc, args.basis, args.conv_crit)),
                  flush=True)
        print(flush=True)


if __name__ == '__main__':
    main()
