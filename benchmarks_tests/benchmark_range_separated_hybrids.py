"""
Range-separated hybrids, VV10/rVV10 functionals and SCAN hybrids: time and memory of complete SCF calculations,
and of the gradient, with PyFock and with PySCF on the same grids, basis sets and convergence.

Every calculation runs in a process of its own, so the peak memory belongs to it alone. PyFock's Numba kernels are
compiled first, by the same calculation in another process whose times are not reported, unless --no-warm-up is given
(for repeated runs with the same NUMBA_CACHE_DIR).

    python3 benchmark_range_separated_hybrids.py --xyz Decane_C10H22.xyz --basis def2-SVP --threads 1 4 \
        --xc CAM-B3LYP WB97X-V WB97M-V --codes pyfock pyscf

Options: --gradient adds the nuclear gradient, --max-iter N stops the SCF after N iterations (for a quick
comparison per iteration), --gpu runs both codes on the GPU (PySCF through GPU4PySCF), --nlc-level sets the grid of the
nonlocal correlation in both. --no-ri uses four-center integrals instead of density fitting in both codes: stored in
memory if they fit (the default of both), or evaluated in every iteration with --direct.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))        # the PyFock of this repository
# PyFock name -> PySCF name
PYSCF_NAMES = {
    'CAM-B3LYP': 'CAMB3LYP', 'LC-BLYP': 'HYB_GGA_XC_LC_BLYP', 'WB97': 'WB97', 'WB97X': 'WB97X',
    'WB97X-D': 'HYB_GGA_XC_WB97X_D', 'WB97X-D3': 'HYB_GGA_XC_WB97X_D3', 'WB97X-V': 'WB97X_V', 'WB97M-V': 'WB97M_V',
    'B97M-V': 'B97M_V', 'VV10': 'GGA_XC_VV10', 'SCAN': 'SCAN,SCAN', 'SCAN0': 'SCAN0', 'R2SCAN0': 'R2SCAN0',
    'TPSSH': 'TPSSH', 'PBE0': 'PBE0', 'B3LYP': 'B3LYP', 'SCAN-VV10': 'SCAN_VV10', 'PBE': 'PBE,PBE',
}


def peak_memory_gb():
    try:
        import resource  # not available on Windows
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1e9 if sys.platform == 'darwin' else 1e6)
    except ImportError:
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e9


class DeviceMemory:
    """Largest memory in use on the GPU (of all processes) while the block runs, from samples every 20 ms."""

    def __enter__(self):
        import threading
        self.peak, self.done = 0.0, threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        import cupy as cp
        while not self.done.wait(0.02):
            free, total = cp.cuda.Device(0).mem_info
            self.peak = max(self.peak, (total - free) / 1e9)

    def __exit__(self, *exception):
        self.done.set()
        self.thread.join()


def run_pyfock(args):
    import contextlib
    import io
    from timeit import default_timer as timer

    import numba

    from pyfock import Basis, DFT, DFT_Grad, Mol
    numba.set_num_threads(args.threads[0])

    mol = Mol(coordfile=str(args.xyz))
    basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=args.basis)})
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        # loads the compiled kernels from the cache of Numba
        small = Mol(coordfile=str(HERE / 'structures' / 'H2O.xyz'))
        for molecule, orbitals in ((small, Basis(small, {'all': Basis.load(mol=small, basis_name=args.basis)})), (mol, basis)):
            text.truncate(0)
            start = timer()
            dft = DFT(molecule, orbitals, xc=args.xc[0], conv_crit=1e-7, ncores=args.threads[0], use_gpu=args.gpu)
            dft.sao = True
            dft.save_ao_values = False
            dft.nlc_grids_level = args.nlc_level
            dft.isDF = not args.no_ri
            dft.direct_scf = args.direct
            if args.max_iter:
                dft.max_itr = args.max_iter
            dft.scf()
            seconds = {'scf': timer() - start}
            if args.gpu and not dft.use_gpu:
                sys.exit('No usable GPU: PyFock ran on the CPU.')
            if args.gradient:
                start = timer()
                DFT_Grad(dft).calculate()
                seconds['gradient'] = timer() - start
    if args.verbose:
        print(text.getvalue())
    result = dict(seconds, energy=float(dft.Total_energy), iterations=int(dft.niter), functions=int(dft.basis.bfs_nao))
    return result


def run_pyscf(args):
    from timeit import default_timer as timer

    from pyscf import dft, gto

    def calculate(xyz):
        mol = gto.M(atom=str(xyz), basis=args.basis, ecp=args.basis, verbose=4 if args.verbose else 0, max_memory=args.max_memory)
        start = timer()
        xc = PYSCF_NAMES[args.xc[0]]
        # the default fit bases of PyFock
        fit = 'def2-universal-jkfit' if dft.libxc.is_hybrid_xc(xc) else 'def2-universal-jfit'
        mf = dft.RKS(mol)
        if args.no_ri:
            if args.direct:
                mf.max_memory = 0       # no integrals in memory
        else:
            mf = mf.density_fit(auxbasis=fit)
        mf.xc = xc
        mf.grids.level = 3
        mf.nlcgrids.level = args.nlc_level
        mf.conv_tol = 1e-7
        cycles = []
        if args.max_iter:
            mf.max_cycle = args.max_iter
        if args.gpu:
            mf = mf.to_gpu()
        mf.callback = lambda env: cycles.append(1)
        energy = mf.kernel()
        seconds = {'scf': timer() - start}
        if args.gradient:
            start = timer()
            mf.nuc_grad_method().kernel()
            seconds['gradient'] = timer() - start
        return dict(seconds, energy=float(energy), iterations=len(cycles), functions=int(mol.nao))

    if not args.gpu:
        return calculate(args.xyz)
    calculate(HERE / 'structures' / 'H2O.xyz')      # compiles the CuPy kernels
    return calculate(args.xyz)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--xyz', default='Decane_C10H22.xyz')
    parser.add_argument('--basis', default='def2-SVP')
    parser.add_argument('--xc', nargs='+', default=['CAM-B3LYP', 'WB97X-V', 'WB97M-V'])
    parser.add_argument('--threads', nargs='+', type=int, default=[4])
    parser.add_argument('--codes', nargs='+', default=['pyfock', 'pyscf'], choices=['pyfock', 'pyscf'])
    parser.add_argument('--nlc-level', type=int, default=1)
    parser.add_argument('--max-iter', type=int, default=0)
    parser.add_argument('--max-memory', type=int, default=8000, help='memory limit of PySCF in MB')
    parser.add_argument('--gradient', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--no-ri', action='store_true')
    parser.add_argument('--direct', action='store_true')
    parser.add_argument('--no-warm-up', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    xyz = Path(args.xyz)
    args.xyz = xyz if xyz.exists() else HERE / 'structures' / xyz

    if args.child:
        run = run_pyfock if args.codes == ['pyfock'] else run_pyscf
        if args.gpu:
            with DeviceMemory() as device:
                result = run(args)
            result['gpu_memory'] = device.peak
        else:
            result = run(args)
        result['memory'] = peak_memory_gb()
        print('RESULT ' + json.dumps(result), flush=True)
        return

    integrals = ('four-center integrals, ' + ('direct' if args.direct else 'stored')) if args.no_ri else 'density fitting'
    print(f'{args.xyz.name}, {args.basis}, {integrals}, grid level 3, nonlocal correlation on level {args.nlc_level}')
    print(f"{'functional':12s} {'code':7s} {'threads':>7s} {'SCF/s':>8s} {'iter':>5s} {'s/iter':>8s} {'grad/s':>8s} {'GB':>6s} {'energy/Ha':>18s}")
    for xc in args.xc:
        for code in args.codes:
            for threads in args.threads:
                environment = dict(os.environ, OPENBLAS_THREAD_TIMEOUT='4')
                for name in ('OMP', 'OPENBLAS', 'MKL', 'NUMEXPR', 'VECLIB_MAXIMUM', 'NUMBA'):
                    environment[f'{name}_NUM_THREADS' if name != 'VECLIB_MAXIMUM' else 'VECLIB_MAXIMUM_THREADS'] = str(threads)
                command = [sys.executable, str(Path(__file__).resolve()), '--child', '--xyz', str(args.xyz), '--basis', args.basis,
                           '--xc', xc, '--threads', str(threads), '--codes', code, '--nlc-level', str(args.nlc_level),
                           '--max-iter', str(args.max_iter), '--max-memory', str(args.max_memory)]
                command += [f'--{flag}' for flag in ('gradient', 'gpu', 'verbose', 'no-ri', 'direct')
                            if getattr(args, flag.replace('-', '_'))]
                if code == 'pyfock' and threads == args.threads[0] and not args.no_warm_up:
                    subprocess.run(command, capture_output=True, env=environment)
                run = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', env=environment)
                lines = [line for line in run.stdout.splitlines() if line.startswith('RESULT ')]
                if args.verbose:
                    print(run.stdout)
                if not lines:
                    print(f'{xc:12s} {code:7s} {threads:7d} failed\n{run.stderr[-1500:]}', flush=True)
                    continue
                r = json.loads(lines[-1][7:])
                print(f"{xc:12s} {code:7s} {threads:7d} {r['scf']:8.2f} {r['iterations']:5d} {r['scf'] / r['iterations']:8.2f} "
                      f"{r.get('gradient', float('nan')):8.2f} {r['memory']:6.2f} {r['energy']:18.9f}"
                      + (f"  GPU memory {r['gpu_memory']:.2f} GB" if 'gpu_memory' in r else ''), flush=True)


if __name__ == '__main__':
    main()
