"""FDE and subsystem DFT against Kohn-Sham DFT: wall time and peak memory of one calculation.

python benchmarks_tests/benchmark_FDE_sDFT.py sdft water_cluster_100 --ncores 4
python benchmarks_tests/benchmark_FDE_sDFT.py ks   water_cluster_47 --ncores 4
python benchmarks_tests/benchmark_FDE_sDFT.py fde  Caffeine_in_51_H2O --active 24 --ncores 4 [--fat 5] [--env-sdft]
python benchmarks_tests/benchmark_FDE_sDFT.py fde  Caffeine_in_22_H2O --active 24 --xc PBE0 --xc-env PBE
python benchmarks_tests/benchmark_FDE_sDFT.py ks   Caffeine_in_22_H2O --xc PBE0

One calculation per call, so that the peak resident memory printed is its own; run them one after
the other. The first call of each kind compiles the kernels (minutes), so repeat it for the timing.

Settings: PBE with LC94, def2-SVP with def2-universal-jfit, level-3 grids, conv_crit 1e-7. The time
is that of scf(); building the Mol and Basis objects is printed separately. With a hybrid functional
(--xc PBE0, B3LYP) Kohn-Sham DFT fits Coulomb and exchange in def2-universal-jkfit; FDE keeps
def2-universal-jfit for the Coulomb term and fits the exact exchange of a hybrid subsystem in the
def2-universal-jkfit functions on its atoms (--xc-env gives the environment another functional);
sDFT does the same for every subsystem (--xc TPSS, R2SCAN, PBE0, B3LYP also work there).

STRUCTURE is an xyz file or the name of one in benchmarks_tests/ or in
benchmarks_tests/FINAL_Benchmarks_for_paper/Structures/ (water_cluster_N, N = 1 ... 139).
For `fde` the first --active atoms are the active subsystem and the rest the environment;
--fat N allows up to N freeze-and-thaw cycles; --env-sdft takes the frozen density of the
environment from an sDFT calculation of the environment alone (its time is included).
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('method', choices=['sdft', 'fde', 'ks'])
parser.add_argument('structure')
parser.add_argument('--ncores', type=int, default=4)
parser.add_argument('--basis', default='def2-SVP')
parser.add_argument('--xc', default='PBE')
parser.add_argument('--xc-env', default=None, help='fde: functional of the environment (default: --xc)')
parser.add_argument('--kedf', default='LC94')
parser.add_argument('--active', type=int, default=None, help='fde: number of leading atoms in the active subsystem')
parser.add_argument('--fat', type=int, default=0, help='fde: maximum number of freeze-and-thaw cycles')
parser.add_argument('--env-sdft', action='store_true', help='fde: environment density from sDFT')
parser.add_argument('--rho-cutoff-xc', type=float, default=None,
                    help='sdft: density below which the xc functionals of a single subsystem are skipped')
parser.add_argument('--repeat', type=int, default=1, help='repeat the calculation in the same process')
args = parser.parse_args()
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = str(args.ncores)

from pyfock import Basis, DFT, FDE, Mol, XC, sDFT    # noqa: E402  (after the thread settings)


def peak_memory_gb():
    try:
        import resource
    except ImportError:          # Windows
        return float('nan')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1e9 if sys.platform == 'darwin' else 1e6)


def basis_of(mol, name):
    return Basis(mol, {'all': Basis.load(mol=mol, basis_name=name)})


path = next((p for p in (Path(args.structure), HERE / (args.structure + '.xyz'),
                         HERE / 'FINAL_Benchmarks_for_paper' / 'Structures' / (args.structure + '.xyz'))
             if p.is_file()), None)
if path is None:
    sys.exit('structure not found: ' + args.structure)
t0 = time.time()
mol = Mol(coordfile=str(path))
basis = basis_of(mol, args.basis)
hybrid = any(XC.is_hybrid(int(fid)) for fid in XC.resolve_functional(args.xc))
auxbasis = basis_of(mol, 'def2-universal-jkfit' if (hybrid and args.method == 'ks') else 'def2-universal-jfit')
print(f'{path.name}: {mol.natoms} atoms, {basis.bfs_nao} basis functions, {auxbasis.bfs_nao} auxiliary functions; '
      f'Mol and Basis objects {time.time() - t0:.2f} s', flush=True)

for repetition in range(args.repeat):
    t0 = time.time()
    if args.method == 'ks':
        calc = DFT(mol, basis, auxbasis, xc=args.xc)
        calc.conv_crit = 1e-7
        calc.ncores = args.ncores
        energy, _ = calc.scf()
        note = f'{calc.niter} iterations'
    elif args.method == 'sdft':
        calc = sDFT(mol, basis, auxbasis=auxbasis, xc=args.xc, kedf=args.kedf, conv_crit=1e-7, ncores=args.ncores)
        calc.rho_cutoff_xc = args.rho_cutoff_xc
        energy, _ = calc.scf()
        note = f'{calc.nsub} subsystems, {calc.niter} cycles'
    else:
        if args.active is None:
            sys.exit('fde needs --active N')
        calc = FDE(mol, basis, active_atoms=range(args.active), auxbasis=auxbasis, xc=args.xc, kedf=args.kedf,
                   conv_crit=1e-7, ncores=args.ncores, xc_env=args.xc_env)
        calc.fat_cycles = args.fat
        calc.save_embedding_potential = False
        note = f'active {calc.active_atoms[0]}-{calc.active_atoms[-1]}'
        if args.env_sdft:
            mol_env = Mol(atoms=mol.atoms[args.active:])
            env = sDFT(mol_env, basis_of(mol_env, args.basis), xc=args.xc, kedf=args.kedf, conv_crit=1e-7,
                       ncores=args.ncores)
            env.scf()
            calc.env_dmat = env.total_density_matrix()
            note += f', environment from sDFT ({time.time() - t0:.2f} s)'
        energy, _ = calc.scf()
        if args.env_sdft:
            energy += env.energies['kinetic_nonadditive']
        note += f', {len(calc.fat_energies) - 1} freeze-and-thaw cycles'
    print(f'\n{args.method} {path.name}, {args.ncores} threads, run {repetition + 1}: E = {energy:.10f} Ha, '
          f'wall time {time.time() - t0:.2f} s ({note}), peak memory {peak_memory_gb():.2f} GB', flush=True)
