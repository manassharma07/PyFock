"""
Time and memory of the charges (Charges) and the localized orbitals (Localization) after an SCF.

    python3 benchmark_charges_localization.py Decane_C10H22.xyz --ncores 4

The functions run once for a water molecule first, so that the compilation is not timed. The fastest of three runs is printed, and
the largest memory of the process above that before the call. Runs of more than 10 s are not repeated.
"""
import argparse
import contextlib
import io
import threading
import time

import psutil

from pyfock import Basis, Charges, DFT, Localization, Mol

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('xyz')
parser.add_argument('--basis', default='def2-SVP')
parser.add_argument('--ncores', type=int, default=4)
args = parser.parse_args()
ncores = args.ncores
WATER = [['O', 0.0, 0.0, 0.0], ['H', 0.757, 0.586, 0.0], ['H', -0.757, 0.586, 0.0]]


def functions(mol):
    """The functions to time, for the converged density and orbitals of the molecule."""
    basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=args.basis)})
    dft = DFT(mol, basis, xc='PBE', ncores=ncores)
    dft.sao = True
    start = time.perf_counter()
    dmat = dft.scf()[1]
    scf = time.perf_counter() - start
    occupied = dft.mo_coefficients[:, dft.mo_occupations > 0]
    return scf, basis, occupied.shape, {
        'Mulliken': lambda: Charges.mulliken(mol, basis, dmat),
        'Löwdin': lambda: Charges.lowdin(mol, basis, dmat, ncores=ncores),
        'Bader': lambda: Charges.bader(mol, basis, dmat, ncores=ncores),
        'Boys': lambda: Localization.boys(mol, basis, occupied, ncores=ncores),
        'Pipek-Mezey': lambda: Localization.pipek_mezey(mol, basis, occupied, ncores=ncores),
        'Edmiston-Ruedenberg': lambda: Localization.edmiston_ruedenberg(mol, basis, occupied, ncores=ncores),
    }


def measure(function):
    """Seconds, and the largest memory above that at the start in MB."""
    process = psutil.Process()
    before = process.memory_info().rss
    largest = before
    finished = threading.Event()

    def watch():
        nonlocal largest
        while not finished.wait(0.005):
            largest = max(largest, process.memory_info().rss)

    thread = threading.Thread(target=watch)
    thread.start()
    start = time.perf_counter()
    function()
    seconds = time.perf_counter() - start
    finished.set()
    thread.join()
    return seconds, (largest - before) / 1024 ** 2


with contextlib.redirect_stdout(io.StringIO()):
    for function in functions(Mol(atoms=WATER))[-1].values():
        function()
    scf, basis, (_, norb), jobs = functions(Mol(coordfile=args.xyz))
print(f'{args.xyz}: {basis.bfs_nao} Cartesian functions, {norb} occupied orbitals, {ncores} threads, SCF {scf:.1f} s')
for name, function in jobs.items():
    results = []
    while len(results) < 3 and not (results and results[-1][0] > 10.0):
        with contextlib.redirect_stdout(io.StringIO()):
            results.append(measure(function))
    print(f'{name:<20}{min(r[0] for r in results):>10.3f} s {max(r[1] for r in results):>8.0f} MB', flush=True)
