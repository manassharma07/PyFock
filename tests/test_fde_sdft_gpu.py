"""
Hardware tests of the GPU versions of frozen-density embedding (:class:`pyfock.FDE`) and subsystem DFT
(:class:`pyfock.sDFT`) with ``use_gpu=True``: :mod:`pyfock.Integrals.eval_xc_emb_cupy` (grid terms),
:mod:`pyfock.XC.kinetic_cuda` (kinetic-energy functionals) and :mod:`pyfock.Embedding_Helper_cupy`
(density fitting, DIIS, linear algebra and the Harris step on the device).

The CPU code is the oracle:

* the kinetic-energy functionals against :func:`pyfock.XC.kinetic.kedf_compute`, all of them;
* the grid terms of all subsystems (monomolecular expansion) and of one density embedded in a frozen
  background against the CPU kernels, for LDA, GGA and meta-GGA subsystem functionals, the same or a
  different non-additive functional, with and without a kinetic functional, also with the work cut into
  many small chunks and in single precision;
* the exchange-correlation matrix of the whole system for the Harris step, also when the device runs out of
  memory in the middle of the pass;
* complete sDFT and FDE runs: the total energy to 1e-9 Ha in the same number of cycles and iterations
  (density fitting and four-center integrals, both basis expansions, Cartesian and spherical functions, a
  hybrid, the Harris step), FDE's embedding potential and the files it writes.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

cp = pytest.importorskip('cupy')
from numba import cuda

try:
    GPU_AVAILABLE = cuda.is_available() and cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    GPU_AVAILABLE = False
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not GPU_AVAILABLE, reason='CUDA device unavailable')]

from pyfock import Basis, FDE, Grids, Mol, sDFT                            # noqa: E402
from pyfock import Embedding_Helper as EH                                  # noqa: E402
from pyfock import Embedding_Helper_cupy as EHG                            # noqa: E402
from pyfock.XC import kinetic                                              # noqa: E402
from pyfock.XC.kinetic_cuda import kedf_compute_cupy                       # noqa: E402
from pyfock.Integrals import eval_xc_emb as emb                            # noqa: E402
from pyfock.Integrals import eval_xc_emb_cupy as embg                      # noqa: E402
from pyfock.Integrals import eval_xc_whole_cupy as wholeg                  # noqa: E402
from pyfock.Integrals.eval_xc_3 import build_xc_plan                       # noqa: E402
from pyfock.Integrals.eval_xc_whole import add_whole_system_xc             # noqa: E402

WATER = [["O", 0.0, 0.0, 0.117], ["H", 0.0, 0.757, -0.467], ["H", 0.0, -0.757, -0.467]]
TWO_WATERS = list(WATER) + [[s, x + 2.9, y + 0.3, z - 0.2] for s, x, y, z in WATER]
THREE_WATERS = TWO_WATERS + [[s, x - 0.4, y + 3.0, z + 0.5] for s, x, y, z in WATER]
METHANE = [["C", 0.0, 0.0, 0.0], ["H", 0.629, 0.629, 0.629], ["H", -0.629, -0.629, 0.629],
           ["H", -0.629, 0.629, -0.629], ["H", 0.629, -0.629, -0.629]]
WATER_METHANE = THREE_WATERS + [[s, x + 1.5, y - 3.2, z + 0.3] for s, x, y, z in METHANE]


def _system(atoms, basis_name="def2-SVP"):
    mol = Mol(atoms=atoms)
    return mol, Basis(mol, {"all": Basis.load(mol=mol, basis_name=basis_name)})


def _quiet(call):
    with contextlib.redirect_stdout(io.StringIO()):
        return call()


# ---------------------------------------------------------------------------------------------------
# Kinetic-energy functionals
# ---------------------------------------------------------------------------------------------------
def test_kinetic_functionals_on_the_gpu_match_the_cpu():
    rng = np.random.default_rng(1)
    rho = 10.0 ** rng.uniform(-16, 2, 20000)
    rho[:20] = 0.0
    sigma = rho ** (8.0 / 3.0) * 10.0 ** rng.uniform(-6, 3, rho.size)
    sigma[20:40] = 0.0
    for fid in sorted(kinetic.KEDF_IDS):
        ref = kinetic.kedf_compute(fid, rho, sigma)
        got = [cp.asnumpy(x) for x in kedf_compute_cupy(fid, cp.asarray(rho), cp.asarray(sigma))]
        for a, b in zip(got, ref):
            scale = np.maximum(np.abs(b), 1e-300)
            # 1e-9 relative: where a derivative is a difference of nearly equal terms the last digits differ
            assert np.all((np.abs(a - b) <= 1e-9 * scale) | (np.abs(a - b) < 1e-280)), kinetic.get_kedf_name(fid)


# ---------------------------------------------------------------------------------------------------
# Grid terms
# ---------------------------------------------------------------------------------------------------
def _subsystem_setup(atoms, level=2):
    mol, basis = _system(atoms)
    subs = EH.detect_subsystems(mol)
    atom_sub = np.repeat(np.arange(len(subs)), [len(a) for a in subs])
    sh_sub = atom_sub[np.asarray(basis.bfs_atoms)][np.asarray(basis.shell_bfs_offset)]
    grids = _quiet(lambda: Grids(mol, level=level, ncores=2, sort=False))
    plan = build_xc_plan(basis, np.ascontiguousarray(grids.coords), np.ascontiguousarray(grids.weights), ncores=2)
    sgc = emb.SubsystemGrid(plan, sh_sub)
    D0 = EH.atomic_guess(mol, basis)
    rng = np.random.default_rng(7)
    blocks = []
    for I in range(sgc.nsub):
        a, b = sgc.sub_bf0[I], sgc.sub_bf0[I] + sgc.sub_n[I]
        B = D0[a:b, a:b] + 0.01 * rng.standard_normal((b - a, b - a))
        blocks.append(0.5 * (B + B.T))
    return mol, basis, plan, sh_sub, sgc, sgc.pack(blocks)


@pytest.mark.parametrize("xc,kedf,xc_nadd,rho_xc", [
    ("LDA", "TF", None, None), ("PBE", "LC94", None, None), ("PBE", None, None, None),
    ("TPSS", "LC94", None, None), ("TPSS", "LC94", None, 1e-6), ("BLYP", "APBEK", "PBE", None),
    ("PBE0", "LC94", None, None)])
def test_subsystem_grid_terms_match_the_cpu(xc, kedf, xc_nadd, rho_xc):
    _mol, _basis, plan, sh_sub, sgc, Df = _subsystem_setup(WATER_METHANE)
    funcs = emb.EmbeddingFunctionals(xc, xc_nadd, kedf, hybrid=True)
    en_c, V_c = emb.eval_subsystems(sgc, Df, funcs, ncores=2, rho_sub=1e-10, rho_xc=rho_xc)
    sgg = embg.SubsystemGridGPU(plan, sh_sub)
    en_g, V_g = embg.eval_subsystems_cupy(sgg, Df, funcs, rho_sub=1e-10, rho_xc=rho_xc)
    for key in en_c:
        if key == 'subsystems':
            assert np.allclose(en_g[key], en_c[key], rtol=0, atol=1e-10)
        else:
            assert abs(en_g[key] - en_c[key]) < 1e-10, key
    # meta-GGAs: the CuPy functionals against their Numba transcriptions
    assert np.abs(cp.asnumpy(V_g) - V_c).max() < (1e-10 if xc == 'TPSS' else 1e-13)


def test_subsystem_grid_terms_in_many_small_chunks_and_single_precision():
    _mol, _basis, plan, sh_sub, sgc, Df = _subsystem_setup(THREE_WATERS)
    funcs = emb.EmbeddingFunctionals('PBE', None, 'LC94')
    en_c, V_c = emb.eval_subsystems(sgc, Df, funcs, ncores=2, rho_sub=1e-10)
    small = embg.SubsystemGridGPU(plan, sh_sub)
    small.gp.max_leaves_per_batch = 4             # chunks of at most four leaves
    assert len(small.chunks(4, 8, fam=2)) > 20
    en_s, V_s = embg.eval_subsystems_cupy(small, Df, funcs, rho_sub=1e-10)
    assert abs(en_s['Exc'] - en_c['Exc']) < 1e-10 and abs(en_s['T_nadd'] - en_c['T_nadd']) < 1e-10
    assert np.abs(cp.asnumpy(V_s) - V_c).max() < 1e-13
    small.gp.max_leaves_per_batch = 65535
    sgg = embg.SubsystemGridGPU(plan, sh_sub)
    en_f, V_f = embg.eval_subsystems_cupy(sgg, Df, funcs, rho_sub=1e-10, precision=cp.float32)
    assert abs(en_f['Exc'] - en_c['Exc']) < 1e-4
    assert np.abs(cp.asnumpy(V_f) - V_c).max() < 1e-4
    rho_c = emb.subsystem_density(emb.SubsystemGrid(plan, sh_sub, potential=False), Df, 2)
    rho_g = cp.asnumpy(embg.subsystem_density_cupy(sgg, Df))
    assert np.abs(rho_g - rho_c).max() < 1e-12 * max(1.0, np.abs(rho_c).max())


def test_subsystem_grid_terms_are_repeated_with_smaller_chunks_when_out_of_device_memory(monkeypatch):
    _mol, _basis, plan, sh_sub, _sgc, Df = _subsystem_setup(THREE_WATERS)
    funcs = emb.EmbeddingFunctionals('PBE', None, 'LC94')
    en_r, V_r = embg.eval_subsystems_cupy(embg.SubsystemGridGPU(plan, sh_sub), Df, funcs, rho_sub=1e-10)
    sgg = embg.SubsystemGridGPU(plan, sh_sub)
    nchunks = len(sgg.chunks(4, 8, fam=2))
    limit = max(sgg._chunk_bytes.values()) // 3            # work arrays that "fit": two halvings are needed
    calls = []
    original = embg._eval_ao_fm

    def failing(gp, ch, dtype, nd, out, nb_stream):
        calls.append(out.nbytes)
        if len(calls) == 2 or max(sgg._chunk_bytes.values()) > limit:        # also in the middle of a pass
            raise cp.cuda.memory.OutOfMemoryError(out.nbytes, 0)
        return original(gp, ch, dtype, nd, out, nb_stream)

    monkeypatch.setattr(embg, '_eval_ao_fm', failing)
    monkeypatch.setattr(embg, 'MIN_BATCH_BYTES', 1024)
    en_g, V_g = embg.eval_subsystems_cupy(sgg, Df, funcs, rho_sub=1e-10)
    assert sgg.oom_retries >= 2 and len(sgg.chunks(4, 8, fam=2)) > nchunks
    assert abs(en_g['Exc'] - en_r['Exc']) < 1e-11 and abs(en_g['T_nadd'] - en_r['T_nadd']) < 1e-11
    assert float(cp.abs(V_g - V_r).max()) < 1e-13
    # without smaller chunks to go to, the error is passed on
    monkeypatch.setattr(embg, '_eval_ao_fm', lambda *args: (_ for _ in ()).throw(cp.cuda.memory.OutOfMemoryError(1, 0)))
    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
        embg.eval_subsystems_cupy(sgg, Df, funcs, rho_sub=1e-10)


@pytest.mark.parametrize("xc,kedf", [("LDA", "TF"), ("PBE", "LC94"), ("TPSS", "LC94")])
def test_whole_system_grid_terms_match_the_cpu(xc, kedf):
    # the exchange-correlation matrix of the Harris step
    _mol, basis, plan, sh_sub, sgc, Df = _subsystem_setup(WATER_METHANE)
    funcs = emb.EmbeddingFunctionals(xc, None, kedf)
    F_c = np.zeros((basis.bfs_nao, basis.bfs_nao))
    nelec_c, exc_c = add_whole_system_xc(sgc, Df, funcs, F_c, ncores=2)
    F_g = cp.zeros(F_c.shape)
    nelec_g, exc_g = wholeg.add_whole_system_xc_cupy(embg.SubsystemGridGPU(plan, sh_sub), Df, funcs, F_g)
    assert abs(nelec_g - nelec_c) < 1e-10 and abs(exc_g - exc_c) < 1e-10
    assert np.abs(np.tril(cp.asnumpy(F_g) - F_c)).max() < 1e-9


def test_whole_system_grid_terms_go_on_with_smaller_chunks_when_out_of_device_memory(monkeypatch):
    _mol, basis, plan, sh_sub, _sgc, Df = _subsystem_setup(THREE_WATERS)
    funcs = emb.EmbeddingFunctionals('PBE', None, 'LC94')
    monkeypatch.setattr(embg, 'MIN_BATCH_BYTES', 1024)
    monkeypatch.setattr(wholeg, 'MIN_BATCH_BYTES', 1024)
    shape = (basis.bfs_nao, basis.bfs_nao)

    def grid():
        sg = embg.SubsystemGridGPU(plan, sh_sub)
        sg.gp.max_leaves_per_batch = 64
        return sg

    F_r = cp.zeros(shape)
    nelec_r, exc_r = wholeg.add_whole_system_xc_cupy(grid(), Df, funcs, F_r)
    sg = grid()
    cap = sg.max_batch_bytes
    assert len(sg.chunks(4, 8, pairs=False, fam=2, whole=True)) > 3
    leaves = []
    original = wholeg._eval_ao_fm

    def failing(gp, ch, *args):
        leaves.append(ch.count)
        if len(leaves) in (3, 5):                          # after two complete chunks and once more after a third one
            raise cp.cuda.memory.OutOfMemoryError(1, 0)
        return original(gp, ch, *args)

    monkeypatch.setattr(wholeg, '_eval_ao_fm', failing)
    F_g = cp.zeros(shape)
    nelec_g, exc_g = wholeg.add_whole_system_xc_cupy(sg, Df, funcs, F_g)
    assert sum(leaves) - leaves[2] - leaves[4] == np.count_nonzero((np.asarray(plan.leaf_nbf) > 0) & (sg.leaf_k > 0))
    assert sg.max_batch_bytes == cap
    assert abs(nelec_g - nelec_r) < 1e-11 and abs(exc_g - exc_r) < 1e-11
    assert float(cp.abs(cp.tril(F_g - F_r)).max()) < 1e-12
    monkeypatch.setattr(wholeg, '_eval_ao_fm', lambda *args: (_ for _ in ()).throw(cp.cuda.memory.OutOfMemoryError(1, 0)))
    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
        wholeg.add_whole_system_xc_cupy(sg, Df, funcs, F_g)


@pytest.mark.parametrize("xc,kedf,pot_sub", [("PBE", "LC94", True), ("PBE", "LC94", False), ("TPSS", "LC94", True),
                                             ("LDA", "TF", True), ("BLYP", "APBEK", True)])
def test_embedded_grid_terms_match_the_cpu(xc, kedf, pot_sub):
    mol, basis = _system(TWO_WATERS)
    grids = _quiet(lambda: Grids(mol, level=2, ncores=2, sort=False))
    plan = build_xc_plan(basis, np.ascontiguousarray(grids.coords), np.ascontiguousarray(grids.weights), ncores=2)
    xc_nadd = 'PBE' if xc == 'BLYP' else None
    funcs = emb.EmbeddingFunctionals(xc, xc_nadd, kedf)
    D0 = EH.atomic_guess(mol, basis)
    bf_atoms = np.asarray(basis.bfs_atoms)
    mA = bf_atoms < 3
    DA = np.where(mA[:, None] & mA[None, :], D0, 0.0)
    DB = np.where(~mA[:, None] & ~mA[None, :], D0, 0.0)
    rB, gB = emb.density_on_grid(plan, DB, funcs.nd, 2)
    bg_c = emb.make_background(funcs, rB, gB, plan.weights, 2)
    en_c, V_c = emb.eval_embedded(plan, DA, funcs, bg_c, ncores=2, pot_sub=pot_sub, decompose=True)
    rBg, gBg = embg.density_on_grid_cupy(plan, DB, funcs.nd)
    assert np.abs(cp.asnumpy(rBg) - rB).max() < 1e-12
    bg_g = embg.make_background_cupy(funcs, rBg, gBg, plan.weights)
    assert abs(bg_g.Exc - bg_c.Exc) < 1e-10 and abs(bg_g.T - bg_c.T) < 1e-10
    en_g, V_g = embg.eval_embedded_cupy(plan, DA, funcs, bg_g, pot_sub=pot_sub, decompose=True)
    for key in en_c:
        assert abs(en_g[key] - en_c[key]) < 1e-10, key
    # the non-additive potential is a difference of nearly equal potentials (largest element ~50)
    assert np.abs(cp.asnumpy(V_g) - V_c).max() < (1e-10 if xc == 'TPSS' else 1e-11)


# ---------------------------------------------------------------------------------------------------
# Complete calculations
# ---------------------------------------------------------------------------------------------------
def _sdft(mol, basis, use_gpu, **options):
    settings = dict(xc='PBE', kedf='LC94', ncores=2, conv_crit=1e-9, gridsLevel=1)
    attributes = {}
    for key in ('isDF', 'sao', 'harris_step', 'harris_direct', 'ao_cutoff', 'rho_cutoff_xc'):
        if key in options:
            attributes[key] = options.pop(key)
    settings.update(options)
    sd = sDFT(mol, basis, use_gpu=use_gpu, **settings)
    for key, value in attributes.items():
        setattr(sd, key, value)
    _quiet(sd.scf)
    return sd


@pytest.mark.parametrize("options", [
    dict(),
    dict(xc='LDA', kedf='TF'),
    dict(xc='TPSS'),
    dict(xc='BP86', xc_nadd='PBE', kedf='TW02'),
    dict(isDF=False),
    dict(sao=True),
    dict(xc='PBE0'),
    dict(harris_step=True),
    dict(harris_step=True, harris_direct=False),
    dict(harris_step=True, sao=True),
    dict(harris_step=True, xc='LDA', kedf='TF'),
    dict(harris_step=True, xc='TPSS'),
    dict(harris_step=True, xc='PBE0'),
    dict(harris_step=True, ao_cutoff=1e-6),
    dict(basis_expansion='supermolecular'),
    dict(basis_expansion='supermolecular', isDF=False, xc='LDA', kedf='TF'),
    dict(basis_expansion='supermolecular', sao=True, harris_step=True),
], ids=['PBE', 'LDA-TF', 'TPSS', 'BP86-nadd', '4c', 'sao', 'PBE0', 'harris', 'harris-anew', 'harris-sao',
        'harris-LDA', 'harris-TPSS', 'harris-PBE0', 'harris-ao-cutoff', 'super', 'super-4c', 'super-sao-harris'])
def test_sdft_on_the_gpu_matches_the_cpu(options):
    atoms = TWO_WATERS if options.get('basis_expansion') == 'supermolecular' else WATER_METHANE
    mol, basis = _system(atoms)
    cpu = _sdft(mol, basis, False, **dict(options))
    gpu = _sdft(mol, basis, True, **dict(options))
    assert gpu.converged and gpu.niter == cpu.niter
    assert abs(gpu.Total_energy - cpu.Total_energy) < 1e-9
    assert np.allclose(gpu.scf_energies, cpu.scf_energies, rtol=0, atol=1e-9)
    for key, value in cpu.energies.items():
        if np.ndim(value) == 0:
            assert abs(gpu.energies[key] - value) < 1e-8, key
    for Dg, Dc in zip(gpu.dmats, cpu.dmats):
        assert np.abs(Dg - Dc).max() < 1e-7
    if options.get('harris_step'):
        assert abs(gpu.Harris_energy - cpu.Harris_energy) < 1e-9
    assert np.allclose(gpu.total_density_matrix(), cpu.total_density_matrix(), rtol=0, atol=1e-7)


def test_harris_step_with_an_effective_core_potential():
    atoms = [["I", 0.0, 0.0, 0.0],
             ["H", 0.0, 0.0, 1.609],
             ["O", 0.3, 0.2, 4.117],
             ["H", 0.3, 0.957, 3.533],
             ["H", 0.3, -0.557, 3.533]]
    mol, basis = _system(atoms)
    assert basis.has_ecp
    cpu = _sdft(mol, basis, False, harris_step=True)
    gpu = _sdft(mol, basis, True, harris_step=True)
    assert abs(gpu.Total_energy - cpu.Total_energy) < 1e-9
    assert abs(gpu.Harris_energy - cpu.Harris_energy) < 1e-9
    assert abs(gpu.harris['gap'] - cpu.harris['gap']) < 1e-6


@pytest.mark.parametrize("sao, short_of_memory", [(False, False), (True, False), (True, True)],
                         ids=['cao', 'sao', 'sao-few-factors'])
def test_occupied_eigenvalue_sum_without_a_diagonalization(sao, short_of_memory, monkeypatch):
    # the iterative solver, which small systems do not use by default, against the diagonalization
    from pyfock import Harris_Helper_cupy as HHG
    if short_of_memory:
        monkeypatch.setattr(HHG, '_free_memory', lambda: 0)
    mol, basis = _system(WATER_METHANE)
    dense = _sdft(mol, basis, True, harris_step=True, sao=sao)
    solver = HHG.occupied_eigenvalue_sum_cupy
    monkeypatch.setattr(HHG, 'occupied_eigenvalue_sum_cupy', lambda *a, **k: solver(*a, direct_below=0, **k))
    iterative = _sdft(mol, basis, True, harris_step=True, sao=sao)
    assert dense.harris['info']['solver'] == 'cuSOLVER'
    info = iterative.harris['info']
    assert info['solver'] == 'occupied space'
    # without memory for all factors some of them are computed again in every iteration
    assert (info['factorizations'] > info['groups']) == short_of_memory
    assert abs(iterative.Harris_energy - dense.Harris_energy) < 1e-8
    assert abs(iterative.harris['gap'] - dense.harris['gap']) < 1e-6


def test_harris_step_without_a_gap_and_without_memory_says_why(monkeypatch):
    # the solver stops when the gap closes; a large matrix may then not fit on the device for a diagonalization
    from pyfock import Harris_Helper_cupy as HHG

    def no_gap(*args, **kwargs):
        raise HHG._NotApplicable('an unoccupied level lies below the occupied ones')

    def no_memory(*args, **kwargs):
        raise cp.cuda.memory.OutOfMemoryError(1, 1)
    solver = HHG.occupied_eigenvalue_sum_cupy
    monkeypatch.setattr(HHG, 'occupied_eigenvalue_sum_cupy', lambda *a, **k: solver(*a, direct_below=0, **k))
    monkeypatch.setattr(HHG, '_relax', no_gap)
    monkeypatch.setattr(HHG, '_diagonalize', no_memory)
    mol, basis = _system(WATER_METHANE)
    with pytest.raises(MemoryError, match='an unoccupied level lies below the occupied ones'):
        _sdft(mol, basis, True, harris_step=True)


def test_sdft_in_spherical_functions_with_the_metric_on_the_device(monkeypatch):
    # the default of GPUs with fast double precision (A100): the metric computed and projected on the device
    monkeypatch.setattr(EHG, 'double_precision_is_fast', lambda: True)
    mol, basis = _system(WATER_METHANE)
    cpu = _sdft(mol, basis, False, sao=True)
    gpu = sDFT(mol, basis, use_gpu=True, xc='PBE', kedf='LC94', ncores=2, conv_crit=1e-9, gridsLevel=1)
    gpu.sao = True
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        gpu.scf()
    assert 'device, Rys quadrature' in out.getvalue()
    assert gpu.converged and gpu.niter == cpu.niter
    assert abs(gpu.Total_energy - cpu.Total_energy) < 1e-9


def _fde(mol, basis, active, use_gpu, **options):
    settings = dict(xc='PBE', kedf='LC94', ncores=2, conv_crit=1e-9, gridsLevel=1)
    attributes = {}
    for key in ('isDF', 'sao', 'fat_cycles', 'harris_step', 'embedding_potential_file', 'save_embedding_potential'):
        if key in options:
            attributes[key] = options.pop(key)
    settings.update(options)
    fde = FDE(mol, basis, active, use_gpu=use_gpu, **settings)
    fde.save_embedding_potential = False
    for key, value in attributes.items():
        setattr(fde, key, value)
    _quiet(fde.scf)
    return fde


def test_calculations_on_a_stream_left_by_another_one():
    """sDFT and FDE with the Harris step give the same energies when a non-blocking stream is current at the start."""
    mol, basis = _system(THREE_WATERS)

    def energies():
        sdft = _sdft(mol, basis, True, harris_step=True)
        fde = _fde(mol, basis, [0, 1, 2], True, fat_cycles=1, harris_step=True)
        return [sdft.Total_energy, sdft.Harris_energy, fde.Total_energy, fde.Harris_energy]
    ref = energies()
    before = cp.cuda.get_current_stream()
    stream = cp.cuda.Stream(non_blocking=True)
    stream.use()
    try:
        E = energies()
        assert cp.cuda.get_current_stream() == stream
    finally:
        before.use()
    np.testing.assert_allclose(E, ref, atol=1e-9, rtol=0)


@pytest.mark.parametrize("options", [
    dict(),
    dict(fat_cycles=3),
    dict(fat_cycles=2, isDF=False, xc='LDA', kedf='TF'),
    dict(fat_cycles=2, basis_expansion='supermolecular'),
    dict(fat_cycles=1, xc='TPSS'),
    dict(fat_cycles=1, xc='PBE0', xc_env='PBE'),
    dict(fat_cycles=1, sao=True),
    dict(fat_cycles=2, harris_step=True),
], ids=['frozen', 'fat', '4c-LDA-TF', 'super', 'TPSS', 'PBE0-PBE', 'sao', 'harris'])
def test_fde_on_the_gpu_matches_the_cpu(options, tmp_path):
    mol, basis = _system(THREE_WATERS)
    files = {}
    runs = {}
    for use_gpu in (False, True):
        name = str(tmp_path / ('embdpot_gpu' if use_gpu else 'embdpot_cpu'))
        runs[use_gpu] = _fde(mol, basis, range(3), use_gpu, save_embedding_potential=True,
                             embedding_potential_file=name, **dict(options))
        files[use_gpu] = (dict(np.load(name + '.npz')), np.loadtxt(name, skiprows=2))
    cpu, gpu = runs[False], runs[True]
    assert abs(gpu.Total_energy - cpu.Total_energy) < 1e-9
    assert len(gpu.fat_energies) == len(cpu.fat_energies)
    assert np.allclose(gpu.fat_energies, cpu.fat_energies, rtol=0, atol=1e-9)
    assert gpu._A.niter == cpu._A.niter and gpu._B.niter == cpu._B.niter
    for key, value in cpu.energies.items():
        if np.ndim(value) == 0:
            assert abs(gpu.energies[key] - value) < 1e-8, key
    assert isinstance(gpu.embedding_potential, np.ndarray)
    assert np.abs(gpu.embedding_potential - cpu.embedding_potential).max() < 1e-9
    for key in ('nuclear', 'coulomb', 'nonadditive'):
        assert np.abs(gpu.embedding_potential_parts[key] - cpu.embedding_potential_parts[key]).max() < 1e-9
    npz_c, txt_c = files[False]
    npz_g, txt_g = files[True]
    assert set(npz_c) == set(npz_g)
    for key in npz_c:
        assert np.allclose(np.asarray(npz_g[key], dtype=float), np.asarray(npz_c[key], dtype=float), rtol=0, atol=1e-9), key
    assert np.abs(txt_g - txt_c).max() < 1e-9
    if options.get('harris_step'):
        assert abs(gpu.Harris_energy - cpu.Harris_energy) < 1e-9
