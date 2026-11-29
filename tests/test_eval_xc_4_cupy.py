"""
Hardware tests of the GPU exchange-correlation algorithm 4 (:mod:`pyfock.Integrals.eval_xc_4_cupy`,
:mod:`pyfock.Integrals.eval_xc_grad_4_cupy`).

The CPU algorithm 3, which works on the same plan (leaves, shell lists, per-point cutoffs), is the oracle:

* energies and potential matrices for LDA, GGA, a global hybrid and meta-GGAs, in double precision to the
  last digits (the functionals are the CuPy implementations, the CPU ones are Numba transcriptions of them),
  in single precision to the accuracy of single precision;
* the same numbers with the work cut into many small batches;
* the previous GPU algorithm (``eval_xc_3_cupy``, fixed batches without per-point cutoff) to ~1e-8;
* the nuclear-gradient contribution with and without the grid response;
* complete SCF runs and forces through ``DFT``/``DFT_Grad``, where algorithm 4 is the GPU default;
* the device AO cache (``save_ao_values``) against the evaluation without it.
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

from pyfock import Basis, Grids, Mol, XC, Integrals                     # noqa: E402
from pyfock.Integrals import eval_xc_3_module as m3                       # noqa: E402
from pyfock.Integrals import eval_xc_4_cupy_module as m4                  # noqa: E402
from pyfock.Integrals import bf_val_helpers as bfh                        # noqa: E402

WATER = [["O", 0.0, 0.0, 0.117], ["H", 0.0, 0.757, -0.467], ["H", 0.0, -0.757, -0.467]]
TWO_WATERS = list(WATER) + [[s, x + 2.9, y + 0.3, z - 0.2] for s, x, y, z in WATER]

FUNCTIONALS = ["LDA", "PBE", "BLYP", "B3LYP", "TPSS", "R2SCAN"]
# r2SCAN differentiates its own energy expression by finite differences, in a different order on the CPU
# (point-wise Numba) and on the GPU (CuPy arrays): its potential agrees to ~1e-9 instead of ~1e-13.
V_TOL = {"R2SCAN": 5e-9, "TPSS": 1e-10}


def _system(atoms=TWO_WATERS, basis_name="def2-SVP"):
    mol = Mol(atoms=atoms)
    return mol, Basis(mol, {"all": Basis.load(mol=mol, basis_name=basis_name)})


def _dmat(basis, seed=3):
    rng = np.random.default_rng(seed)
    n = basis.bfs_nao
    c = rng.normal(size=(n, max(2, n // 6)))
    return 0.2 * c @ c.T


@pytest.fixture(scope="module")
def grid_system():
    mol, basis = _system()
    grids = Grids(mol, level=2, ncores=2, verbose=False)
    coords, weights = np.asarray(grids.coords), np.asarray(grids.weights)
    plan = m3.build_xc_plan(basis, coords, weights, ncores=2)
    return mol, basis, grids, plan


def _gpu(basis, dmat, grids, plan, funcid, **kwargs):
    return Integrals.eval_xc_4_cupy(basis, cp.asarray(dmat), cp.asarray(grids.weights), cp.asarray(grids.coords),
                                    funcid, plan=plan, print_nelec=False, **kwargs)


@pytest.mark.parametrize("funcname", FUNCTIONALS)
def test_energy_and_potential_match_cpu_algorithm_3(grid_system, funcname):
    mol, basis, grids, plan = grid_system
    dmat = _dmat(basis)
    funcid = XC.resolve_functional(funcname)
    e3, v3 = Integrals.eval_xc_3(basis, dmat, grids.weights, grids.coords, funcid, ncores=2, plan=plan,
                                 print_nelec=False)
    e4, v4 = _gpu(basis, dmat, grids, plan, funcid)
    v4 = cp.asnumpy(v4)
    assert abs(e4 - e3) < 1e-10 * max(1.0, abs(e3))
    assert np.abs(v4 - v3).max() < V_TOL.get(funcname, 1e-12) * max(1.0, np.abs(v3).max())
    assert np.array_equal(v4, v4.T)
    # single precision (the early SCF iterations with dynamic precision)
    e4s, v4s = _gpu(basis, dmat, grids, plan, funcid, precision=cp.float32)
    assert abs(e4s - e3) < 2e-7 * abs(e3)
    assert np.abs(cp.asnumpy(v4s) - v3).max() < 1e-5 * max(1.0, np.abs(v3).max())


@pytest.mark.parametrize("funcname", ["PBE", "TPSS"])
def test_many_small_batches_give_the_same_numbers(grid_system, funcname):
    mol, basis, grids, plan = grid_system
    dmat = _dmat(basis)
    funcid = XC.resolve_functional(funcname)
    e_a, v_a = _gpu(basis, dmat, grids, plan, funcid)
    plan_b = m3.build_xc_plan(basis, np.asarray(grids.coords), np.asarray(grids.weights), ncores=2)
    data = m4.gpu_plan_data(plan_b)
    data.max_leaves_per_batch = 7
    data._batches.clear()
    e_b, v_b = _gpu(basis, dmat, grids, plan_b, funcid)
    fam = XC.xc_semilocal_family(funcid)
    key = m4._energy_key(fam, np.float64)
    assert len(data._batches[key]) > 2 * len(m4.gpu_plan_data(plan)._batches[key])
    assert abs(e_b - e_a) < 1e-11 * abs(e_a)
    assert float(cp.abs(v_b - v_a).max()) < 1e-13 * max(1.0, float(cp.abs(v_a).max()))


@pytest.mark.parametrize("funcname", ["LDA", "PBE", "B3LYP"])
def test_matches_previous_gpu_algorithm(grid_system, funcname):
    """Algorithm 3 on the GPU evaluates every listed function at every point of its batch (no per-point
    cutoff); the two agree to the size of the tails beyond the cutoff radius."""
    mol, basis, grids, plan = grid_system
    dmat = _dmat(basis)
    funcid = XC.resolve_functional(funcname)
    coords = cp.asarray(grids.coords)
    weights = cp.asarray(grids.weights)
    blocksize = 2048
    ngrids = coords.shape[0]
    nblocks = ngrids // blocksize
    stream = cp.cuda.Stream(non_blocking=True)
    lni, cni = bfh.nonzero_ao_indices_cupy(basis, coords, blocksize, nblocks, ngrids, stream)
    e3, v3 = Integrals.eval_xc_3_cupy(basis, cp.asarray(dmat), weights, coords, funcid, blocksize=blocksize,
                                      list_nonzero_indices=lni, count_nonzero_indices=cni, use_libxc=False,
                                      threads_per_block=(16, 16), type=cp.float64, streams=[stream],
                                      nb_streams=[cuda.external_stream(stream.ptr)])
    e4, v4 = _gpu(basis, dmat, grids, plan, funcid)
    assert abs(float(e3) - e4) < 1e-8 * max(1.0, abs(e4))
    assert float(cp.abs(cp.asarray(v3) - v4).max()) < 1e-8 * max(1.0, float(cp.abs(v4).max()))


@pytest.mark.parametrize("funcname,response", [("LDA", False), ("LDA", True), ("PBE", False), ("PBE", True),
                                               ("B3LYP", False), ("TPSS", True), ("R2SCAN", False), ("R2SCAN", True)])
def test_gradient_matches_cpu_algorithm_3(grid_system, funcname, response):
    mol, basis, grids, plan = grid_system
    dmat = _dmat(basis)
    funcid = XC.resolve_functional(funcname)
    r3 = Integrals.eval_xc_grad_3(basis, dmat, grids.weights, grids.coords, funcid=funcid, ncores=2, grids=grids,
                                  grid_response=response, plan=plan)
    r4 = Integrals.eval_xc_grad_4_cupy(basis, dmat, grids.weights, grids.coords, funcid=funcid, grids=grids,
                                       grid_response=response, plan=plan)
    # the meta-GGAs differ by their functional derivatives (see V_TOL): r2SCAN's finite differences come out
    # ~1e-8 apart between the point-wise CPU and the array GPU implementations (9.9e-9 for the grid-response
    # term here on an i9, more with a Broadwell CPU as the reference)
    tol = {"R2SCAN": 5e-8, "TPSS": 1e-9}.get(funcname, 1e-11)
    if response:
        d3, a3 = r3
        d4, a4 = r4
        assert a4.shape == a3.shape
        assert np.abs(a4 - a3).max() < tol * max(1.0, np.abs(a3).max())
    else:
        d3, d4 = r3, r4
    assert d4.shape == (3, basis.bfs_nao)
    assert np.abs(d4 - d3).max() < tol * max(1.0, np.abs(d3).max())


def _scf(xc, use_gpu, sao=False, algo=None, dynamic_precision=True, save_ao_values=False):
    from pyfock import DFT, DFT_Grad
    mol, basis = _system(atoms=TWO_WATERS)
    dft = DFT(mol, basis, xc=xc, use_gpu=use_gpu, ncores=2)
    dft.conv_crit = 1e-9
    dft.max_itr = 40
    dft.gridsLevel = 2
    dft.sao = sao
    dft.save_ao_values = save_ao_values
    if algo is not None:
        dft.XC_algo = algo
    if use_gpu:
        dft.dynamic_precision = dynamic_precision
    with contextlib.redirect_stdout(io.StringIO()):
        energy, _ = dft.scf()
        gradient = np.asarray(DFT_Grad(dft).calculate()['gradient'])
    return float(energy), gradient, dft


@pytest.mark.parametrize("xc,sao", [("PBE", False), ("PBE", True), ("LDA", False), ("B3LYP", True),
                                    ("TPSS", False)])
def test_scf_and_forces_through_dft_objects(xc, sao):
    """Algorithm 4 is the GPU default; with dynamic precision (single precision in the early iterations) its SCF
    converges to the energy and forces of the CPU algorithm 3."""
    e_cpu, g_cpu, dft_cpu = _scf(xc, False, sao)
    e_gpu, g_gpu, dft_gpu = _scf(xc, True, sao)
    assert dft_cpu.XC_algo == 3 and dft_gpu.XC_algo == 4
    assert dft_gpu.xc_plan is not None
    assert abs(e_gpu - e_cpu) < 1e-8
    assert np.abs(g_gpu - g_cpu).max() < 1e-6


def test_cpu_request_for_algorithm_4_runs_algorithm_3():
    e_cpu, g_cpu, dft_cpu = _scf("PBE", False)
    e_4, g_4, dft_4 = _scf("PBE", False, algo=4)
    assert dft_4.XC_algo == 3
    assert e_4 == e_cpu


def test_gpu_gradient_defaults_to_algorithm_4(monkeypatch):
    """DFT_Grad on the GPU uses algorithm 4 also when the DFT object records no algorithm (a density matrix set
    by hand) and when the SCF ran on the CPU with algorithm 3 (its counterpart), not the older GPU gradient."""
    from pyfock import DFT_Grad
    calls = []
    original = Integrals.eval_xc_grad_4_cupy

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(Integrals, 'eval_xc_grad_4_cupy', counted)
    _e_gpu, g_gpu, dft_gpu = _scf("PBE", True)
    dft_gpu.XC_algo = None
    calls.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        g_none = np.asarray(DFT_Grad(dft_gpu).calculate()['gradient'])
    assert calls
    assert np.abs(g_none - g_gpu).max() < 1e-12

    _e_cpu, g_cpu, dft_cpu = _scf("PBE", False)
    calls.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        g_mixed = np.asarray(DFT_Grad(dft_cpu, use_gpu=True).calculate()['gradient'])
    assert calls
    assert np.abs(g_mixed - g_cpu).max() < 1e-8


@pytest.mark.parametrize("funcname", ["LDA", "PBE", "TPSS"])
def test_shell_warp_and_point_function_ao_kernels_agree(grid_system, monkeypatch, funcname):
    """The shell-warp AO kernel (the radial part once per shell and point, ``SHELL_AO``) and the AO kernel (one
    thread per point and function, used where a basis lacks the factorised coefficients) give the same energy
    and potential in both precisions."""
    mol, basis, grids, plan = grid_system
    dmat = _dmat(basis)
    funcid = XC.resolve_functional(funcname)
    assert m4.gpu_plan_data(plan).shell_ao
    out = {}
    for shell in (True, False):
        monkeypatch.setattr(m4, "SHELL_AO", shell)
        out[shell] = [_gpu(basis, dmat, grids, plan, funcid, precision=p) for p in (cp.float64, cp.float32)]
    # rounding of the two evaluation orders (1e-16 per value), amplified by the meta-GGA derivatives (TPSS 1e-13)
    for (e1, v1), (e2, v2), tol_e, tol_v in zip(out[True], out[False], (1e-13, 2e-7), (1e-12, 1e-5)):
        vmax = max(1.0, float(cp.abs(v2).max()))
        assert abs(e1 - e2) < tol_e * abs(e2)
        assert float(cp.abs(v1 - v2).max()) < tol_v * vmax


def _fresh_plan(grids, basis):
    """A plan of its own (with its own device data), so that an AO cache stays within one test."""
    return m3.build_xc_plan(basis, np.asarray(grids.coords), np.asarray(grids.weights), ncores=2)


@pytest.mark.parametrize("funcname", ["LDA", "PBE", "TPSS"])
def test_ao_cache_gives_the_same_numbers(grid_system, funcname):
    """``ao_cache=True`` (``DFT.save_ao_values``): the first call stores the basis functions on the device, the
    next ones read them in both passes. Pass 1 uses the very same values, so the energy is unchanged; pass 2
    takes them from the cache instead of evaluating them again. Single precision first, then double, as in an
    SCF with dynamic precision: the double-precision cache replaces the single-precision one."""
    mol, basis, grids, _ = grid_system
    plan = _fresh_plan(grids, basis)
    dmat = _dmat(basis)
    funcid = XC.resolve_functional(funcname)
    nd = 1 if XC.xc_semilocal_family(funcid) == 1 else 4
    data = m4.gpu_plan_data(plan)
    reference = {np.dtype(p): _gpu(basis, dmat, grids, plan, funcid, precision=p) for p in (cp.float32, cp.float64)}
    assert data.ao_cache is None
    for precision, v_tol in ((cp.float32, 1e-6), (cp.float64, 1e-13)):
        e_ref, v_ref = reference[np.dtype(precision)]
        vmax = max(1.0, float(cp.abs(v_ref).max()))
        e_store, v_store = _gpu(basis, dmat, grids, plan, funcid, precision=precision, ao_cache=True)
        cache = data.ao_cache
        assert cache is not None and cache['dtype'] == np.dtype(precision) and cache['nd'] == nd
        e_read, v_read = _gpu(basis, dmat, grids, plan, funcid, precision=precision, ao_cache=True)
        assert data.ao_cache is cache
        for e, v in ((e_store, v_store), (e_read, v_read)):
            assert abs(e - e_ref) < 1e-14 * abs(e_ref)
            assert float(cp.abs(v - v_ref).max()) < v_tol * vmax
            assert float(cp.abs(v - v.T).max()) == 0.0
    data.release_ao_cache()
    assert data.ao_cache is None


def test_ao_cache_that_does_not_fit_is_not_built(grid_system, monkeypatch, capsys):
    """Without room on the device the basis functions are recomputed (with one note), and a cache of the other
    precision is dropped instead of holding memory for the rest of the SCF."""
    mol, basis, grids, _ = grid_system
    plan = _fresh_plan(grids, basis)
    dmat = _dmat(basis)
    funcid = XC.resolve_functional("PBE")
    data = m4.gpu_plan_data(plan)
    e_ref, v_ref = _gpu(basis, dmat, grids, plan, funcid)
    _gpu(basis, dmat, grids, plan, funcid, precision=cp.float32, ao_cache=True)
    assert data.ao_cache['dtype'] == np.dtype(np.float32)
    capsys.readouterr()
    monkeypatch.setattr(m4.GPUPlanData, "ao_cache_fits", lambda self, key, nd, dtype: False)
    vmax = max(1.0, float(cp.abs(v_ref).max()))
    for _ in range(2):
        e, v = _gpu(basis, dmat, grids, plan, funcid, ao_cache=True)
        assert data.ao_cache is None
        assert abs(e - e_ref) < 1e-14 * abs(e_ref)
        # the same computation; the atomic additions of the potential matrix may differ in the last bit
        assert float(cp.abs(v - v_ref).max()) < 1e-14 * vmax
    assert capsys.readouterr().out.count("does not fit on the device") == 1


def test_scf_with_save_ao_values_on_the_gpu(monkeypatch):
    """``save_ao_values`` on the GPU (algorithm 4): the cache is built in the first single-precision iteration,
    replaced by a double-precision one when the precision switches and released at the end of the SCF; energy and
    forces are those of the SCF without it."""
    released = []
    release = m4.GPUPlanData.release_ao_cache

    def recording_release(self):
        released.append(None if self.ao_cache is None else self.ao_cache['dtype'])
        release(self)

    e_ref, g_ref, dft_ref = _scf("PBE", True)
    monkeypatch.setattr(m4.GPUPlanData, "release_ao_cache", recording_release)
    e, g, dft = _scf("PBE", True, save_ao_values=True)
    assert released == [None, np.dtype(np.float32), np.dtype(np.float64)]
    assert dft.xc_plan._gpu_data.ao_cache is None
    assert abs(e - e_ref) < 1e-9
    assert np.abs(g - g_ref).max() < 1e-7


@pytest.mark.parametrize("fused", [False, True])
def test_fused_density_pass_gives_the_same_numbers(grid_system, monkeypatch, fused):
    """The GGA density pass of the gradient with the AO gradients evaluated inside the reduction
    (``FUSED_DENSITY``) and with them stored and read back give the same gradient; the energy evaluation, which
    keeps them for pass 2, is unaffected by the flag."""
    mol, basis, grids, plan = grid_system
    dmat = _dmat(basis)
    funcid = XC.resolve_functional("PBE")
    monkeypatch.setattr(m4, "FUSED_DENSITY", fused)
    e, v = _gpu(basis, dmat, grids, plan, funcid)
    d = Integrals.eval_xc_grad_4_cupy(basis, dmat, grids.weights, grids.coords, funcid=funcid, plan=plan)
    e3, v3 = Integrals.eval_xc_3(basis, dmat, grids.weights, grids.coords, funcid, ncores=2, plan=plan,
                                 print_nelec=False)
    d3 = Integrals.eval_xc_grad_3(basis, dmat, grids.weights, grids.coords, funcid=funcid, ncores=2, plan=plan)
    assert abs(e - e3) < 1e-10 * abs(e3)
    assert np.abs(cp.asnumpy(v) - v3).max() < 1e-12 * max(1.0, np.abs(v3).max())
    assert np.abs(d - d3).max() < 1e-11 * max(1.0, np.abs(d3).max())
    es, vs = _gpu(basis, dmat, grids, plan, funcid, precision=cp.float32)
    assert abs(es - e3) < 2e-7 * abs(e3)


def test_libxc_path_matches_native(grid_system):
    """With ``use_libxc=True`` the functional is evaluated by pylibxc on the host, between the two passes."""
    pylibxc = pytest.importorskip("pylibxc")
    if not hasattr(pylibxc, "LibXCFunctional"):
        pytest.skip("pylibxc without LibXCFunctional (placeholder package)")
    mol, basis, grids, plan = grid_system
    dmat = _dmat(basis)
    e_n, v_n = _gpu(basis, dmat, grids, plan, [101, 130])
    e_l, v_l = _gpu(basis, dmat, grids, plan, [101, 130], use_libxc=True)
    # the native PBE constants are those of the reference, LibXC's differ slightly (as on the CPU)
    assert abs(e_l - e_n) < 5e-6 * abs(e_n)
    assert float(cp.abs(v_l - v_n).max()) < 5e-6 * float(cp.abs(v_n).max())
    e3, v3 = Integrals.eval_xc_3(basis, dmat, grids.weights, grids.coords, [101, 130], use_libxc=True, ncores=2,
                                 plan=plan, print_nelec=False)
    assert abs(e_l - e3) < 1e-10 * abs(e3)
    d_l = Integrals.eval_xc_grad_4_cupy(basis, dmat, grids.weights, grids.coords, funcid=[101, 130],
                                        use_libxc=True, plan=plan)
    d3 = Integrals.eval_xc_grad_3(basis, dmat, grids.weights, grids.coords, funcid=[101, 130], use_libxc=True,
                                  ncores=2, plan=plan)
    assert np.abs(d_l - d3).max() < 1e-10 * max(1.0, np.abs(d3).max())
