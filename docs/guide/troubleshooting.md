---
title: Troubleshooting
summary: Common problems and their solutions.
keywords: error problem help faq question slow crash out of memory unicode windows cupy not installed gpu not found different energy wrong bug report
---

## Installation and start

### The first calculation takes minutes

Numba compiles the integrals when they are used for the first time and keeps the result on disk. The second run is fast. If every run is slow, Numba cannot write its cache: set `NUMBA_CACHE_DIR` to a folder where you may write.

### "Cupy is not installed. GPU acceleration is not available."

This is only information. Install [CuPy](installation.md#a-gpu) if you have an NVIDIA GPU, and ignore it otherwise.

### `use_gpu=True`, but the calculation runs on the CPU

PyFock prints the reason. Check that `python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"` prints at least 1, and that the CuPy package matches the CUDA version that `nvidia-smi` shows. [Open shells](open-shells.md) always run on the CPU.

### `UnicodeEncodeError` on Windows

The output has characters that an old console cannot show. Set `PYTHONUTF8=1` before you start Python.

### A functional "needs pylibxc"

PyFock does not have it itself. [Install LibXC](installation.md#libxc), or choose one from [the table](functionals.md#all-functionals-of-pyfock).

## Results

### Another program gives a different energy

Set `dft.sao = True` first: PyFock uses Cartesian basis functions by default. The other reasons are on the page about [accuracy](accuracy.md#comparing-with-another-program).

### `too many values to unpack` or `not enough values to unpack` after `scf()`

A closed shell returns `energy, dmat`, an open shell `energy, dmat_alpha, dmat_beta`. If you did not expect an open shell, the [charge](molecules.md#charge-and-spin) is probably missing.

### The SCF does not converge

See [SCF convergence](scf-convergence.md).

### The number of electrons on the grid is off

Use a finer [grid](accuracy.md#the-integration-grid), `dft.gridsLevel = 5`. With very diffuse or very steep basis functions, level 3 is not enough.

## Resources

### Python is killed or runs out of memory

Limit the stored integrals, `dft.max_memory_ints3c2e = 4`, and switch `save_ao_values` off. See [Speed and memory](speed-and-memory.md#too-little-memory). On a GPU, the same setting limits the memory of the card.

### Only one core is busy

Set `ncores`. The default is 1.

### More cores do not make it faster

Small molecules do not have enough work for many cores. Also check that you do not use more threads than physical cores.

## Reporting a problem

Open an [issue on GitHub](https://github.com/manassharma07/PyFock/issues) with

- the script and the geometry, as small as possible
- the complete output
- the version, `pyfock.__version__`, and the output of `Utils.print_sys_info()`
