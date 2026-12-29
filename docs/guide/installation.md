---
title: Installation
summary: One pip command on Windows, macOS and Linux. A GPU, forces with ASE, dispersion and Skala each need one more package.
keywords: install setup pip conda cupy cuda libxc windows macos linux requirements extras
context: DFT
---

> [!TIP]
> To try PyFock first, without installing anything, open the [GUI in your browser](https://pyfock.streamlit.app).

## PyFock

PyFock needs Python 3.9 or newer. A separate environment keeps its packages away from your other projects:

```bash
python -m venv pyfock-env
source pyfock-env/bin/activate
pip install pyfock
```

On Windows, activate the environment with `pyfock-env\Scripts\activate`. No compiler is needed.

Check that it works:

```bash
python -c "import pyfock; print(pyfock.__version__)"
```

> [!NOTE]
> **The first calculation is slow.** PyFock's integrals are Python functions that Numba compiles when they are first used. This takes from half a minute to a few minutes and happens once: Numba keeps the machine code on disk, and later runs load it.

## A GPU

PyFock runs on NVIDIA GPUs through CuPy. Install the CuPy package that matches the CUDA version of your driver, which `nvidia-smi` shows in its first lines:

```bash
pip install cupy-cuda12x
```

Then `use_gpu=True` moves a calculation to the GPU, see [Calculations on a GPU](gpu.md).

## Packages for some features

None of them is needed to import PyFock or to run DFT.

| To do this | Install |
|---|---|
| Optimize geometries, find reaction paths, run molecular dynamics | `pip install "pyfock[ase]"` |
| Add a D3 dispersion correction | `pip install "pyfock[dispersion]"` |
| Use the Skala functional | `pip install "pyfock[skala]"` |
| Evaluate D3 on the GPU in the ASE calculator | `pip install "pyfock[dispersion-gpu]"` |
| Use functionals of LibXC that PyFock does not have itself | see below |

Several extras go into one pair of brackets: `pip install "pyfock[ase,dispersion]"`.

### LibXC

PyFock evaluates about 60 [functionals](functionals.md) itself. All others of LibXC are available when its Python interface is installed. With conda this works on every system:

```bash
conda install -c conda-forge pylibxc
```

On Ubuntu or Debian, and on macOS with Homebrew, pip can build it on top of the system library:

```bash
sudo apt-get install libxc-dev && pip install pylibxc2
```

```bash
brew install libxc && pip install pylibxc2
```

## The development version

```bash
pip install git+https://github.com/manassharma07/PyFock.git
```

To change the code or run the examples, clone the repository and install it in place:

```bash
git clone https://github.com/manassharma07/PyFock.git
```

```bash
pip install -e "./PyFock[ase]"
```

## Without installing anything

The [web interface](gui-and-notebooks.md) and the notebooks on Kaggle and Google Colab run in the browser.
