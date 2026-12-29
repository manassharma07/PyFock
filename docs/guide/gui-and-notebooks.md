---
title: Web interface and notebooks
short: GUI and notebooks
summary: Try PyFock in the browser, without installing it.
keywords: gui graphical user interface streamlit kaggle colab jupyter notebook tutorial online browser 3d
---

## The web interface

[pyfock.streamlit.app](https://pyfock.streamlit.app) runs DFT calculations from a form:

![A calculation of benzene in the web interface](../images/gui.gif)

- choose a molecule from the library, edit it or load an xyz file, and look at it in 3D
- choose the functional, the basis set and the settings
- calculate the energy or optimize the geometry
- see the energies, the orbital levels, and the orbitals and the density in 3D
- compare the energy with an independent program

Other pages of the interface show subsystem DFT, basis functions, integrals and functionals on a grid.

It is meant for small molecules and for teaching. The source code is in the [PyFock-GUI repository](https://github.com/manassharma07/PyFock-GUI) and runs on your own computer as well, without limits on the size:

```bash
git clone https://github.com/manassharma07/PyFock-GUI.git
```

```bash
cd PyFock-GUI && pip install -r requirements.txt && streamlit run app.py
```

## Notebooks

Open one of them, press "Copy & Edit" or "Run all", and change what you like.

| Notebook | Shows |
|---|---|
| [Introduction to PyFock](https://www.kaggle.com/code/ducktape07/pyfock-tutorial) (Kaggle), [the same on Colab](https://colab.research.google.com/drive/1d2QpcE2vLt7c6_s48r3GUXruMT7rB-ua?usp=sharing) | molecules, basis sets, integrals, a first DFT calculation |
| [Advanced features and GPUs](https://www.kaggle.com/code/ducktape07/introduction-to-pyfock-tutorial) | more functionals, properties, GPU calculations |
| [Dynamic precision on the GPU](https://www.kaggle.com/code/ducktape07/pyfock-gpu-dynamic-precision) | single precision in the early iterations, the same energy |
| [Skala on the CPU](https://www.kaggle.com/code/ducktape07/skala-pyfock-vs-pyscf) and [on a Tesla T4](https://www.kaggle.com/code/ducktape07/pyfock-skala-on-gpu-tesla-t4) | the neural functional: accuracy, speed, a geometry optimization |
| [Comparison with PySCF](https://www.kaggle.com/code/ducktape07/pyfock-vs-pyscf) and [on the GPU](https://www.kaggle.com/code/ducktape07/pyscf-vs-pyfock-gpu-benchmark) | energies and timings side by side |

Kaggle offers a GPU at no cost: choose it under "Accelerator" in the settings of the notebook.

The repository has a guided notebook, too: [Introduction-to-PyFock-Tutorial.ipynb](../../examples/Notebook_Tutorial/Introduction-to-PyFock-Tutorial.ipynb).
