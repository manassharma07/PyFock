---
title: Citing PyFock
summary: The paper to cite, and the methods that deserve a reference of their own.
keywords: citation cite reference bibtex paper doi publication license mit zenodo
---

If PyFock is useful for your research, please cite

> M. Sharma and M. Sierka, *PyFock: A Just-In-Time Compiled Gaussian Basis DFT Python Code for CPU and GPU Architectures*, J. Phys. Chem. A (2026), [doi:10.1021/acs.jpca.6c03727](https://doi.org/10.1021/acs.jpca.6c03727)

```bibtex
@article{sharma2026pyfock,
  title   = {PyFock: A Just-In-Time Compiled Gaussian Basis DFT Python Code for CPU and GPU Architectures},
  author  = {Sharma, Manas and Sierka, Marek},
  journal = {The Journal of Physical Chemistry A},
  year    = {2026},
  issn    = {1089-5639},
  doi     = {10.1021/acs.jpca.6c03727},
  url     = {https://doi.org/10.1021/acs.jpca.6c03727}
}
```

The inputs and outputs of its benchmarks are on Zenodo: [doi:10.5281/zenodo.24948076](https://doi.org/10.5281/zenodo.24948076).

## The methods you used

PyFock prints the references of the functional and of the starting density at the top of its output. Please cite these as well, together with the basis set. The [table of functionals](functionals.md#all-functionals-of-pyfock) has the references, too, and the [developer documentation](../developers/overview.md) those of the algorithms.

## License

PyFock is free software under the [MIT license](../../LICENSE).
