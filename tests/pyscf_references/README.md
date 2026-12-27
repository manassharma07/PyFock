# PySCF reference inputs

One PySCF script for each distinct calculation in `tests/short`, `tests/long` and `tests/gpu`.
They use the same:

- geometry, basis set and Cartesian or spherical AOs;
- functional;
- auxiliary basis set (or none);
- grid level.

The docstring lists the test cases that use the numbers. A script prints its total energy, and
where needed its gradient or dipole moment. The numbers are written into the `test` files as fixed
values (`"value"` in `CHECKS`), so the tests need no PySCF.

```text
python3 tests/pyscf_references/h2o_pbe_sao_svp.py
```

`rvv10.py` is not a case: it holds the rVV10 nonlocal correlation, which PySCF does not have, written out in NumPy
independently of PyFock. The references of the rVV10 functionals import it.

The values in the tests were produced with PySCF 2.9.0. A newer PySCF version can change the last
digits, well inside the tolerances (1e-6 Ha, 1e-5 Ha/Bohr). The ASE scripts use the optimized
geometry from the case's `output.ref.txt`.
