---
title: Dispersion
summary: London dispersion as a D3 correction, or from the density with VV10 and rVV10.
runs: CPU, [GPU](gpu.md)
needs: `dftd3` for D3: `pip install "pyfock[dispersion]"`
examples: ex10 ex44
notes: range-separated-hybrids-and-vv10
keywords: d3 d3bj van der waals vv10 rvv10 noncovalent grimme dispersion correction london nonlocal
---

Semilocal and hybrid functionals miss most of the attraction between closed shells at a distance. There are two ways to add it.

## D3

```python title="dispersion_d3.py"
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o_dimer.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc='PBE', dispersion='pbe', ncores=4)
energy, dmat = dft.scf()

print('Energy with D3 (Ha):', energy)
print('D3 part (Ha):', dft.Edisp)
```

`dispersion` names the functional whose parameters to use; it is normally the one you calculate with. D3 depends only on the geometry, so it is added after the SCF, and the [forces](forces.md) contain it as well.

| Setting | Default | Meaning |
|---|---|---|
| `dispersion` | none | `'pbe'`, `'b3lyp'`, ...; `True` for [Skala](skala.md), which brings its own parameters |
| `dispersion_version` | `'d3bj'` | the damping function, `'d3zero'` for the original one |
| `dispersion_atm` | `False` | add the three-body term |

In the ASE calculator, for geometry optimizations:

```python
PyFockCalculator(functional='PBE', basis='def2-SVP', dispersion=True, dispersion_kwargs={'xc': 'pbe'})
```

The correction alone takes no SCF. [`Dispersion.d3_energy`](../../api/Dispersion.html) returns it for any molecule:

```python
from pyfock import Dispersion

print(Dispersion.d3_energy(mol, 'pbe'))
```

## Nonlocal correlation

VV10 and rVV10 calculate the dispersion energy from the electron density, without parameters for the elements. They belong to certain functionals and need no other package:

```python title="dispersion_vv10.py"
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o_dimer.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc='B97M-V', ncores=4)
energy, dmat = dft.scf()

print('Nonlocal correlation (Ha):', dft.NLC_energy)
```

```output
Nonlocal correlation (Ha): 0.08457522018581898
```

| Kind | Functionals |
|---|---|
| Semilocal | `VV10`, `rVV10`, `B97M-V`, `SCAN-rVV10`, `r2SCAN-rVV10` |
| Range-separated hybrids | `wB97X-V`, `wB97M-V` |

For the water dimer with def2-TZVP, the nonlocal term changes the interaction energy of SCAN from −6.17 to −6.31 kcal/mol.

The term is a double integral over a grid of its own. `dft.nlc_grids_level` (default 1) sets its quality, and the default is within 0.0003 kcal/mol per atom. `dft.nlc = False` leaves the term out; `dft.nlc = ('vv10', 5.9, 0.0093)` adds one with these parameters to any functional.

> [!WARNING]
> Do not add D3 to a functional that already contains nonlocal correlation: dispersion would count twice.
