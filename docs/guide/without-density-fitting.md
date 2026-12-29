---
title: Without density fitting
summary: Coulomb and exchange from four-center integrals, stored or calculated on the fly.
runs: CPU, [GPU](gpu.md)
examples: ex07
notes: four-center-integrals
keywords: isDF False four center integrals 4c2e direct scf exact coulomb no ri conventional eri memory
---

```python title="four_center.py"
from pyfock import Basis, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

dft = DFT(mol, basis, xc='PBE', ncores=4)
dft.isDF = False
energy, dmat = dft.scf()

print('Energy (Ha):', energy)
```

```output
Energy (Ha): -76.27401752861051
```

Density fitting gives −76.274094 Hartree for this molecule: the two differ by 8 × 10⁻⁵ Hartree, and by much less in energy differences.

## When to use it

- for reference values and for comparisons with calculations that do not fit
- for hybrid functionals and Hartree-Fock when the three-center integrals do not fit into the memory
- as input for correlated methods that need Hartree-Fock orbitals without a fitting error

For everything else density fitting is faster. All functionals, open shells and forces work in both ways.

## Stored or direct

| Setting | What happens |
|---|---|
| `direct_scf = False` (default) | the significant integrals are calculated once and stored; if they need more than `max_memory_4c2e`, PyFock switches to a direct SCF and says so |
| `direct_scf = True` | the integrals are calculated in every iteration, and hardly any memory is needed |
| `max_memory_4c2e` | memory for the stored integrals in GB; by default 80 % of what is free |
| `threshold_4c2e` | integrals whose contribution is below this are left out, 1e-11 by default |

On the GPU the calculation is always direct.

As an orientation, decane with def2-TZVP and PBE0 takes 14 s on 24 cores of a server as a direct SCF, with 1.3 GB of memory.
