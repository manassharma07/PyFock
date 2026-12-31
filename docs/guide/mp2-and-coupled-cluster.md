---
title: MP2 and coupled cluster
short: MP2, CCSD, CCSD(T)
summary: Add the correlation of the electrons to a Hartree-Fock calculation.
runs: CPU
examples: ex50 ex51
notes: coupled-cluster
context: CCSD
keywords: mp2 ccsd ccsd(t) coupled cluster moller plesset perturbation theory post hartree-fock post-scf correlation energy scs sos frozen core natural orbitals fno triples gold standard t1 diagnostic ri
---

MP2, CCSD and CCSD(T) start from the orbitals of a [Hartree-Fock](hartree-fock.md) calculation:

```python title="water_ccsd_t.py"
from pyfock import Basis, CCSD, DFT, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})

hf = DFT(mol, basis, xc='HF', ncores=4)
hf.scf()

cc = CCSD(hf, triples=True)
energy = cc.run()
```

```output
Hartree-Fock Energy                           -76.0588867028
MP2 Correlation Energy                         -0.2579496286
CCSD Correlation Energy                        -0.2643741316
CCSD Total Energy                             -76.3232608344
Triples Energy (T)                             -0.0072936461
CCSD(T) Correlation Energy                     -0.2716677777
CCSD(T) Total Energy                          -76.3305544805
T1 Diagnostic                                       0.007137
```

`run()` returns the total energy in Hartree. Without `triples=True` it is the CCSD energy. The parts are in `cc.E_mp2`, `cc.E_ccsd` and `cc.E_triples`, the amplitudes in `cc.t1` and `cc.t2`.

MP2 alone is much cheaper:

```python title="water_mp2.py"
from pyfock import Basis, DFT, MP2, Mol

mol = Mol(coordfile='h2o.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})

hf = DFT(mol, basis, xc='HF', ncores=4)
hf.scf()

mp2 = MP2(hf)
energy = mp2.run()
```

```output
Hartree-Fock Energy                           -76.0588867028
MP2 Same-Spin Energy                           -0.0629124351
MP2 Opposite-Spin Energy                       -0.1950371848
MP2 Correlation Energy                         -0.2579496199
SCS-MP2 Correlation Energy                     -0.2550154335
SOS-MP2 Correlation Energy                     -0.2535483403
MP2 Total Energy                              -76.3168363227
```

The spin-component scaled variants are in `mp2.E_scs` and `mp2.E_sos`; add `hf.Total_energy` to them.

## Which method

| Method | Cost grows with | Use it for |
|---|---|---|
| MP2 | the 5th power of the size | a first estimate, hydrogen bonds; it exaggerates the attraction of stacked rings |
| CCSD | the 6th power | mostly as a step towards CCSD(T) |
| CCSD(T) | the 7th power | reference values for reactions and interactions of closed-shell molecules |

Correlation energies converge slowly with the [basis set](basis-sets.md). def2-SVP is only good for tests; take def2-TZVP or larger, and compare two basis sets if the result matters.

`T1 Diagnostic` warns of molecules that a single determinant does not describe well, such as stretched bonds or some transition-metal compounds. Above about 0.02, be careful with the result.

## Settings that matter

| Setting | Meaning |
|---|---|
| `frozen_core=True` | the core orbitals are not correlated, the usual choice. `False` correlates all electrons, a number freezes that many orbitals |
| `auxbasis=...` | another auxiliary basis set. The default is the def2 `-rifit` set for the orbital basis |
| `cc.fno_threshold = 1e-5` | leaves out virtual orbitals that hardly contribute, see below |
| `cc.max_memory = 8` | size in GB of the largest block of integrals; the others are evaluated in every iteration |
| `cc.triples_algo = 'ijk'` | triples with less memory, but twice the operations |
| `cc.precision = 'double'` | double precision throughout, slower. The default changes the energy by about 1e-8 Hartree |

The integrals of the correlation energy are always density-fitted, also if the Hartree-Fock calculation used [exact integrals](without-density-fitting.md). Absolute energies are therefore a few 1e-4 Hartree below those of a program with exact integrals. Energy differences agree much better, within 0.05 kcal/mol in our tests. Do not mix the two in one difference.

The result also depends on how well the orbitals are converged. For more than six decimals, use `DFT(mol, basis, xc='HF', conv_crit=1e-9, ncores=4)`.

## Larger molecules: frozen natural orbitals

Many virtual orbitals of a large basis set contribute next to nothing. With

```python
cc = CCSD(hf, triples=True)
cc.fno_threshold = 1e-5
energy = cc.run()
```

the virtual orbitals are sorted by their occupation in MP2, and those below the threshold are left out. The MP2 energy that is lost is added to the result:

```output
Natural orbitals: 39 of 43 virtual orbitals have an occupation above 1e-05
CCSD Correlation Energy                        -0.2642842007
Natural Orbital Correction (MP2)               -0.0000999714
Triples Energy (T)                             -0.0072815296
CCSD(T) Total Energy                          -76.3305524045
```

The total energy differs by 2e-6 Hartree from the one above. A threshold of 1e-5 changed the reaction and binding energies that we tried by less than 0.01 kcal/mol; 1e-4 is much faster and good for estimates. Use the same threshold for all energies that you subtract from each other.

## Memory

CCSD stores several arrays with O²V² and OV³ elements, for O occupied and V virtual orbitals. The program checks the free memory first and stops with a `MemoryError` that names the size it needs. In this case:

- set `fno_threshold`,
- reduce `cc.diis_space`,
- choose a smaller basis set.

## Limits

- CCSD and CCSD(T) are for closed shells only. MP2 also takes [open shells](open-shells.md).
- There are no forces: the methods give energies only.
- They run on the CPU.
- MP2 fails for molecules with a small gap between occupied and virtual orbitals, such as metal clusters.
