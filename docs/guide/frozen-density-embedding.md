---
title: Frozen-density embedding
summary: One molecule in the density of its environment: a solute in water, an adsorbate on a cluster.
runs: CPU, [GPU](gpu.md)
examples: ex22 ex23 ex27
notes: fde-sdft
context: FDE
keywords: fde frozen density embedding active environment solvent freeze thaw embedding potential kinetic energy functional solute
---

The system is divided into an active part and an environment. The active part is calculated in the field of the frozen density of the environment:

```python title="embedding.py"
from pyfock import Basis, FDE, Mol

mol = Mol(coordfile='h2o_dimer.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc='PBE', ncores=4)
fde.fat_cycles = 3
energy, dmat_active = fde.scf()

print('Energy (Ha):', energy)
print('per freeze-and-thaw cycle:', fde.fat_energies)
```

```output
Energy (Ha): -152.52135214361883
per freeze-and-thaw cycle: [-152.52100790279613, -152.52135211366752, -152.52135214361883]
```

`active_atoms` are the indices of the active part, counted from 0. All other atoms are the environment.

## Frozen or relaxed

| `fat_cycles` | What happens |
|---|---|
| 0 (default) | the environment keeps the density that it has without the active part |
| 1, 2, 3, ... | freeze and thaw: the two parts take turns until the energy no longer changes. The environment is then polarized by the active part |

## A better functional where it matters

The active part may use a hybrid functional while the environment stays with a cheap one:

```python
fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc='PBE0', xc_env='PBE', ncores=4)
```

## A large environment

The environment does not need a Kohn-Sham calculation of its own. [Subsystem DFT](subsystem-dft.md) gives its density at a small part of the cost:

```python title="solute.py"
from pyfock import Basis, FDE, Mol, sDFT

mol = Mol(coordfile='water_cluster_20.xyz')
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})

# the environment alone: all atoms but the first three
mol_env = Mol(atoms=mol.atoms[3:])
basis_env = Basis(mol_env, {'all': Basis.load(mol=mol_env, basis_name='def2-SVP')})
env = sDFT(mol_env, basis_env, xc='PBE', ncores=4)
env.scf()

fde = FDE(mol, basis, active_atoms=[0, 1, 2], xc='PBE', ncores=4)
fde.env_dmat = env.total_density_matrix()
energy, dmat_active = fde.scf()

print('Energy (Ha):', energy + env.energies['kinetic_nonadditive'])
```

```output
Energy (Ha): -1525.6120230722156
```

The last line adds the nonadditive kinetic energy between the molecules of the environment, which FDE does not know about.

## Results

| Attribute | Content |
|---|---|
| `energies` | dictionary with all parts of the energy |
| `dmat_active`, `dmat_env` | density matrices of the two parts |
| `embedding_potential` | the potential of the environment as a matrix. It is also written to `embdpot.npz`, for [wavefunction methods](wavefunction-in-dft.md) |
| `Harris_energy` | with `harris_step = True`: an energy close to Kohn-Sham DFT of the whole system, see [Subsystem DFT](subsystem-dft.md#closer-to-kohn-sham-dft-the-harris-step) |

## Limits

- Both parts need a closed shell. Use `charge_active` if the active part is charged.
- The border must not cut a covalent bond.
- No range-separated hybrids, no nonlocal correlation, no forces.
- The Harris step needs one functional for the whole system, `xc_env` equal to `xc`.
