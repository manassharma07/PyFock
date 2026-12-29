---
title: Accuracy, and comparing with other programs
short: Accuracy
summary: What limits the digits of an energy, and which settings make two programs agree.
runs: CPU, GPU
examples: ex06 ex09
notes: xc-grids, df-algo12-multipoles
keywords: accuracy precision compare pyscf orca gaussian turbomole different energy grid level threshold convergence sao cartesian density fitting error
---

The default settings give total energies that are converged to about 10⁻⁶ Hartree per atom with respect to the grid, and much better with respect to everything else in this list. Energy *differences* are better still.

| Source of error | Setting | Size |
|---|---|---|
| Basis set | `Basis.load` | the largest by far: millihartrees and more |
| Density fitting | `isDF`, `auxbasis` | about 10⁻⁵ Hartree per atom, cancels in differences |
| Integration grid | `gridsLevel` | 10⁻⁶ Hartree per atom at level 3 |
| SCF convergence | `conv_crit` | 10⁻⁷ Hartree by default |
| Integral screening | `threshold_schwarz`, `strict_schwarz` | about 10⁻⁷ to 10⁻⁶ Hartree in total |

## The integration grid

The exchange-correlation energy is a numerical integral over a grid of points around the atoms. `gridsLevel` runs from 0 to 9:

```python
dft.gridsLevel = 5
```

| Level | Use |
|---|---|
| 1, 2 | quick tests |
| 3 | the default, for energies and geometries |
| 4, 5 | meta-GGA functionals, weak interactions, frequencies |
| 6 and more | reference values |

For water with PBE and def2-SVP, level 5 changes the energy by 2 × 10⁻⁸ Hartree and has three times as many points. Meta-GGAs such as SCAN and M06-L need finer grids than r2SCAN, which was designed to avoid that.

The `Grids` class and `grids_options` give full control: the number of points per element, the pruning, the partitioning. [Grids and potentials](grids-and-potentials.md) shows the grid as an object of its own.

## Comparing with another program

If two programs differ by more than a microhartree, go through this list. The first two entries explain nearly all cases.

1. **Spherical functions.** Set `dft.sao = True`. PyFock uses Cartesian functions by default, most programs spherical ones.
2. **The same functional.** B3LYP has two versions: `B3LYP` with VWN-RPA and `B3LYP5` with VWN5. LDA is `SVWN` with VWN5 in PyFock.
3. **Density fitting.** PyFock uses it by default. Use the same auxiliary basis set in both programs, or none: `dft.isDF = False`.
4. **The grid.** Schemes and levels of different programs are not the same thing. Take a fine grid in both, `gridsLevel = 5` or more.
5. **Convergence.** Tighten both SCFs, `dft.conv_crit = 1e-9`.
6. **Screening.** `dft.strict_schwarz = False` keeps more of the small integrals, which removes the last 10⁻⁶ Hartree in medium-sized molecules.
7. **The state.** Compare the HOMO-LUMO gap and, for open shells, ⟨S²⟩. Two SCFs can converge to different states.

With matching settings, PyFock agrees with PySCF to 10⁻⁷ Hartree or better. The numbers are in the developer documentation of each method.

## Tighter settings for forces and frequencies

Forces depend on the quality of the density to first order, so converge it more tightly than for an energy:

```python
dft.conv_crit = 1e-9
```

[Vibrational frequencies](vibrations.md) also profit from the response of the grid, `grid_response=True`.
