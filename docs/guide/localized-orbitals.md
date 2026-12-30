---
title: Localized orbitals
short: Localized orbitals
summary: Turn the orbitals of a calculation into bonds, lone pairs and cores.
runs: CPU
examples: ex49
notes: charges-and-localization
keywords: localization localized orbitals boys foster pipek mezey edmiston ruedenberg bond lone pair sigma pi lmo unitary transformation chemical bonding
---

The orbitals of the SCF spread over the whole molecule. Rotations among the occupied orbitals change neither the density nor the energy, and one can choose them so that every orbital is as local as possible. The result looks like the bonds and lone pairs of a Lewis structure:

```python title="localize.py"
from pyfock import Basis, DFT, Localization, Mol

mol = Mol(atoms=[['C', 0.0, 0.0, 0.665], ['C', 0.0, 0.0, -0.665], ['H', 0.0, 0.923, 1.238], ['H', 0.0, -0.923, 1.238],
                 ['H', 0.0, 0.923, -1.238], ['H', 0.0, -0.923, -1.238]])
basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-SVP')})
dft = DFT(mol, basis, xc='PBE', ncores=4)
energy, dmat = dft.scf()

occupied = dft.mo_coefficients[:, dft.mo_occupations > 0]
orbitals = Localization.pipek_mezey(mol, basis, occupied, ncores=4)
```

```output
------------------------------------------------------
Pipek-Mezey localization
------------------------------------------------------

Localization converged after 5 sweeps
Sum of squared Mulliken charges                 5.05242191
Sum of the orbital spreads (Bohr^2)            16.69773188

Orbital       Centre x, y, z (Angstrom)   Spread (Bohr^2)   Mulliken charges on the atoms
    1        0.0000    0.0000   -0.6650          0.109257   C2 1.00
    2        0.0000    0.0000    0.6650          0.109257   C1 1.00
    3        0.0000    0.0000    0.0000          1.959670   C2 0.51, C1 0.51
    4        0.0000    0.6250   -1.0518          2.364275   C2 0.51, H5 0.50
    5        0.0000    0.6250    1.0518          2.364277   C1 0.51, H3 0.50
    6        0.0000   -0.6250   -1.0518          2.364277   C2 0.51, H6 0.50
    7        0.0000   -0.6250    1.0518          2.364277   C1 0.51, H4 0.50
    8        0.0000    0.0000    0.0000          5.062442   C2 0.49, C1 0.49
------------------------------------------------------
Time taken for the localization: 0.01 seconds
```

The table has one line per orbital, with its centre, its spread ⟨r²⟩ − ⟨r⟩² and the atoms that carry its charge. Here these are two cores, the σ bond between the carbon atoms, four C–H bonds and the π bond.

`orbitals` has one orbital per column like `mo_coefficients`, in the same basis functions, with the most compact ones first. Write them as [cube files](cube-files.md) to look at them.

## The three schemes

| Function | Makes largest or smallest | Double bond | Cost |
|---|---|---|---|
| `Localization.boys` | the sum of the spreads, smallest | two equal bent bonds | lowest |
| `Localization.pipek_mezey` | the sum of the squared charges of the orbitals on the atoms, largest | one σ and one π bond | lowest |
| `Localization.edmiston_ruedenberg` | the repulsion of every orbital with itself, largest | two equal bent bonds | highest, as it needs two-electron integrals |

Which one to take:

| You want | Use |
|---|---|
| to discuss bonds, with σ and π apart | `pipek_mezey`, for the valence orbitals only |
| compact orbitals, or clean cores and lone pairs | `boys` |
| to check Boys orbitals with a criterion based on the energy | `edmiston_ruedenberg`, for small molecules |

For the same molecule, `Localization.boys` gives the two bent bonds, with centres 0.32 Å above and below the plane:

```output
------------------------------------------------------
Boys localization
------------------------------------------------------

Localization converged after 7 sweeps
Sum of the orbital spreads (Bohr^2)            16.01978261

Orbital       Centre x, y, z (Angstrom)   Spread (Bohr^2)   Mulliken charges on the atoms
    1        0.0000    0.0000   -0.6651          0.102760   C2 1.00
    2        0.0000    0.0000    0.6651          0.102760   C1 1.00
    3        0.0000    0.6207   -1.0531          2.392472   C2 0.51, H5 0.50
    4        0.0000    0.6207    1.0531          2.392472   C1 0.51, H3 0.50
    5        0.0000   -0.6207   -1.0531          2.392472   C2 0.51, H6 0.50
    6        0.0000   -0.6207    1.0531          2.392471   C1 0.51, H4 0.50
    7        0.3163    0.0000    0.0000          3.122189   C1 0.50, C2 0.50
    8       -0.3163    0.0000    0.0000          3.122189   C2 0.50, C1 0.50
------------------------------------------------------
Time taken for the localization: 0.00 seconds
```

Pipek-Mezey works with Mulliken charges, or with Löwdin charges on request. The bonds are nearly the same with both:

```python
orbitals = Localization.pipek_mezey(mol, basis, occupied, population='lowdin', ncores=4)
```

## Which orbitals to localize

You choose the columns. They must have the same occupation, otherwise the density changes.

| Orbitals | Columns |
|---|---|
| all occupied ones | `dft.mo_coefficients[:, dft.mo_occupations > 0]` |
| valence orbitals only, which keeps the cores out of the bonds | `dft.mo_coefficients[:, ncore:nocc]` |
| [open shell](open-shells.md), one spin at a time | `dft.mo_coefficients_alpha[:, :dft.nalpha]` |

Here `nocc` is the number of occupied orbitals, and `ncore` the number of core orbitals: one for every atom from Li to Ne, so three for CO₂.

Leave the cores out for Pipek-Mezey. It only looks at how the charge is divided between the atoms, so it cannot tell a core from a lone pair of the same atom and can mix the two. How much depends on the basis set. For CO₂ with def2-SVP and spherical functions, the spread of the oxygen cores is 0.22 Bohr² instead of 0.06 with Boys.

## The picture depends on the scheme

The schemes can draw different Lewis structures for the same density. For CO₂ with def2-SVP:

| | Bonds between C and each O | Lone pairs on each O |
|---|---|---|
| `boys` | three bent bonds | one |
| `pipek_mezey` | one σ and two π bonds | one |
| `edmiston_ruedenberg` | two bent bonds | two |

All three belong to exactly the same density and energy. So do not take the number of localized orbitals between two atoms as proof of a bond order.

## Good to know

- Localized orbitals have no orbital energies.
- For a single atom, Pipek-Mezey has nothing to decide: every rotation is equally good, the result is arbitrary, and no warning is printed. Use `boys` there.
- The solution need not be unique. In benzene the three double bonds have two equivalent positions, and the π orbitals or bent bonds of a linear molecule can point in any direction around its axis.
- `conv_crit` and `max_sweeps` control the iteration. A warning is printed if it does not converge. `edmiston_ruedenberg` can need a hundred sweeps, for example for CO₂.
- `edmiston_ruedenberg` keeps integrals in memory, several hundred MB for 20 water molecules. The other two need almost none.
- After a calculation on the [GPU](gpu.md), pass the orbitals as they are. The localization runs on the CPU.
