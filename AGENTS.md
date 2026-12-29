# Notes for developers and AI coding assistants

## Keep PyFock simple: few dependencies, every platform

PyFock is meant to stay simple and light.

**Dependencies:**
- The core depends only on `numba`/`llvmlite`, `numpy`, `numexpr`, `joblib`, `opt_einsum`,
  `threadpoolctl`, `numgrid` and `psutil` (`requirements.txt`). Everything else is optional:
  imported only where it is used, declared in `extras_require` in `setup.py`, never needed to
  import or run PyFock.
- **Do not add a dependency on your own initiative**, not even an optional one. When a feature could
  use an external package, ask the user first whether they want a native implementation or the
  dependency, and say what each would cost.
- A dependency must be simple: installable with `pip` from wheels on Windows, macOS and Linux, with
  no compilers, no conda-only packages and no large frameworks. A package like PySCF, which had no
  Windows installation until recently, is not acceptable for the core.

**Platforms:**
- Everything must work on Windows, macOS and Linux.
- Use `pathlib` or `os.path` for paths, never hard-coded `/` separators or `/tmp`.
- Write files with an explicit `encoding="utf-8"`. PyFock prints Unicode, which a Windows console
  can reject.
- Avoid POSIX-only modules (`resource`, `fcntl`), `fork`, and shell commands.
- Keep the line endings a file already has: some files are CRLF, e.g.
  `pyfock/XC/xcfunc_handler.py`. Converting one makes the diff the whole file.

## Tests: prefer complete calculations

PyFock is tested mainly by complete calculations in `tests/short`, `tests/long` and `tests/gpu`. Each directory is one ordinary calculation:

- `input.py`: a plain PyFock input that doubles as an example;
- `test`: the definition of what to compare;
- `output.ref.txt`: the reference output.

Read `tests/README.md` before adding or changing one.

- **For a new feature or a bug fix, add a directory test**, not a pytest unit test. Copy the
  closest case:
  - put CPU cases in `tests/short`;
  - put cases longer than about a minute in `tests/long`;
  - put a GPU version in `tests/gpu` (`use_gpu=True`, `"requires": ["cupy"]`).
- Keep `input.py` a minimal user-style input. It should contain only the settings that matter,
  with no PySCF, assertions, helper code, output silencing or bookkeeping.
- Use small molecules (CH4, H2O, HI, SnH4, benzene, the water dimer) and the production
  defaults, unless the case is about a specific option.
- Where an independent result exists, put it in the test as a fixed number. Compute it once with
  a script in `tests/pyscf_references/`, and name that script in a comment above the check.
- The `tests/test_*.py` pytest files are older kernel-level tests. Keep them passing, but do not
  extend that style for new features.

### PyFock's printed output is an interface

The tests read numbers from the printed output, for example:

- the SCF energy table (`Total Energy`, `Exchange-Correlation Energy`,
  `Exact Exchange Energy`, ...);
- the sDFT and FDE energy tables;
- `SCF Converged after`;
- the grid point count.

Do not rename, reorder or reformat existing lines. Print a new quantity as a new labelled line
in the same style, so a test can check it.

### Keep the test documentation current

When you add, rename or remove a case, update the documentation in the same change:

- **`tests/TESTS.md`**, the list of every case with links to GitHub. It is generated, so never
  edit it by hand:

  ```text
  python3 tests/test all --markdown > tests/TESTS.md
  ```

- **`tests/README.md`**, if the change adds something it does not describe yet, for example a
  new kind of case, a new option in the `test` files, or a different way to run the suites.
- **`tests/gpu/README.md`**, if a GPU case covers a new code path.
- **`tests/pyscf_references/`**: when a check uses a PySCF number, add the script that
  produced it, or list the new case in the docstring of the script it shares.

## New features: fast on one core, and scaling over many

PyFock is meant to be fast. A new feature is finished only when it is efficient in both senses.

**Efficient on one core:**
- Put the hot loops in Numba kernels (`@njit(cache=True)`). Avoid Python loops over atoms, shells,
  basis functions or grid points.
- Use BLAS for dense linear algebra.
- Screen out negligible work (Schwarz bounds, distance cutoffs, sparsity).
- Keep the memory growth as low as the method allows: no dense four-index arrays and no full
  three-center tensor when a screened or blocked form works. Respect the memory budgets
  (`max_memory_ints3c2e`, `max_memory_4c2e`).

**Efficient on many cores:**
- Run the work on `ncores` threads (`prange`), with the work balanced across threads (as in the
  shell-pair bins of DF_algo 11). Do not leave a serial step that grows with the system: it
  limits the speedup (Amdahl's law).
- Keep BLAS threads from competing with Numba threads, as the SCF does. Idle OpenBLAS threads
  busy-wait and slow the next Numba kernel.

**Measure before calling it done:**
- Run the new code on a system large enough to matter, for example decane or a water cluster
  from `benchmarks_tests/structures`.
- Use 1, 2 and 4 threads, and more on a workstation. Report the wall time, the speedup, the
  parallel efficiency (speedup / threads) and the peak memory.
- Compare with the previous implementation or the existing default path.
- Leave the first call, which includes the Numba compilation, out of the timings.
- Put the numbers in the feature's note in `docs/developers/`, not in files of output.

## New features: add documentation and an example

The documentation has separate places for separate readers. Do not mix them:

| Place | Reader | Content |
|---|---|---|
| `README.md` | somebody who has never seen PyFock | what it is, how to install it, two or three short examples, links |
| `docs/guide/` | a user with a task | how to run a calculation: a complete script, its real output, the settings that matter, limits |
| docstrings | a user or developer who looks up a name | what an argument, an attribute or a function means, its unit and default |
| `docs/developers/` | a developer or an assistant who changes the code | method, design decisions, validation, benchmarks, pitfalls |

A new user-facing feature needs:

- **A page in `docs/guide/`, or a section of an existing one**, in plain words, without benchmarks and internals.
  Run every script on the page and copy its output from the run. Correct `docs/guide/what-works-with-what.md` as well.
- **A note in `docs/developers/`**, or a section of an existing one, with the method and its literature references, its
  accuracy against the exact path or an independent code, and timing and memory tables (see the previous section).
- **Docstrings** for new attributes, arguments and functions. The API reference is made from them. A setting is
  documented by a string on the line below `self.name = value`.
- **An example in `examples/`** (see below).

`README.md` stays short: do not add features, benchmarks or explanations to it.

New pages go into `docs/contents.txt`, and new settings of `DFT`, `FDE` and `sDFT` into `docs/settings_groups.txt`. Then
build the site, which also checks all links, and correct what it reports:

```text
python3 docs/build.py
```

`docs/README.md` describes the format of the pages. The site in `docs/site/` is generated: do not edit or commit it.

The example:

- Name it `exNN_<Area>_<topic>.py`, where the area groups it with its neighbours (`DFT`, `Properties`,
  `Gradients`, `ASE`, `Skala`, `FDE`, `sDFT`, `Integrals`, ...). The examples are ordered as a course,
  so give a new one the next free number; renumber only on purpose, and then keep the old-to-new
  table in `examples/README.md` current.
- Add it to the index in `examples/README.md`, with the extras it needs.
- Keep it a minimal script that a user can copy: plain API calls, the default settings except the
  ones the feature is about, no output silencing, no helper functions and no bookkeeping.
- Show one clear point, in a few lines. Two or three commented alternatives for the molecule, the
  basis set or the functional are welcome, so that users see what they can switch.
- Reuse the geometries in `examples/` (`h2o.xyz`, `h2o_dimer.xyz`, ...).
- Where the feature runs on the GPU, add `examples/gpu/exNN_<Area>_<topic>_gpu.py` with the number
  of the CPU example it mirrors, reading the geometries from `../`.
- Name it in the `examples` line at the top of the guide page, which links the two.
- Files an example writes (cube files, trajectories, run folders) go into `.gitignore`.

The directory test and the example have different jobs: the test checks numbers, and the example
shows usage. A feature needs both.

## Do not commit scratch files

- Scratch scripts, outputs, logs, run directories, cube files, `.npy`/`.npz` checkpoints and
  per-step folders of geometry optimizations stay out of the repository. Write them to a
  temporary directory outside it.
- If you checked whether a new feature runs, or whether it matches another code, turn that
  check into a directory test in `tests/short` (with the independent number written into the
  test). Do not add a script and its output to `benchmarks_tests/`.
- `benchmarks_tests/` holds reusable benchmark scripts (timing, scaling and memory studies) and
  their input structures, not their outputs. Results belong in tables in `docs/developers/`.
- Before finishing, run `git status`. Remove every file you created that is not code, a test, an
  example or documentation.

## Verify every change by running the suites

Before reporting an implementation as done, run:

```text
python3 tests/test short                  # always
python3 tests/test long                   # when the change affects SCF, gradients, integrals or XC
python3 tests/test gpu                    # only on a machine with a CUDA GPU and CuPy
python3 -m pytest tests -q -m "not directory"   # unit tests, and that tests/TESTS.md is current
```

`python3 -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"` tells whether a GPU is
available. Without one, the GPU cases are reported as SKIPPED. That is not a pass: say that they
were not run.

Run one suite at a time, because the cases use several threads each.

A failing case is a finding. Read its `test.report.txt` and `output.test.txt` and explain the
difference before changing anything.

Regenerate a reference (`python3 test --update-reference` in the case directory) only when the
change in the numbers is intended and understood. Never widen a tolerance or delete a check to
make a test pass.

**Changing a default changes every reference.** This covers the grid, the initial guess, an
algorithm, a threshold, an auxiliary basis, and the like. When you change one:

- say so explicitly in the change;
- regenerate the affected references on purpose, not as a side effect;
- report how large the energy shifts are and why;
- check that the PySCF value checks still pass.

## Naming, wording and commits

- **Naming:** no identifiers or wording that echo other packages (no attribute or function names
  copied from PySCF or others). Use PyFock's own vocabulary.
- **Methods:** name them after the literature (Treutler-Ahlrichs, Lebedev, Becke, Obara-Saika,
  Rys), with citations in the docstring or the note in `docs/developers/`.
- **PySCF and other codes:** mention them only in validation and benchmark contexts (comparison
  tables, `tests/pyscf_references/`). No remarks about licenses or copying in code, docs or commits.
- **Commits:** commit only when the user asks, straight to `main` (a branch only when asked). Write
  a plain, lowercase, descriptive message. Add no `Co-Authored-By` line, no "Generated with ..."
  line and no mention of AI, assistants or model names in commits, pull requests or any repository
  text. Assistants add such lines by default, so remove them.
