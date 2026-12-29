# The documentation

The site <https://pyfock-docs.bragitoff.com> is made from this folder. It has four parts, each for a different question:

| Part | Question | Made from |
|---|---|---|
| User guide | How do I run this calculation? | [`guide/`](guide), written by hand |
| Examples | Can I see a complete script? | the scripts in [`examples/`](../examples/README.md) |
| API reference | What does this setting or function do? | the docstrings in `pyfock/` |
| Developer documentation | How does it work, how accurate and fast is it, how do I change it? | [`developers/`](developers), [`AGENTS.md`](../AGENTS.md), the READMEs of the tests |

## Building the site

```bash
python3 docs/build.py
```

This writes the site to `docs/site/` in a few seconds. It needs only the Python standard library: the source is read, not imported, so not even PyFock's own dependencies have to be installed. The command lists broken links, missing pages and undocumented names, and ends with an error code if it finds any.

| Option | Meaning |
|---|---|
| `--serve` | build, then show the site on `http://localhost:8000` |
| `--port 9000` | another port for `--serve` |
| `--zip` | also write `docs/site.zip`, for an upload in one file |
| `--output DIR` | another folder |

## Publishing it

The site is a folder of static files; there is nothing to install or configure on the server. With cPanel:

1. Run `python3 docs/build.py --zip`, which writes `docs/site.zip`.
2. In cPanel, open "Domains" and look up the document root of `pyfock-docs.bragitoff.com`. Open this folder in the File Manager.
3. Remove the previous version of the site, but keep `.htaccess`, `.well-known` and `cgi-bin` if they exist.
4. Upload `site.zip` into the folder, select it, choose "Extract", and delete the zip file. `index.html` must be directly in the document root, not in a folder `site`.
5. Open the address in a private window and try the search.

Style sheet, script and search index have a code in their address that changes with their content, so neither browsers nor Cloudflare show old files after an update. The addresses of the earlier API pages (`pyfock/DFT.html` and so on) lead to the new ones.

`docs/site/` is not part of the repository.

## Changing it

**The text of a page.** Edit the Markdown file. It is ordinary GitHub Markdown, and links are relative to the file, so that they work on GitHub, too.

**A new page.** Add the file to `guide/` or `developers/` and its name to [`contents.txt`](contents.txt), which has the order of all pages.

**The changelog.** Edit [`CHANGELOG.md`](../CHANGELOG.md) in the root of the repository; its page follows from there.

**The description of a setting or a function.** Edit the docstring in the source. An attribute is documented by a string on the line below it:

```python
self.level_shift = 0.0
""" Raises the empty orbitals by this energy (Hartree) while the SCF iterates. 0 (default): none. """
```

**A new class or module in the API reference.** Add a line to the section `[api]` of `contents.txt`. [`settings_groups.txt`](settings_groups.txt) sorts the settings of the large classes into groups; what it does not list appears at the end of the page.

**A new example.** Add the script to `examples/` and to the table in `examples/README.md`. Its page follows from there.

### A page of the user guide

A page answers one question: "How do I ...?" It starts with a complete script and its real output, then the settings that matter, variations, and what does not work. Timings, validation and derivations belong in `developers/`.

The lines at the top are optional, except the title:

```text
---
title: Radicals and open shells
short: Open shells                      in the navigation
summary: One sentence below the title.
runs: CPU, [GPU](gpu.md)
needs: `pip install "pyfock[ase]"`
examples: ex45 ex46                     links to the examples, and back
notes: spin-polarized                   developer notes, linked at the end
keywords: radical triplet uks           words for the search that are not on the page
context: DFT                            the class whose names in `code` become links
---
```

Names of settings, classes and functions in `code` become links to the API reference. A code block with `title="name.py"` shows a file name and is meant to run as it is. Two lines are filled in by the program: `{{ functionals }}`, the table of functionals, and `{{ basis-sets }}`, the table of basis sets.

## The program

| File | Task |
|---|---|
| `build.py` | the command |
| `docgen/source.py` | reads classes, functions and their docstrings from the source |
| `docgen/docstrings.py` | sections and parameters of a docstring |
| `docgen/markdown.py` | Markdown to HTML |
| `docgen/highlight.py` | colors of Python code |
| `docgen/site.py` | puts pages, navigation, links and the search index together |
| `theme/` | layout, style sheet, script with the search |
