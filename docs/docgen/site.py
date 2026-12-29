"""
Builds the documentation site: user guide, examples, API reference and developer documentation, with a search index.

The input is ``docs/contents.txt`` (which pages, in which order), the Markdown files it lists, the example scripts and
the docstrings of the package. The output is a folder of static files that also works when opened from the disk.
"""

import hashlib
import html
import json
import posixpath
import re
import shutil
from pathlib import Path

from . import docstrings
from .markdown import Markdown, code_block, plain
from .source import Class, Function, Module, Package

# where the site is published; README.md links to it
ADDRESS = 'https://pyfock-docs.bragitoff.com'
WEBSITE = 'https://pyfock.bragitoff.com'
GUI = 'https://pyfock.streamlit.app'

AREAS = {
    'guide': 'User guide',
    'examples': 'Examples',
    'api': 'API reference',
    'developers': 'Developers',
}


class Page:
    """One page of the site; ``sections`` holds its searchable parts."""

    def __init__(self, path, title, area, group='', body='', source=None):
        self.path, self.title, self.area, self.group = path, title, area, group
        self.body, self.source = body, source
        self.summary, self.keywords, self.toc = '', '', []
        self.short = title


class Site:
    def __init__(self, docs, output, repository):
        self.docs = Path(docs)
        self.root = self.docs.parent
        self.output = Path(output)
        self.repository = repository.rstrip('/')
        self.package = Package(self.root / 'pyfock')
        self.version = re.search(r"__version__ = ['\"]([^'\"]+)", (self.root / 'pyfock/__init__.py')
                                 .read_text(encoding='utf-8')).group(1)
        self.pages = {}             # path -> Page, in reading order
        self.targets = {}           # source file (posix, relative to the repository) -> page path
        self.api = {}               # 'DFT.level_shift' -> address
        self.modules = {}           # 'pyfock.Guess' -> address of its page
        self.problems = []
        self.output_files = {}      # address -> file that is copied as it is
        self.contents = _read_contents(self.docs / 'contents.txt')
        self.groups = _read_groups(self.docs / 'settings_groups.txt')

    # ---------------------------------------------------------------- building

    def build(self):
        self._plan()
        self._build_markdown()
        self._build_examples()
        self._build_api()
        self._build_source_reference()
        self._write()
        self._check()
        return self.problems

    def _plan(self):
        """Registers every page and every documented name first, so that pages can link to later ones."""
        for area in ('guide', 'developers'):
            for group, entries in self.contents[area]:
                for entry in entries:
                    if entry.startswith('@'):
                        continue
                    source = (self.docs / entry) if (self.docs / entry).exists() else self.root / entry
                    if not source.exists():
                        self.problems.append(f'contents.txt: {entry} does not exist')
                        continue
                    relative = source.relative_to(self.root).as_posix()
                    stem = source.stem.lower().replace('_', '-')
                    if relative.startswith('docs/') and source.stem != 'README':
                        name = stem
                    else:
                        name = '-'.join(relative[:-3].lower().replace('/readme', '').replace('docs/', '')
                                        .replace('docs', 'documentation').split('/'))
                        name = {'agents': 'contributing', 'readme': 'documentation'}.get(name, name)
                    path = f'{area}/{name}.html'
                    text = source.read_text(encoding='utf-8')
                    options, text = _front_matter(text)
                    title = options.get('title') or re.search(r'^# (.*)$', text, re.M).group(1)
                    page = Page(path, plain(Markdown().inline(title)), area, group, source=relative)
                    page.options, page.text = options, text
                    page.short = options.get('short', page.title)
                    page.summary, page.keywords = options.get('summary', ''), options.get('keywords', '')
                    self.pages[path] = page
                    self.targets[relative] = path

        self.examples = _read_examples(self.root / 'examples')
        for example in self.examples:
            path = f'examples/{example["name"]}.html'
            example['path'] = path
            page = Page(path, example['title'], 'examples', example['group'], source=f'examples/{example["name"]}.py')
            page.short = example['title']
            self.pages[path] = page
            self.targets[f'examples/{example["name"]}.py'] = path
            if example['gpu']:
                self.targets[f'examples/gpu/{example["gpu"]}'] = path + '#on-a-gpu'
        self.pages['examples/index.html'] = Page('examples/index.html', 'Examples', 'examples')
        self.targets['examples/README.md'] = 'examples/index.html'
        self.targets['examples'] = 'examples/index.html'

        for group, entries in self.contents['api']:
            for entry in entries:
                title, _, names = entry.partition('=')
                title, names = title.strip(), [n.strip() for n in names.split(',')]
                path = 'api/' + re.sub(r'[^\w]+', '-', title).strip('-') + '.html'
                page = Page(path, title, 'api', group)
                page.objects = []
                for name in names:
                    found = self.package.find(name)
                    if found is None:
                        self.problems.append(f'contents.txt: {name} does not exist')
                        continue
                    page.objects.append((name, found))
                    self._register(name, found, path)
                self.pages[path] = page
        self.pages['api/index.html'] = Page('api/index.html', 'API reference', 'api')
        self.pages['api/settings.html'] = Page('api/settings.html', 'All names A–Z', 'api')

        for name in self.package.modules:
            path = f'developers/source/{name}.html'
            page = Page(path, name, 'developers', 'Source reference')
            self.pages[path] = page
            self.modules.setdefault(name, path)
            self.targets.setdefault(self.package.modules[name].path.relative_to(self.root).as_posix(), path)
            for function in self.package.modules[name].functions.values():
                self.api.setdefault(name.replace('pyfock.', '') + '.' + function.name, f'{path}#{function.name}')
        self.pages['developers/source/index.html'] = Page('developers/source/index.html', 'Source reference',
                                                          'developers', 'Source reference')

    def _register(self, name, found, path):
        short = name.replace('pyfock.', '', 1)
        if isinstance(found, Class):
            self.api[short] = path
            for item in found.methods + [a for a in found.attributes if a.doc]:
                self.api[f'{found.name}.{item.name}'] = f'{path}#{item.name}'
            for parameter in (found.init.parameters if found.init else []):
                self.api.setdefault(f'{found.name}.{parameter.name}', f'{path}#arg-{parameter.name}')
        elif isinstance(found, Module):
            self.api[short] = path
            self.modules[name] = path
            for item in _public(found):
                self.api[f'{short}.{item.name}'] = f'{path}#{item.name}'
        else:
            self.api[short] = f'{path}#{found.name}'
            self.api.setdefault(found.name, f'{path}#{found.name}')

    # ---------------------------------------------------------------- links

    def _renderer(self, page, context='DFT', **options):
        """A Markdown renderer whose links are relative to the page."""
        base = posixpath.dirname(page.path)
        used = set()
        instances = {'dft': 'DFT', 'dftObj': 'DFT', 'dft_obj': 'DFT', 'hf': 'DFT', 'mol': 'Mol', 'basis': 'Basis',
                     'grids': 'Grids', 'fde': 'FDE', 'sdft': 'sDFT', 'grad': 'DFT_Grad', 'self': context}

        def relative(path):
            return posixpath.relpath(path, base or '.') if path.split('#')[0] != page.path or '#' not in path \
                else '#' + path.split('#', 1)[1]

        def link(url):
            if re.match(r'^(https?:|mailto:|#)', url) or not url:
                return url
            target, _, anchor = url.partition('#')
            anchor = '#' + anchor if anchor else ''
            origin = posixpath.dirname(page.source or page.path)
            path = posixpath.normpath(posixpath.join(origin, target))
            if path not in self.targets and target.startswith('docs/'):
                path = posixpath.normpath(target)           # docstrings name files from the root of the repository
            if path in self.targets:
                return relative(self.targets[path] + ('' if '#' in self.targets[path] else anchor))
            if page.source and path.startswith('docs/images/'):
                return relative('assets/' + path[len('docs/'):])
            if path in self.pages:
                return relative(path) + anchor
            if re.match(r'^examples/[^/]+\.(xyz|dat)$', path) and (self.root / path).exists():
                address = 'examples/files/' + posixpath.basename(path)
                self.output_files[address] = self.root / path
                return relative(address)
            if (self.root / path).exists():
                kind = 'tree' if (self.root / path).is_dir() else 'blob'
                return f'{self.repository}/{kind}/main/{path}{anchor}'
            self.problems.append(f'{page.source or page.path}: broken link {url}')
            return url

        def code(text, in_table):
            match = re.match(r'^([A-Za-z_][\w.]*?)(?:\(.*\))?$', text)
            if not match:
                document = re.match(r'^(docs/[\w/]+\.md)(#[\w-]+)?$', text)
                return link(text) if document and document.group(1) in self.targets else None
            name = match.group(1)
            first, _, rest = name.partition('.')
            if first in instances and rest:
                name = f'{instances[first]}.{rest}'
            name = re.sub(r'^pyfock\.', '', name)
            candidates = [f'{context}.{name}', name] if in_table or '.' not in name else [name]
            for candidate in candidates:
                address = self.api.get(candidate)
                if address and address.split('#')[0] != page.path:
                    if address in used and not in_table:
                        return None
                    used.add(address)
                    return relative(address)
                if address and '#' in address and page.area == 'api':
                    return None if address in used and not in_table else (used.add(address) or relative(address))
            return None

        def directive(name, arguments):
            method = getattr(self, '_directive_' + name.replace('-', '_'), None)
            if method is None:
                self.problems.append(f'{page.source}: unknown directive {name}')
                return ''
            return method(page, arguments)

        renderer = Markdown(link, code, directive, **options)
        renderer.relative = relative
        return renderer

    def _source_link(self, module, line):
        path = self.package.modules[module].path.relative_to(self.root).as_posix()
        return f'{self.repository}/blob/main/{path}#L{line}'

    # ---------------------------------------------------------------- guide and developer pages

    def _build_markdown(self):
        for page in list(self.pages.values()):
            if not hasattr(page, 'text'):
                continue
            renderer = self._renderer(page, page.options.get('context', 'DFT'))
            text = re.sub(r'^# .*\n', '', page.text.lstrip(), count=1)
            title = Markdown().inline(page.options.get('title')
                                      or re.search(r'^# (.*)$', page.text, re.M).group(1))
            body = [f'<h1>{title}</h1>']
            if page.summary:
                body.append(f'<p class="summary">{renderer.inline(page.summary)}</p>')
            body.append(self._facts(page, renderer))
            body.append(renderer.render(text))
            body.append(self._related(page, renderer))
            page.body = '\n'.join(b for b in body if b)
            page.toc = [(level, anchor, content) for level, anchor, content in renderer.headings if level in (2, 3)]

    def _facts(self, page, renderer):
        """The line under the title: where the calculation runs, what it needs, which example shows it."""
        facts = []
        if page.options.get('runs'):
            facts.append(('Runs on', renderer.inline(page.options['runs'])))
        if page.options.get('needs'):
            facts.append(('Needs', renderer.inline(page.options['needs'])))
        if page.options.get('examples'):
            links = []
            for number in page.options['examples'].replace(',', ' ').split():
                example = next((e for e in self.examples if e['number'] == number), None)
                if example is None:
                    self.problems.append(f'{page.source}: example {number} does not exist')
                    continue
                links.append(f'<a href="{renderer.relative(example["path"])}" title="{html.escape(example["title"])}">'
                             f'{number}</a>')
                example['guide'].append(page.path)
            facts.append(('Example' if len(links) == 1 else 'Examples', ', '.join(links)))
        if not facts:
            return ''
        return '<dl class="facts">' + ''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in facts) + '</dl>'

    def _related(self, page, renderer):
        links = []
        for name in filter(None, (n.strip() for n in page.options.get('notes', '').split(','))):
            path = f'developers/{name}.html'
            if path not in self.pages:
                self.problems.append(f'{page.source}: developer note {name} does not exist')
                continue
            links.append(f'<li><a href="{renderer.relative(path)}">{html.escape(self.pages[path].title)}</a></li>')
        if not links:
            return ''
        return ('<section class="related"><h2 id="background">Background</h2>'
                '<p>Method, validation and benchmarks, in the developer documentation:</p>'
                f'<ul>{"".join(links)}</ul></section>')

    # ---------------------------------------------------------------- generated parts of guide pages

    def _directive_functionals(self, page, arguments):
        """The functionals PyFock evaluates itself, from the tables of ``pyfock.XC.xcfunc_handler``."""
        module = 'pyfock.XC.xcfunc_handler'
        constant = lambda name: self.package.constant(module, name)
        aliases, implemented = constant('_ALIAS_TO_IDS'), constant('_IMPLEMENTED_IDS')
        families, data = constant('_FUNCTIONAL_FAMILY'), constant('_FUNCTIONAL_DATA')
        hybrids, separated = constant('_HYBRID_FUNCTIONALS'), constant('_RANGE_SEPARATED_HYBRIDS')
        nonlocal_parts = constant('_NONLOCAL_CORRELATION')
        names = {}
        for name, ids in aliases.items():
            if all(i in implemented for i in ids):
                names.setdefault(tuple(ids), []).append(name)
        classes = {'LDA': [], 'GGA': [], 'Meta-GGA': [], 'Global hybrid': [], 'Range-separated hybrid': []}
        for ids, spellings in names.items():
            family = max(families.get(i, 1) for i in ids)
            exchange, kind = '', {1: 'LDA', 2: 'GGA', 4: 'Meta-GGA'}.get(family, 'Meta-GGA')
            if ids[0] in separated:
                short, long, omega = separated[ids[0]][:3]
                kind = 'Range-separated hybrid'
                exchange = f'{100 * short:.4g} % near, {100 * (short + long):.4g} % far, ω = {omega}'
            elif ids[0] in hybrids:
                kind, exchange = 'Global hybrid', f'{100 * hybrids[ids[0]][0]:.4g} %'
            nonlocal_part = next((nonlocal_parts[i][0] for i in ids if i in nonlocal_parts), '')
            nonlocal_part = {'vv10': 'VV10', 'rvv10': 'rVV10'}.get(nonlocal_part, '')
            spellings = sorted(spellings, key=lambda s: ('_' in s or '+' in s, '-' not in s, spellings.index(s)))
            variants = [s for s in spellings[1:] if re.sub(r'[-_+]', '', s) != re.sub(r'[-_+]', '', spellings[0])]
            libxc = ', '.join(str(i) for i in ids if i < 900000) if all(i < 900000 for i in ids) else 'none'
            references = '; '.join(dict.fromkeys(data[i][1].rstrip('.') for i in ids if i in data))
            classes[kind].append((spellings[0], variants, exchange, nonlocal_part, libxc, references))
        out = []
        for kind, rows in classes.items():
            hybrid = 'hybrid' in kind.lower()
            has_nonlocal = any(row[3] for row in rows)
            head = '<th>Name</th>' + ('<th>Exact exchange</th>' if hybrid else '') \
                + ('<th>Nonlocal</th>' if has_nonlocal else '') + '<th>LibXC numbers</th><th>Reference</th>'
            body = []
            for name, variants, exchange, nonlocal_part, libxc, references in rows:
                also = f' <small>also {", ".join(variants)}</small>' if variants else ''
                body.append(f'<tr><td><code>{name}</code>{also}</td>' + (f'<td>{exchange}</td>' if hybrid else '')
                            + (f'<td>{nonlocal_part}</td>' if has_nonlocal else '')
                            + f'<td>{libxc}</td><td class="fine">{html.escape(references)}</td></tr>')
            anchor = re.sub(r'\W+', '-', kind.lower())
            out.append(f'<h3 id="{anchor}">{kind}</h3><div class="table"><table class="filterable"><thead><tr>{head}'
                       f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>')
        return '\n'.join(out)

    def _directive_basis_sets(self, page, arguments):
        """The basis sets that ``Basis.load`` finds, with the elements each of them covers."""
        rows = []
        for path in sorted((self.root / 'pyfock/BasisSets').glob('*.1.tm'), key=lambda p: p.name.lower()):
            text = path.read_text(encoding='utf-8', errors='replace')
            blocks = re.split(r'^\$ecp\b', text, maxsplit=1, flags=re.M | re.I)
            elements = _elements(blocks[0])
            cores = _elements(blocks[1]) if len(blocks) > 1 else []
            name = path.name[:-len('.1.tm')].replace('_st_', '*')
            kind = 'fitting' if re.search(r'(fit|optri|dgauss-a|-ri$|admm)', name) else 'orbital'
            rows.append(f'<tr data-elements="{" ".join(elements)}" data-kind="{kind}"><td><code>{html.escape(name)}</code>'
                        f'</td><td>{kind}</td><td>{_element_ranges(elements)}</td><td>{_element_ranges(cores)}</td></tr>')
        return (f'<div class="finder"><label>Name or element <input type="search" data-filter="basis-table" '
                f'placeholder="def2, cc-pv, Fe"></label><span class="count" data-count="basis-table">{len(rows)} '
                f'basis sets</span></div>'
                f'<div class="table tall"><table id="basis-table"><thead><tr><th>Name</th><th>Kind</th><th>Elements</th>'
                f'<th>With ECP</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')

    def _directive_tests(self, page, arguments):
        return ''

    # ---------------------------------------------------------------- examples

    def _build_examples(self):
        files = self.output_files
        groups = {}
        for example in self.examples:
            page = self.pages[example['path']]
            renderer = self._renderer(page)
            intro, code = _split_script((self.root / page.source).read_text(encoding='utf-8'))
            title = html.escape(example['title'])
            body = [f'<p class="kicker">{example["number"]}</p><h1>{title}</h1>']
            facts = []
            if example['needs']:
                facts.append(('Needs', renderer.inline(example['needs'])))
            guide = [f'<a href="{renderer.relative(p)}">{html.escape(self.pages[p].short)}</a>'
                     for p in dict.fromkeys(example['guide'])]
            if guide:
                facts.append(('Explained in', ', '.join(guide)))
            script = f'{example["name"]}.py'
            files[f'examples/files/{script}'] = self.root / page.source
            downloads = [f'<a href="files/{script}" download>{script}</a>']
            for name in dict.fromkeys(re.findall(r"[\w-]+\.(?:xyz|dat)\b", code)):
                if (self.root / 'examples' / name).exists():
                    files[f'examples/files/{name}'] = self.root / 'examples' / name
                    downloads.append(f'<a href="files/{name}" download>{name}</a>')
            facts.append(('Files', ', '.join(downloads)))
            body.append('<dl class="facts">' + ''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in facts)
                        + '</dl>')
            body.append(renderer.render(intro))
            body.append(code_block(code, 'python'))
            if example['gpu']:
                gpu = self.root / 'examples/gpu' / example['gpu']
                files[f'examples/files/{example["gpu"]}'] = gpu
                intro, code = _split_script(gpu.read_text(encoding='utf-8'))
                body.append('<h2 id="on-a-gpu">On a GPU</h2>')
                body.append(renderer.render(intro))
                body.append(code_block(code, 'python'))
                body.append(f'<p><a href="files/{example["gpu"]}" download>{example["gpu"]}</a> reads the geometries '
                            'from the folder above it, as in the repository.</p>')
                page.toc = [(2, 'on-a-gpu', 'On a GPU')]
            page.body = '\n'.join(body)
            page.summary = plain(renderer.inline(intro.split('\n\n')[0]))
            groups.setdefault(example['group'], []).append(example)

        page = self.pages['examples/index.html']
        body = ['<h1>Examples</h1>',
                '<p class="summary">Short scripts, one feature each, in the order of a course. Download the script and '
                'the geometry it reads, or clone the repository and run them in <code>examples/</code>.</p>',
                f'<div class="finder"><label>Filter <input type="search" data-filter="example-list" '
                f'placeholder="gradient, B3LYP, ase"></label><label class="check"><input type="checkbox" '
                f'data-only="example-list" value="gpu"> with a GPU version</label>'
                f'<span class="count" data-count="example-list">{len(self.examples)} examples</span></div>',
                '<div id="example-list">']
        for group, examples in groups.items():
            anchor = re.sub(r'\W+', '-', group.lower()).strip('-')
            page.toc.append((2, anchor, html.escape(group)))
            body.append(f'<section class="filter-group"><h2 id="{anchor}">{html.escape(group)}</h2><ul class="examples">')
            for example in examples:
                script = (self.root / 'examples' / (example['name'] + '.py')).read_text(encoding='utf-8')
                words = ' '.join(sorted(set(re.findall(r'[A-Za-z][\w-]{2,}', script)), key=lambda w: (w.lower(), w)))
                chips = ''.join(f'<span class="chip">{c}</span>' for c in
                                (['GPU'] if example['gpu'] else [])
                                + [plain(Markdown().inline(n)) for n in example['needs'].split(',') if n.strip()])
                body.append(f'<li data-text="{html.escape(words)}" data-flags="{"gpu" if example["gpu"] else ""}">'
                            f'<span class="number">{example["number"][2:]}</span>'
                            f'<a href="{example["name"]}.html">{html.escape(example["title"])}</a>{chips}</li>')
            body.append('</ul></section>')
        body.append('</div>')
        page.body = '\n'.join(body)

    # ---------------------------------------------------------------- API reference

    def _build_api(self):
        overview = ['<h1>API reference</h1>',
                    '<p class="summary">Every class and function meant for scripts, generated from the docstrings of '
                    f'PyFock {self.version}. Looking for one setting? Try <a href="settings.html">All names A–Z</a> or '
                    'the search.</p>']
        for group, _ in self.contents['api']:
            anchor = re.sub(r'\W+', '-', group.lower()).strip('-')
            self.pages['api/index.html'].toc.append((2, anchor, html.escape(group)))
            overview.append(f'<h2 id="{anchor}">{html.escape(group)}</h2><dl class="names">')
            for page in [p for p in self.pages.values() if p.area == 'api' and p.group == group]:
                single = len(page.objects) == 1 and not isinstance(page.objects[0][1], Function)
                renderer = self._renderer(page, emphasis=False, allow_html=False,
                                          context=page.objects[0][1].name if page.objects else 'DFT')
                body = [f'<h1>{html.escape(page.title)}</h1>']
                for name, found in page.objects:
                    if isinstance(found, Class):
                        body.append(self._class(page, name, found, renderer))
                    elif isinstance(found, Module):
                        body.append(self._module(page, name, found, renderer))
                    else:
                        page.toc.append((2, found.name, f'<code>{found.name}</code>'))
                        body.append(self._function(found, renderer, prefix=name.rpartition('.')[0].replace('pyfock.', '') + '.'))
                page.body = '\n'.join(body)
                file = posixpath.basename(page.path)
                if single:
                    summary = docstrings.Docstring(page.objects[0][1].doc).summary
                    page.summary = plain(renderer.inline(docstrings.to_markdown(summary)))
                    overview.append(f'<dt><a href="{file}"><code>{html.escape(page.title)}</code></a></dt>'
                                    f'<dd>{html.escape(page.summary)}</dd>')
                else:
                    names = ', '.join(f'<a href="{file}#{found.name}"><code>{found.name}</code></a>'
                                      for _, found in page.objects)
                    overview.append(f'<dt><a href="{file}">{html.escape(page.title)}</a></dt><dd>{names}</dd>')
            overview.append('</dl>')
        self.pages['api/index.html'].body = '\n'.join(overview)
        self._build_names()

    def _build_names(self):
        letters = {}
        for name, address in self.api.items():
            if address.startswith('api/'):
                owner, _, short = name.rpartition('.')
                letters.setdefault(short[0].upper(), {}).setdefault((short.lower(), short), {})[address] = owner
        page = self.pages['api/settings.html']
        body = ['<h1>All names A–Z</h1>',
                '<p class="summary">Every setting, result, method and function of the API reference, with the class or '
                'module it belongs to.</p>',
                '<div class="finder"><label>Filter <input type="search" data-filter="name-list" '
                'placeholder="memory, grid, spin"></label></div>', '<div id="name-list">']
        for letter in sorted(letters):
            page.toc.append((2, 'letter-' + letter.lower(), letter))
            body.append(f'<section class="filter-group"><h2 id="letter-{letter.lower()}">{letter}</h2><ul class="az">')
            for (_, short), places in sorted(letters[letter].items()):
                links = ', '.join(f'<a href="{posixpath.relpath(a, "api")}">{html.escape(o or "pyfock")}</a>'
                                  for a, o in places.items())
                body.append(f'<li><code>{html.escape(short)}</code> {links}</li>')
            body.append('</ul></section>')
        page.body = '\n'.join(body + ['</div>'])

    def _doc(self, text, renderer):
        return renderer.render(docstrings.to_markdown(text)) if text else ''

    def _sections(self, doc, renderer, skip=()):
        out = []
        for key, content in doc.sections:
            if key in skip or not content:
                continue
            title = key[0].upper() + key[1:]
            if isinstance(content, list):
                body = self._fields(content, renderer)
            elif key == 'examples':
                body = renderer.render(docstrings.example_to_markdown(content))
            else:
                body = self._doc(content, renderer)
            out.append(f'<h4>{html.escape(title)}</h4>{body}')
        return ''.join(out)

    def _fields(self, fields, renderer):
        out = []
        for field in fields:
            kind = f' <span class="type">{html.escape(field.kind)}</span>' if field.kind else ''
            out.append(f'<dt><code>{html.escape(field.name)}</code>{kind}</dt><dd>{self._doc(field.text, renderer)}</dd>')
        return f'<dl class="fields">{"".join(out)}</dl>'

    def _signature(self, function, prefix=''):
        parameters = []
        for p in function.parameters:
            text = html.escape(p.name)
            if p.default is not None:
                text += f'=<span class="default">{html.escape(p.default)}</span>'
            parameters.append(f'<span class="param">{text}</span>')
        return (f'<code class="signature"><span class="prefix">{html.escape(prefix)}</span><b>{function.name}</b>('
                + ', '.join(parameters) + ')</code>')

    def _parameters(self, function, fields, renderer, anchors=False):
        """The parameters in the order of the signature, with the default of each and what the docstring says."""
        documented = {}
        for field in fields:
            for name in re.split(r'\s*,\s*', field.name):
                documented[name.lstrip('*')] = field
        out, shown = [], set()
        for p in function.parameters:
            field = documented.get(p.name.lstrip('*'))
            if p.name == '*' or (field is not None and id(field) in shown):
                continue
            if field is not None:
                shown.add(id(field))
            name = field.name if field is not None else p.name
            kind = field.kind if field is not None and field.kind else (p.annotation or '')
            kind = re.sub(r',?\s*\b(optional|default\s*[=:]?\s*[\w.\'"-]+)', '', kind).strip(' ,')
            details = f' <span class="type">{html.escape(kind)}</span>' if kind else ''
            if p.default is not None:
                details += f' <span class="default">default {html.escape(p.default)}</span>'
            anchor = f' id="arg-{p.name}"' if anchors else ''
            text = self._doc(field.text, renderer) if field is not None else ''
            out.append(f'<dt{anchor}><code>{html.escape(name)}</code>{details}</dt><dd>{text}</dd>')
        return f'<dl class="fields">{"".join(out)}</dl>' if out else ''

    def _function(self, function, renderer, prefix='', level=2):
        doc = docstrings.Docstring(function.doc)
        fields = doc.section('parameters')
        parts = [f'<section class="entry" id="{function.name}"><h{level} class="name">{self._signature(function, prefix)}'
                 f'<a class="source" href="{self._source_link(function.module, function.line)}">source</a></h{level}>',
                 self._doc(doc.text, renderer) or '<p class="missing">No description yet.</p>']
        if fields:
            parts.append('<h4>Parameters</h4>' + self._parameters(function, fields, renderer))
        parts.append(self._sections(doc, renderer, skip=('parameters',)))
        return ''.join(parts) + '</section>'

    def _module(self, page, name, module, renderer, internal=False):
        doc = docstrings.Docstring(module.doc)
        parts = []
        if not internal:
            parts.append(code_block(f'from pyfock import {name.rpartition(".")[2]}', 'python', css_class='import'))
        parts.append(self._doc(doc.text, renderer) + self._sections(doc, renderer))
        for item in _public(module):
            page.toc.append((2, item.name, f'<code>{item.name}</code>'))
            if isinstance(item, Class):
                parts.append(f'<section class="entry" id="{item.name}"><h2 class="name"><code>{item.name}</code></h2>'
                             + self._class(page, f'{name}.{item.name}', item, renderer, nested=True) + '</section>')
            else:
                parts.append(self._function(item, renderer, prefix=name.replace('pyfock.', '') + '.'))
        return '\n'.join(parts)

    def _class(self, page, name, found, renderer, nested=False):
        doc = docstrings.Docstring(found.doc)
        init = docstrings.Docstring(found.init.doc if found.init else '')
        in_class_doc = {n: f for f in doc.section('attributes') for n in re.split(r'\s*,\s*', f.name)}
        parts = []
        if not nested:
            module = name.rpartition('.')[0]
            parts.append(code_block(f'from {module} import {found.name}', 'python', css_class='import'))
        parts.append(self._doc(doc.text, renderer))
        examples = doc.section('examples')
        if examples:
            parts.append(renderer.render(docstrings.example_to_markdown(examples)))
        if found.init:
            fields = doc.section('parameters') + init.section('parameters')
            known = {n.lstrip('*') for f in fields for n in re.split(r'\s*,\s*', f.name)}
            by_name = {a.name: a for a in found.attributes if a.doc}
            for p in found.init.parameters:            # a parameter without text gets that of the attribute
                if p.name not in known and p.name in by_name:
                    fields.append(docstrings.Field(p.name, '', by_name[p.name].doc))
            heading = 'Creating the object' if not nested else 'Arguments'
            anchor = 'create' if not nested else f'{found.name}-create'
            if not nested:
                page.toc.append((2, anchor, heading))
            parts.append(f'<h2 id="{anchor}">{heading}</h2><p>{self._signature(_renamed(found.init, found.name))}</p>'
                         + self._parameters(found.init, fields, renderer, anchors=not nested))
        rest = self._sections(doc, renderer, skip=('parameters', 'attributes', 'examples'))
        if rest:
            parts.append(rest)
        if nested:
            return '\n'.join(parts)

        # the methods for users first (the line `Methods` of settings_groups.txt), the others after the attributes
        listed = next((names for title, names in self.groups.get(found.name, []) if title == 'Methods'), [])
        for missing in [n for n in listed if n not in {m.name for m in found.methods}]:
            self.problems.append(f'settings_groups.txt: {found.name}.{missing} is not a method')
        first = [m for n in listed for m in found.methods if m.name == n]
        further = [m for m in found.methods if m not in first]

        def methods(anchor, title, selected, contents=True):
            if not selected:
                return
            page.toc.append((2, anchor, title))
            parts.append(f'<h2 id="{anchor}">{title}</h2>')
            for method in selected:
                if contents:
                    page.toc.append((3, method.name, f'<code>{method.name}</code>'))
                parts.append(self._function(method, renderer, prefix=f'{found.name}.' if method.static else '.', level=3))

        methods('methods', 'Methods', first)

        for attribute in found.attributes:
            if not attribute.doc and attribute.name in in_class_doc:
                attribute.doc = in_class_doc[attribute.name].text
        defaults = {p.name: p.default for p in (found.init.parameters if found.init else [])}
        documented = [a for a in found.attributes if a.doc]
        silent = [a.name for a in found.attributes if not a.doc]
        by_name = {a.name: a for a in documented}
        groups, placed = [], set()
        for title, names in self.groups.get(found.name, []):
            if title == 'Methods':
                continue
            for missing in [n for n in names if n not in by_name]:
                self.problems.append(f'settings_groups.txt: {found.name}.{missing} is not a documented attribute')
            groups.append((title, [by_name[n] for n in names if n in by_name]))
            placed.update(names)
        remaining = [a for a in documented if a.name not in placed]
        if remaining:
            groups.append(('Other settings and results' if groups else 'Attributes', remaining))
        if documented:
            parts.append('<div class="finder"><label>Find an attribute <input type="search" data-filter="attributes" '
                         f'placeholder="type a name or a word"></label><span class="count" data-count="attributes">'
                         f'{len(documented)} attributes</span></div><div id="attributes">')
            for title, attributes in groups:
                anchor = 'group-' + re.sub(r'\W+', '-', title.lower()).strip('-')
                page.toc.append((2, anchor, html.escape(title)))
                parts.append(f'<section class="filter-group"><h2 id="{anchor}">{html.escape(title)}</h2>')
                parts += [self._attribute(a, defaults, renderer) for a in attributes]
                parts.append('</section>')
            parts.append('</div>')
        methods('further-methods' if first else 'methods', 'Further methods' if first else 'Methods', further,
                contents=not first)
        if silent:
            parts.append('<details class="silent"><summary>Attributes without a description</summary><p>'
                         + ', '.join(f'<code>{html.escape(n)}</code>' for n in silent) + '</p></details>')
        parts.append(f'<p class="definition">Defined in <a href="{self._source_link(found.module, found.line)}">'
                     f'{html.escape(found.module)}</a></p>')
        return '\n'.join(parts)

    def _attribute(self, attribute, defaults, renderer):
        text, kind = attribute.doc, ''
        match = re.match(r'^([\w.,()\[\] ]{2,60}):\s+(.*)$', text, re.S)
        if match and re.match(r'^(int|str|list|bool|float|numpy|np|dict|tuple|Basis|Mol)\b', text):
            kind, text = match.group(1), match.group(2)
        match = re.search(r'\n\s*Type:\s*(.*)$', text)
        if match:
            kind, text = match.group(1), text[:match.start()]
        value = attribute.value
        if value in defaults:
            value = defaults[value]
        elif value is None or not re.match(r"^(None|True|False|-?[\d.]+(e-?\d+)?|'[^']*'|\[\]|\{\})$", value):
            value = None
        details = f' <span class="type">{html.escape(kind)}</span>' if kind else ''
        if value is not None and value not in ('[]', '{}', 'None', "''"):
            details += f' <span class="default">default {html.escape(value)}</span>'
        return (f'<div class="attribute" id="{attribute.name}"><p class="name"><a href="#{attribute.name}"><code>'
                f'{attribute.name}</code></a>{details}</p>{self._doc(text, renderer)}</div>')

    # ---------------------------------------------------------------- source reference

    def _build_source_reference(self):
        packages = {}
        for name, module in self.package.modules.items():
            page = self.pages[f'developers/source/{name}.html']
            renderer = self._renderer(page, emphasis=False, allow_html=False)
            doc = docstrings.Docstring(module.doc)
            path = module.path.relative_to(self.root).as_posix()
            page.source_file = path
            body = [f'<h1><code>{html.escape(name)}</code></h1>',
                    f'<p><a href="{self.repository}/blob/main/{path}">{path}</a></p>',
                    self._doc(doc.text, renderer) + self._sections(doc, renderer)]
            silent = []
            for item in list(module.classes.values()) + list(module.functions.values()):
                public = next((a for a in (self.api.get(name.replace('pyfock.', '') + '.' + item.name),
                                           self.api.get(item.name)) if a and a.startswith('api/')), None)
                if isinstance(item, Class) and public:
                    body.append(f'<section class="entry" id="{item.name}"><h2 class="name"><code>{item.name}</code></h2>'
                                f'<p>See the <a href="{renderer.relative(public)}">API reference</a>.</p></section>')
                elif isinstance(item, Class):
                    body.append(f'<section class="entry" id="{item.name}"><h2 class="name"><code>{item.name}</code></h2>'
                                + self._class(page, f'{name}.{item.name}', item, renderer, nested=True) + '</section>')
                elif item.doc:
                    body.append(self._function(item, renderer))
                else:
                    silent.append(item)
                    continue
                page.toc.append((2, item.name, f'<code>{item.name}</code>'))
            if silent:
                body.append('<h2 id="other-functions">Functions without a docstring</h2><ul class="plain">' + ''.join(
                    f'<li id="{f.name}"><a href="{self._source_link(f.module, f.line)}"><code>{f.name}</code></a></li>'
                    for f in silent) + '</ul>')
            page.body = '\n'.join(body)
            summary = plain(renderer.inline(docstrings.to_markdown(doc.summary)))
            if not summary:             # a module that holds one function: the summary of that function
                main = module.functions.get(name.rpartition('.')[2]) or module.classes.get(name.rpartition('.')[2])
                summary = plain(renderer.inline(docstrings.to_markdown(docstrings.Docstring(main.doc).summary))) if main else ''
            page.summary = summary
            package = 'pyfock' if name.count('.') < 2 and name not in ('pyfock.Integrals', 'pyfock.XC', 'pyfock.Utils') \
                else '.'.join(name.split('.')[:2])
            packages.setdefault(package, []).append((name, summary))
        page = self.pages['developers/source/index.html']
        body = ['<h1>Source reference</h1>',
                f'<p class="summary">All {len(self.package.modules)} modules of the package with their internal '
                'functions, generated from the docstrings. What is meant for scripts is in the '
                '<a href="../../api/index.html">API reference</a>.</p>',
                '<div class="finder"><label>Filter <input type="search" data-filter="module-list" '
                'placeholder="df_algo12, exchange, cupy"></label></div><div id="module-list">']
        for package, modules in packages.items():
            anchor = package.replace('.', '-').lower()
            page.toc.append((2, anchor, f'<code>{package}</code>'))
            body.append(f'<section class="filter-group"><h2 id="{anchor}"><code>{package}</code></h2><ul class="modules">')
            body += [f'<li><a href="{name}.html"><code>{name.rpartition(".")[2]}</code></a> {html.escape(summary)}</li>'
                     for name, summary in modules]
            body.append('</ul></section>')
        page.body = '\n'.join(body + ['</div>'])

    # ---------------------------------------------------------------- output

    def _navigation(self, page):
        """The contents of the area the page belongs to."""
        base = posixpath.dirname(page.path) or '.'
        relative = lambda path: posixpath.relpath(path, base)
        groups = {}
        for other in self.pages.values():
            if other.area == page.area and other.group and not other.path.startswith('developers/source/'):
                groups.setdefault(other.group, []).append(other)
        out = []
        top = {'examples': [('examples/index.html', 'All examples')],
               'api': [('api/index.html', 'Overview'), ('api/settings.html', 'All names A–Z')]}.get(page.area, [])
        if top:
            out.append('<ul class="top">' + ''.join(
                f'<li><a href="{relative(p)}"{" aria-current=page" if p == page.path else ""}>{t}</a></li>'
                for p, t in top) + '</ul>')
        single = page.area in ('guide',)
        for group, pages in groups.items():
            here = any(p is page for p in pages)
            opened = ' open' if here or single or page.path.endswith('index.html') or page.area == 'api' else ''
            items = ''.join(f'<li><a href="{relative(p.path)}"{" aria-current=page" if p is page else ""}>'
                            f'{html.escape(p.short)}</a></li>' for p in pages)
            out.append(f'<details{opened}><summary>{html.escape(group)}</summary><ul>{items}</ul></details>')
        if page.area == 'developers':
            current = page.path.startswith('developers/source/')
            out.append(f'<ul class="top"><li><a href="{relative("developers/source/index.html")}"'
                       f'{" aria-current=page" if current else ""}>Source reference</a></li></ul>')
        return '\n'.join(out)

    def _neighbours(self, page):
        order = [p for p in self.pages.values() if p.area == page.area and p.group
                 and not p.path.startswith('developers/source/')]
        if page not in order or page.area == 'api':
            return ''
        i, base = order.index(page), posixpath.dirname(page.path)
        out = []
        if i > 0:
            out.append(f'<a rel="prev" href="{posixpath.relpath(order[i - 1].path, base)}"><span>Previous</span>'
                       f'{html.escape(order[i - 1].short)}</a>')
        if i + 1 < len(order):
            out.append(f'<a rel="next" href="{posixpath.relpath(order[i + 1].path, base)}"><span>Next</span>'
                       f'{html.escape(order[i + 1].short)}</a>')
        return f'<nav class="neighbours" aria-label="Neighbouring pages">{"".join(out)}</nav>'

    def _write(self):
        if self.output.exists():
            shutil.rmtree(self.output)
        self.output.mkdir(parents=True)
        shutil.copytree(self.docs / 'theme', self.output / 'assets',
                        ignore=shutil.ignore_patterns('*.html', '.DS_Store'))
        if (self.docs / 'images').is_dir():
            shutil.copytree(self.docs / 'images', self.output / 'assets/images',
                            ignore=shutil.ignore_patterns('.DS_Store'))
        for target, source in self.output_files.items():
            (self.output / target).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, self.output / target)
        template = (self.docs / 'theme/page.html').read_text(encoding='utf-8')
        logo = re.sub(r'<\?xml.*?\?>|<!--.*?-->', '', (self.docs / 'theme/logo.svg').read_text(encoding='utf-8'),
                      flags=re.S).strip()

        home = Page('index.html', 'PyFock documentation', 'home')
        home.body = self._renderer(home)._html((self.docs / 'theme/home.html').read_text(encoding='utf-8'))
        first = self.pages['guide/first-calculation.html'].text
        script = re.search(r'```python title="water.py"\n(.*?)\n```', first, re.S).group(1)
        home.body = home.body.replace('{{first}}', code_block(script, 'python'))
        self.pages = {'index.html': home, **self.pages}

        index = [entry for page in self.pages.values() if page.area != 'home' for entry in _search_entries(page)]
        _write_text(self.output / 'assets/search-index.js', 'window.PYFOCK_SEARCH = '
                    + json.dumps(index, ensure_ascii=False, separators=(',', ':')) + ';\n')
        # The pages ask for style.css?v=<stamp>, so that no browser or cache combines new pages with old files.
        stamp = hashlib.sha256(b''.join((self.output / 'assets' / name).read_bytes() for name in (
            'icon.svg', 'style.css', 'site.js', 'search-index.js'))).hexdigest()[:8]
        for page in self.pages.values():
            depth = page.path.count('/')
            root = '../' * depth
            toc = ''.join(f'<li class="level-{level}"><a href="#{anchor}">{re.sub(r"</?a[^>]*>", "", content)}</a></li>'
                          for level, anchor, content in page.toc)
            values = {
                'root': root,
                'area': page.area,
                'title': html.escape(page.title + ('' if page.area == 'home' else ' – PyFock documentation')),
                'description': html.escape(page.summary[:200] or 'Documentation of PyFock, a quantum chemistry package '
                                           'in Python for CPUs and GPUs.'),
                'version': self.version,
                'logo': logo,
                'repository': self.repository,
                'website': WEBSITE,
                'gui': GUI,
                'stamp': stamp,
                'tabs': ''.join(
                    f'<a class="tab on-{area}" href="{root}{self._first(area)}"'
                    f'{" aria-current=true" if area == page.area else ""}>{title}</a>' for area, title in AREAS.items()),
                'navigation': self._navigation(page) if page.area != 'home' else '',
                'body': page.body,
                'neighbours': self._neighbours(page),
                'toc': f'<p>On this page</p><ul>{toc}</ul>' if len(page.toc) > 1 else '',
                'edit': (f'<a href="{self.repository}/blob/main/{page.source}">Source of this page</a>'
                         if page.source else ''),
            }
            text = re.sub(r'\{\{(\w+)\}\}', lambda m: values[m.group(1)], template)
            target = self.output / page.path
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_text(target, text)
        self._write_redirects()
        self._write_plain_text()

    def _first(self, area):
        if area == 'guide':
            return next(p.path for p in self.pages.values() if p.area == 'guide')
        if area == 'developers':
            return next(p.path for p in self.pages.values() if p.area == 'developers')
        return f'{area}/index.html'

    def _write_redirects(self):
        """The addresses of the previous documentation (one page per module below pyfock/) lead to the new pages."""
        old = {'pyfock.html': 'api/index.html'}
        for name, path in self.modules.items():
            if name != 'pyfock':
                public = self.api.get(name.replace('pyfock.', '', 1), path)
                old[name.replace('.', '/') + '.html'] = public
        for source, target in old.items():
            address = posixpath.relpath(target.split('#')[0], posixpath.dirname(source) or '.') \
                + ('#' + target.split('#')[1] if '#' in target else '')
            _write_text(self.output / source, '<!doctype html><meta charset="utf-8"><title>Moved</title>'
                        f'<meta http-equiv="refresh" content="0; url={address}"><link rel="canonical" href="{address}">'
                        f'<p>This page has moved to <a href="{address}">{address}</a>.</p>\n')

    def _write_plain_text(self):
        """llms.txt, the list of all pages for programs, and the Markdown source next to every page written in it."""
        lines = ['# PyFock', '', '> Quantum chemistry in Python for CPUs and GPUs: Kohn-Sham DFT and Hartree-Fock with '
                 'Gaussian basis functions, forces, embedding and subsystem DFT. MIT license.', '',
                 f'Version {self.version}. Source: {self.repository}. The pages below are Markdown files next to the HTML '
                 'pages of the same name.', '']
        for area, title in (('guide', 'User guide'), ('examples', 'Examples'), ('api', 'API reference (HTML)'),
                            ('developers', 'Developer documentation')):
            lines += [f'## {title}', '']
            for page in self.pages.values():
                if page.area != area or page.path.startswith('developers/source/'):
                    continue
                address = page.path
                if hasattr(page, 'text'):
                    address = page.path[:-5] + '.md'
                    _write_text(self.output / address, f'# {page.title}\n\n' * (not page.text.lstrip().startswith('# '))
                                + page.text.lstrip())
                elif area == 'examples' and page.source:
                    address = 'examples/files/' + posixpath.basename(page.source)
                summary = f': {plain(page.summary)}' if page.summary else ''
                lines.append(f'- [{page.title}]({address}){summary}')
            lines.append('')
        _write_text(self.output / 'llms.txt', '\n'.join(lines))

    # ---------------------------------------------------------------- checks

    def _check(self):
        """Every link and every anchor of the finished site must exist."""
        anchors, links = {}, []
        for path in self.output.rglob('*.html'):
            text = path.read_text(encoding='utf-8')
            name = path.relative_to(self.output).as_posix()
            anchors[name] = set(re.findall(r'\bid="([^"]+)"', text))
            links += [(name, html.unescape(url)) for url in re.findall(r'\b(?:href|src)="([^"]*)"', text)]
        # README.md is read on GitHub and PyPI and therefore links to the published site
        readme = (self.root / 'README.md').read_text(encoding='utf-8')
        links += [('README.md', url) for url in re.findall(re.escape(ADDRESS) + r'/([^)\s"]+)', readme)]
        for name, url in sorted(set(links)):
            if re.match(r'^(https?:|mailto:|data:)', url):
                continue
            target, _, anchor = url.partition('#')
            target = target.partition('?')[0]
            path = posixpath.normpath(posixpath.join(posixpath.dirname(name), target)) if target else name
            if not (self.output / path).exists():
                self.problems.append(f'{name}: link to {url}, which does not exist')
            elif anchor and path in anchors and anchor not in anchors[path]:
                self.problems.append(f'{name}: link to {url}, which has no such section')


# -------------------------------------------------------------------- helpers

def _write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as file:
        file.write(text)


def _read_contents(path):
    """``[area]`` lines, ``== Group`` lines and one page per line; ``#`` starts a comment."""
    areas, entries = {}, None
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('['):
            areas[line.strip('[]')] = groups = []
        elif line.startswith('=='):
            entries = []
            groups.append((line.strip('= '), entries))
        else:
            entries.append(line)
    return areas


def _read_groups(path):
    classes = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        if not line.startswith(' '):
            classes[line.strip()] = groups = []
        elif ':' in line:
            title, names = line.split(':', 1)
            groups.append((title.strip(), [n.strip() for n in names.split(',') if n.strip()]))
        else:
            groups[-1][1].extend(n.strip() for n in line.split(',') if n.strip())
    return classes


def _front_matter(text):
    """``key: value`` lines between two ``---`` lines at the top of a Markdown file."""
    match = re.match(r'^---\n(.*?)\n---\n', text.replace('\r\n', '\n'), re.S)
    if not match:
        return {}, text.replace('\r\n', '\n')
    options = {}
    for line in match.group(1).split('\n'):
        key, _, value = line.partition(':')
        options[key.strip()] = value.strip()
    return options, text.replace('\r\n', '\n')[match.end():]


def _read_examples(folder):
    """The tables of ``examples/README.md``: file, title, what it needs, and the GPU version that mirrors it."""
    examples, group, gpu = [], '', {}
    for line in (folder / 'README.md').read_text(encoding='utf-8').splitlines():
        if line.startswith('## '):
            group = line[3:].strip()
        match = re.match(r'^\|\s*\[(gpu/)?(ex\d+)[^\]]*\]\(([^)]+)\)\s*\|(.*)\|\s*$', line)
        if not match:
            continue
        cells = [c.strip() for c in match.group(4).split('|')]
        if match.group(1):
            gpu[match.group(2)] = posixpath.basename(match.group(3))
            continue
        examples.append({'number': match.group(2), 'name': match.group(3)[:-3], 'group': group,
                         'title': plain(Markdown().inline(cells[0])), 'needs': cells[1] if len(cells) > 1 else '',
                         'gpu': None, 'guide': []})
    for example in examples:
        example['gpu'] = gpu.get(example['number'])
    return examples


def _split_script(text):
    """The comment or docstring at the top of a script, as text, and the code below it."""
    text = text.replace('\r\n', '\n').strip('\n')
    match = re.match(r'^(?:"""|\'\'\')(.*?)(?:"""|\'\'\')\n*(.*)$', text, re.S)
    if match:
        return match.group(1).strip(), match.group(2).strip('\n')
    lines = text.split('\n')
    k = 0
    while k < len(lines) and lines[k].startswith('#'):
        k += 1
    intro = [re.sub(r'^# ?', '', line) for line in lines[:k]]
    if len(intro) > 1 and intro[1].strip():
        intro.insert(1, '')                 # the first line is a title of its own
    intro = [('    ' + line if line.startswith('  ') and not line.startswith('    ') else line) for line in intro]
    text = []
    for i, line in enumerate(intro):        # an indented list in the comment is shown as it is written
        if line.startswith('    ') and i and intro[i - 1].strip() and not intro[i - 1].startswith('    '):
            text.append('')
        text.append(line)
    return '\n'.join(text).strip(), '\n'.join(lines[k:]).strip('\n')


def _public(module):
    """What a module offers: ``__all__`` in its order, or every documented name without a leading underscore."""
    items = {**module.classes, **module.functions}
    if module.exports:
        return [items[n] for n in module.exports if n in items]
    return sorted((i for i in items.values() if not i.name.startswith('_') and i.doc), key=lambda i: i.line)


def _renamed(function, name):
    copy = Function(name, function.module, function.line, function.parameters, function.doc, function.static)
    return copy


SYMBOLS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y '
           'Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re '
           'Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg '
           'Cn Nh Fl Mc Lv Ts Og').split()


def _elements(text):
    """The elements with a block in a basis set file in the TURBOMOLE format, in the order of the periodic table."""
    found = {m.group(1).capitalize() for m in re.finditer(r'^\s*([a-zA-Z]{1,2})\s+\S+.*\n\s*\*', text, re.M)}
    return [s for s in SYMBOLS if s in found]


def _element_ranges(elements):
    ranges = []
    for symbol in elements:
        number = SYMBOLS.index(symbol)
        if ranges and ranges[-1][1] == number - 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ', '.join(SYMBOLS[a] if a == b else f'{SYMBOLS[a]}–{SYMBOLS[b]}' if b > a + 1
                     else f'{SYMBOLS[a]}, {SYMBOLS[b]}' for a, b in ranges)


def _search_entries(page):
    """One entry per section of a page: [address, title, title of the page, area, text]."""
    if page.path in ('api/settings.html', 'api/index.html', 'examples/index.html', 'developers/source/index.html') \
            or page.path == 'developers/tests-tests.html':
        return []
    body = re.sub(r'<nav.*?</nav>|<button.*?</button>|<a class="(?:anchor|source)".*?</a>', '', page.body, flags=re.S)
    if 'id="basis-table"' in body:          # 500 rows of elements would match everything
        body = re.sub(r'<td>[^<]*</td>', '', body)
    # a space between blocks, so that their words do not run together
    body = re.sub(r'(</(?:p|li|dt|dd|td|th|h\d|div|pre)>|<br>)', r'\1 ', body)
    pieces = re.split(r'<(?=(?:h[23] id=|section class="entry" id=|div class="attribute" id=|dt id=))', body)
    entries = []
    for k, piece in enumerate(pieces):
        anchor = re.match(r'^[^>]*\bid="([^"]+)"', piece)
        if k == 0:
            title, text, address = page.title, plain(piece), page.path
            text = ' '.join([page.summary.replace('`', ''), page.keywords, text])
        elif anchor:
            name = anchor.group(1)
            heading = re.match(r'^h[23][^>]*>(.*?)</h[23]>(.*)$', piece, re.S)
            if heading:
                title, text = plain(heading.group(1)), plain(heading.group(2))
            else:
                title, text = name[4:] if name.startswith('arg-') else name, plain('<' + piece)
            address = f'{page.path}#{name}'
        text = re.sub(r'\s+', ' ', text).strip()
        area = 'source' if page.path.startswith('developers/source/') else page.area
        entries.append([address, title.strip(), page.short, area, text[:1500 if area != 'source' else 400]])
    if page.keywords:
        entries[0].append(page.keywords)
    return entries
