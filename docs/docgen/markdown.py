"""
A small Markdown renderer: what GitHub shows of the files in ``docs/`` is also what the site shows.

Supported: headings, paragraphs, nested lists, task lists, fenced and indented code, tables, block quotes, the alerts
of GitHub (``> [!NOTE]``), horizontal rules, HTML blocks, and in the text code, links, images, bold, italic and a few
inline HTML tags. A line ``{{ name arguments }}`` on its own is replaced by a generated part of the site.
"""

import html
import re

from .highlight import highlight

ALERTS = {'NOTE': 'Note', 'TIP': 'Tip', 'IMPORTANT': 'Important', 'WARNING': 'Careful', 'CAUTION': 'Careful'}

_FENCE = re.compile(r'^( {0,3})(`{3,}|~{3,})\s*([\w+-]*)\s*(.*)$')
_HEADING = re.compile(r'^(#{1,6})\s+(.*?)\s*#*\s*$')
_ITEM = re.compile(r'^( *)([-*+]|\d{1,3}[.)])( +)(.*)$')
_RULE = re.compile(r'^ {0,3}([-*_])( *\1){2,} *$')
_TABLE_RULE = re.compile(r'^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$')
_DIRECTIVE = re.compile(r'^\{\{\s*([\w-]+)\s*(.*?)\s*\}\}$')
_HTML_BLOCK = re.compile(r'^</?(div|p|table|details|summary|figure|img|br|section|ul|ol|a|picture|video|!--)\b|^<!--', re.I)
_INLINE_HTML = re.compile(r'</?(?:sub|sup|br|kbd|b|i|em|strong|span|small)(?:\s[^<>]*)?/?>')
_URL = r'((?:[^()\s]|\([^()\s]*\))*)'
_LINK = re.compile(r'\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(' + _URL + r'(?:\s+"([^"]*)")?\)')
_IMAGE = re.compile(r'!\[([^\[\]]*)\]\(' + _URL + r'(?:\s+"([^"]*)")?\)')


def slugify(text):
    """The anchor GitHub gives a heading, so that links between the Markdown files work in both places."""
    return re.sub(r'[^\w\- ]', '', text.lower().strip()).replace(' ', '-')


def plain(fragment):
    """The text of an HTML fragment."""
    return html.unescape(re.sub(r'<[^>]+>', '', fragment))


class Markdown:
    """
    Parameters
    ----------
    link : callable
        ``link(url)`` returns the address to use for a link or an image of the source.
    code : callable
        ``code(text, in_table)`` returns an address if an inline code span names something documented, else None.
    directive : callable
        ``directive(name, arguments)`` returns the HTML of a ``{{ name arguments }}`` line.
    emphasis : bool
        Whether ``*text*`` and ``_text_`` are italic. Off for docstrings, where they are usually formulas.
    """

    def __init__(self, link=None, code=None, directive=None, emphasis=True, allow_html=True):
        self.link = link or (lambda url: url)
        self.code = code or (lambda text, in_table: None)
        self.directive = directive
        self.emphasis = emphasis
        self.allow_html = allow_html
        self.headings = []      # (level, id, HTML of the text)
        self._ids = {}
        self._in_table = False

    # ---------------------------------------------------------------- blocks

    def render(self, text):
        return self._blocks(text.replace('\r\n', '\n').replace('\t', '    ').split('\n'))

    def _blocks(self, lines, tight=False):
        out = []
        i, n = 0, len(lines)
        while i < n:
            line = lines[i]
            if not line.strip():
                i += 1
                continue

            fence = _FENCE.match(line)
            if fence:
                indent, marks, language, info = fence.groups()
                body = []
                i += 1
                while i < n and not re.match(r'^ {0,3}' + re.escape(marks) + r'\s*$', lines[i]):
                    body.append(lines[i][len(indent):] if lines[i].startswith(indent) else lines[i])
                    i += 1
                i += 1
                title = re.search(r'title="([^"]*)"', info)
                out.append(code_block('\n'.join(body), language, title.group(1) if title else None))
                continue

            heading = _HEADING.match(line)
            if heading:
                out.append(self._heading(len(heading.group(1)), heading.group(2)))
                i += 1
                continue

            directive = _DIRECTIVE.match(line.strip())
            if directive and self.directive:
                out.append(self.directive(directive.group(1), directive.group(2)))
                i += 1
                continue

            if _RULE.match(line):
                out.append('<hr>')
                i += 1
                continue

            if self.allow_html and _HTML_BLOCK.match(line):
                block = []
                while i < n and lines[i].strip():
                    block.append(lines[i])
                    i += 1
                out.append(self._html('\n'.join(block)))
                continue

            if '|' in line and i + 1 < n and '-' in lines[i + 1] and _TABLE_RULE.match(lines[i + 1]):
                rows = [line]
                rule = lines[i + 1]
                i += 2
                while i < n and lines[i].strip() and '|' in lines[i]:
                    rows.append(lines[i])
                    i += 1
                out.append(self._table(rows, rule))
                continue

            if line.lstrip().startswith('>') and len(line) - len(line.lstrip()) <= 3:
                block = []
                while i < n and lines[i].strip() and (lines[i].lstrip().startswith('>') or block):
                    block.append(re.sub(r'^ {0,3}> ?', '', lines[i]))
                    i += 1
                out.append(self._quote(block))
                continue

            if _ITEM.match(line):
                fragment, i = self._list(lines, i)
                out.append(fragment)
                continue

            if line.startswith('    '):
                block = []
                while i < n and (lines[i].startswith('    ') or not lines[i].strip()):
                    block.append(lines[i][4:])
                    i += 1
                out.append(code_block('\n'.join(block).strip('\n'), 'text'))
                continue

            block = [line.strip()]
            i += 1
            while i < n and lines[i].strip() and not self._starts_block(lines, i):
                block.append(lines[i].strip())
                i += 1
            text = self.inline('\n'.join(block))
            out.append(text if tight else f'<p>{text}</p>')
        return '\n'.join(out)

    def _starts_block(self, lines, i):
        line = lines[i]
        if _FENCE.match(line) or _HEADING.match(line) or _RULE.match(line) or line.lstrip().startswith('>'):
            return True
        item = _ITEM.match(line)
        if item and (not item.group(2)[0].isdigit() or item.group(2)[:-1] == '1'):
            return True
        return '|' in line and i + 1 < len(lines) and '|' in lines[i + 1] and bool(_TABLE_RULE.match(lines[i + 1]))

    def _heading(self, level, text):
        content = self.inline(text)
        base = slugify(plain(content)) or 'section'
        count = self._ids.get(base, 0)
        self._ids[base] = count + 1
        anchor = base if count == 0 else f'{base}-{count}'
        self.headings.append((level, anchor, content))
        return (f'<h{level} id="{anchor}">{content}'
                f'<a class="anchor" href="#{anchor}" aria-label="Link to this section">#</a></h{level}>')

    def _quote(self, block):
        alert = re.match(r'^\[!(\w+)\]\s*(.*)$', block[0].strip())
        if alert and alert.group(1).upper() in ALERTS:
            kind = alert.group(1).upper()
            title = alert.group(2) or ALERTS[kind]
            return (f'<aside class="alert {kind.lower()}"><p class="alert-title">{self.inline(title)}</p>'
                    f'{self._blocks(block[1:])}</aside>')
        return f'<blockquote>{self._blocks(block)}</blockquote>'

    def _list(self, lines, i):
        first = _ITEM.match(lines[i])
        base = len(first.group(1))
        ordered = first.group(2)[0].isdigit()
        start = int(first.group(2)[:-1]) if ordered else 1
        items, loose, n = [], False, len(lines)
        while i < n:
            match = _ITEM.match(lines[i])
            if not match or len(match.group(1)) != base or match.group(2)[0].isdigit() != ordered:
                break
            width = base + len(match.group(2)) + len(match.group(3))
            body = [match.group(4)]
            i += 1
            blank = False
            while i < n:
                line = lines[i]
                if not line.strip():
                    blank = True
                    body.append('')
                    i += 1
                    continue
                indent = len(line) - len(line.lstrip())
                if indent > base:
                    if blank and _ITEM.match(line) is None:
                        loose = True
                    body.append(line[min(indent, width):])
                elif not blank and not self._starts_block(lines, i) and not _ITEM.match(line):
                    body.append(line.strip())        # a wrapped line without indentation
                else:
                    break
                blank = False
                i += 1
            while body and not body[-1]:
                body.pop()
            items.append(body)
            if blank and i < n:
                following = _ITEM.match(lines[i])
                if not following or len(following.group(1)) != base:
                    break
        out = []
        for body in items:
            css_class = ''
            task = re.match(r'^\[([ xX])\]\s+(.*)$', body[0]) if body else None
            if task:
                done = task.group(1) != ' '
                css_class = ' class="done"' if done else ' class="todo"'
                body = [task.group(2)] + body[1:]
            out.append(f'<li{css_class}>{self._blocks(body, tight=not loose)}</li>')
        tag = 'ol' if ordered else 'ul'
        attribute = f' start="{start}"' if ordered and start != 1 else ''
        return f'<{tag}{attribute}>\n' + '\n'.join(out) + f'\n</{tag}>', i

    def _table(self, rows, rule):
        alignment = []
        for cell in _cells(rule):
            left, right = cell.startswith(':'), cell.endswith(':')
            alignment.append(' class="center"' if left and right else ' class="right"' if right else '')

        def row(line, tag):
            cells = _cells(line)
            cells += [''] * (len(alignment) - len(cells))
            out = []
            for k, cell in enumerate(cells[:len(alignment)]):
                self._in_table = k == 0 and tag == 'td'
                out.append(f'<{tag}{alignment[k]}>{self.inline(cell)}</{tag}>')
            self._in_table = False
            return '<tr>' + ''.join(out) + '</tr>'

        return ('<div class="table"><table>\n<thead>' + row(rows[0], 'th') + '</thead>\n<tbody>\n'
                + '\n'.join(row(line, 'td') for line in rows[1:]) + '\n</tbody></table></div>')

    def _html(self, block):
        def replace(match):
            return f'{match.group(1)}="{html.escape(self.link(html.unescape(match.group(2))))}"'
        return re.sub(r'\b(href|src)="([^"]*)"', replace, block)

    # ---------------------------------------------------------------- text

    def inline(self, text):
        stash = []

        def keep(fragment):
            stash.append(fragment)
            return f'\x00{len(stash) - 1}\x00'

        def code(match):
            content = match.group(2)
            if content.startswith(' ') and content.endswith(' ') and content.strip():
                content = content[1:-1]
            content = content.replace('\n', ' ')
            element = f'<code>{html.escape(content, quote=False)}</code>'
            address = self.code(content, self._in_table)
            return keep(f'<a class="ref" href="{html.escape(address)}">{element}</a>' if address else element)

        def image(match):
            alt, url, title = match.groups()
            attribute = f' title="{html.escape(title)}"' if title else ''
            return keep(f'<img src="{html.escape(self.link(url))}" alt="{html.escape(alt)}"{attribute} loading="lazy">')

        def link(match):
            label, url, title = match.groups()
            # A link around a code span must not contain the automatic link of that span.
            label = re.sub(r'\x00(\d+)\x00', lambda m: re.sub(r'^<a class="ref"[^>]*>(.*)</a>$', r'\1',
                                                             stash[int(m.group(1))], flags=re.S), label)
            parts = re.split(r'(<[^>]+>)', label)
            label = ''.join(p if p.startswith('<') else self._format(p, keep) for p in parts) if '<' in label \
                else self._format(label, keep)
            attribute = f' title="{html.escape(title)}"' if title else ''
            return keep(f'<a href="{html.escape(self.link(url))}"{attribute}>{label}</a>')

        text = re.sub(r'(`+)(.+?)(?<!`)\1(?!`)', code, text, flags=re.S)
        text = re.sub(r'\\([\\`*_{}\[\]()#+\-.!|<>~])', lambda m: keep(html.escape(m.group(1))), text)
        text = _IMAGE.sub(image, text)
        text = _LINK.sub(link, text)
        text = re.sub(r'<(https?://[^<>\s]+)>',
                      lambda m: keep(f'<a href="{html.escape(m.group(1))}">{html.escape(m.group(1))}</a>'), text)
        text = re.sub(r'https?://[^\s<>\x00]*[^\s<>\x00.,;:!?)\]\'"]',
                      lambda m: keep(f'<a href="{html.escape(m.group(0))}">{html.escape(m.group(0))}</a>'), text)
        if self.allow_html:
            text = _INLINE_HTML.sub(lambda m: keep(m.group(0)), text)
        text = self._format(text, keep)
        for _ in range(4):
            if '\x00' not in text:
                break
            text = re.sub(r'\x00(\d+)\x00', lambda m: stash[int(m.group(1))], text)
        return text

    def _format(self, text, keep):
        text = html.escape(html.unescape(text), quote=False)
        text = re.sub(r'\*\*(?=\S)(.+?)(?<=\S)\*\*', r'<strong>\1</strong>', text, flags=re.S)
        if self.emphasis:
            text = re.sub(r'(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])', r'<em>\1</em>', text, flags=re.S)
            text = re.sub(r'(?<![\w_])_(?=[^\s_])(.+?)(?<=[^\s_])_(?![\w_])', r'<em>\1</em>', text, flags=re.S)
        return text


def _cells(line):
    """The cells of a table row; a pipe inside a code span or after a backslash does not end a cell."""
    line = line.strip()
    if line.startswith('|'):
        line = line[1:]
    if line.endswith('|') and not line.endswith('\\|'):
        line = line[:-1]
    cells, cell, in_code, k = [], '', False, 0
    while k < len(line):
        character = line[k]
        if character == '\\' and line[k + 1:k + 2] == '|':
            cell += '|'
            k += 2
            continue
        if character == '`':
            in_code = not in_code
        if character == '|' and not in_code:
            cells.append(cell.strip())
            cell = ''
        else:
            cell += character
        k += 1
    return cells + [cell.strip()]


def code_block(code, language, title=None, css_class=''):
    header = f'<figcaption>{html.escape(title)}</figcaption>' if title else ''
    language = language or 'text'
    copy = '' if language in ('text', 'output') else '<button class="copy" type="button">Copy</button>'
    return (f'<figure class="code {html.escape(language)} {css_class}">{header}{copy}'
            f'<pre><code>{highlight(code, language)}</code></pre></figure>')
