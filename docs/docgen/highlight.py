"""Syntax highlighting of the code blocks, done when the site is built, so that the pages need no JavaScript for it."""

import builtins
import html
import io
import keyword
import re
import tokenize

_BUILTINS = {name for name in dir(builtins) if not name.startswith('_')}


def _span(css_class, text):
    return f'<span class="{css_class}">{html.escape(text, quote=False)}</span>'


def python(code):
    """Python source as HTML. Code that cannot be tokenized is returned without colors."""
    lines = code.split('\n')
    out = []
    row, column = 1, 0          # position up to which the source has been written

    def write_until(end_row, end_column):
        nonlocal row, column
        while row < end_row:
            out.append(html.escape(lines[row - 1][column:], quote=False) + '\n')
            row, column = row + 1, 0
        out.append(html.escape(lines[row - 1][column:end_column], quote=False))
        column = end_column

    previous = ''
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            css_class = None
            if token.type == tokenize.COMMENT:
                css_class = 'c'
            elif token.type == tokenize.STRING or tokenize.tok_name[token.type].startswith('FSTRING'):
                css_class = 's'
            elif token.type == tokenize.NUMBER:
                css_class = 'n'
            elif token.type == tokenize.NAME:
                if keyword.iskeyword(token.string):
                    css_class = 'k'
                elif previous in ('def', 'class'):
                    css_class = 'f'
                elif token.string in _BUILTINS and previous != '.':
                    css_class = 'b'
            if css_class:
                write_until(*token.start)
                start_row, start_column = token.start
                end_row, end_column = token.end
                if start_row == end_row:
                    text = lines[start_row - 1][start_column:end_column]
                else:
                    text = '\n'.join([lines[start_row - 1][start_column:]] + lines[start_row:end_row - 1]
                                     + [lines[end_row - 1][:end_column]])
                out.append(_span(css_class, text))
                row, column = end_row, end_column
            if token.string.strip():
                previous = token.string
        write_until(len(lines), len(lines[-1]))
    except (tokenize.TokenError, IndentationError, SyntaxError, IndexError):
        return html.escape(code, quote=False)
    return ''.join(out)


def doctest(code):
    """An interactive session: the input lines (>>> and ...) are highlighted, the output is not."""
    out = []
    for line in code.split('\n'):
        match = re.match(r'^(>>>|\.\.\.)( ?)(.*)$', line)
        if match:
            out.append(_span('p', match.group(1)) + match.group(2) + python(match.group(3)))
        else:
            out.append(_span('o', line) if line else '')
    return '\n'.join(out)


def shell(code):
    out = []
    for line in code.split('\n'):
        match = re.match(r'^(.*?)((?:^|\s)#.*)$', line)
        if match:
            out.append(html.escape(match.group(1), quote=False) + _span('c', match.group(2)))
        else:
            out.append(html.escape(line, quote=False))
    return '\n'.join(out)


def highlight(code, language):
    if language in ('python', 'py'):
        return doctest(code) if code.lstrip().startswith('>>>') else python(code)
    if language in ('bash', 'sh', 'shell'):
        return shell(code)
    return html.escape(code, quote=False)
