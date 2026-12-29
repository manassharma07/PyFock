"""Docstrings (the styles used in PyFock: NumPy sections, ``Args:`` sections, plain text) to sections and HTML."""

import ast
import re

FIELDS = {'parameters', 'args', 'arguments', 'attributes', 'raises', 'other parameters'}
RETURNS = {'returns', 'return', 'yields'}
TEXTS = {'notes', 'note', 'examples', 'example', 'references', 'reference', 'warning', 'warnings', 'see also', 'usage',
         'side effects', 'output'}
CANONICAL = {'args': 'parameters', 'arguments': 'parameters', 'return': 'returns', 'note': 'notes',
             'example': 'examples', 'usage': 'examples', 'reference': 'references', 'warnings': 'warning'}


class Field:
    def __init__(self, name, kind, text):
        self.name, self.kind, self.text = name, kind, text


class Docstring:
    """``text``: everything before the first section; ``sections``: list of (title, list of Field or str)."""

    def __init__(self, doc):
        self.text, self.sections = '', []
        lines = (doc or '').expandtabs().split('\n')
        parts, title, body, i = [], None, [], 0
        while i < len(lines):
            line = lines[i].strip()
            name = line.rstrip(':').strip().lower()
            underlined = i + 1 < len(lines) and re.match(r'^\s*(-{3,}|={3,})\s*$', lines[i + 1]) and line \
                and not lines[i].startswith(' ')
            labelled = line.endswith(':') and not lines[i].startswith(' ') and name in FIELDS | RETURNS | TEXTS
            # below an indented section such as `Args:`, any other label at the margin starts a section of its own
            started = next((b for b in body if b.strip()), '') if title else ''
            labelled = labelled or (started.startswith(' ') and re.match(r'^[A-Z][\w -]{0,40}:$', lines[i]))
            if underlined or labelled:
                parts.append((title, body))
                title, body = line.rstrip(':').strip(), []
                i += 2 if underlined else 1
                continue
            body.append(lines[i])
            i += 1
        parts.append((title, body))
        self.text = '\n'.join(parts[0][1]).strip()
        for title, body in parts[1:]:
            key = CANONICAL.get(title.lower(), title.lower())
            content = _dedent(body)
            first = next((k for k, line in enumerate(body) if line.strip()), 0)
            end = next((k for k in range(first, len(body)) if re.match(r'\S', body[k])), len(body))
            if key in TEXTS and first < end < len(body):    # text at the margin follows the indented section
                content = _dedent(body[:end]) + '\n\n' + _dedent(body[end:])
            if key in FIELDS:
                content, text = _split_text(content)
                self.sections.append((key, _fields(content)))
                self.text = (self.text + '\n\n' + text).strip()
            elif key in RETURNS:
                fields = _fields(content)
                self.sections.append((key, fields if fields and all(_is_type(f) for f in fields) else content))
            else:
                self.sections.append((key if key in TEXTS else title, content))

    def section(self, key):
        for name, content in self.sections:
            if name == key:
                return content
        return []

    @property
    def summary(self):
        """The first sentence."""
        paragraph = re.split(r'\n\s*\n', self.text)[0]
        paragraph = re.sub(r'\s+', ' ', paragraph).strip()
        match = re.match(r'^(.*?[^.A-Z][.:])(\s+[A-Z(`].*)?$', paragraph)
        return (match.group(1) if match else paragraph).rstrip(':')


def _dedent(lines):
    lines = list(lines)
    while lines and not lines[0].strip():
        lines.pop(0)
    margins = [len(line) - len(line.lstrip()) for line in lines if line.strip()]
    margin = min(margins) if margins else 0
    return '\n'.join(line[margin:].rstrip() for line in lines).strip('\n')


def _split_text(content):
    """The fields of a section, and a paragraph at the margin that follows them after an empty line."""
    match = re.search(r'\n\s*\n(?=[A-Z][^\n:]*(?: [^\n ]+){4})', content)
    return (content[:match.start()], content[match.end():]) if match else (content, '')


def _fields(content):
    """``name : type`` or ``name (type): text`` lines, each with the indented lines that follow it."""
    fields = []
    for line in content.split('\n'):
        if line.strip() and not line.startswith(' '):
            match = (re.match(r'^(\*{0,2}[\w.]+(?:\s*,\s*\*{0,2}\w+)*)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*:\s*(.*)$', line)
                     or re.match(r'^(\*{0,2}[\w.]+(?:\s*,\s*\*{0,2}\w+)*)\s+:\s*(.*)()$', line)
                     or re.match(r'^(\*{0,2}[\w.]+)()\s*:\s*(.*)$', line))
            if match:
                fields.append(Field(match.group(1), match.group(2).strip(), [match.group(3)]))
            elif fields and fields[-1].kind == '' and not any(t.strip() for t in fields[-1].text):
                fields.append(Field(line.strip(), '', ['']))
            else:
                fields.append(Field(line.strip().rstrip(':'), '', ['']))
        elif fields:
            fields[-1].text.append(line)
    for field in fields:
        first, rest = field.text[0], _dedent(field.text[1:])
        field.text = (first + '\n' + rest).strip() if first else rest
    return fields


def _is_type(field):
    return len(field.name) < 60


def to_markdown(text):
    """The reStructuredText that occurs in the docstrings, as Markdown."""
    text = re.sub(r':(?:class|func|meth|mod|data|attr|py:\w+):`~?([^`]+)`', r'`\1`', text)
    text = re.sub(r'::[ ]*(?=\n\s*\n)', ':', text)
    lines, out, i = text.split('\n'), [], 0
    while i < len(lines):
        if lines[i].lstrip().startswith('>>>'):
            block = []
            while i < len(lines) and lines[i].strip():
                block.append(lines[i])
                i += 1
            out += ['', '```python', _dedent(block), '```', '']
            continue
        out.append(lines[i])
        i += 1
    # An indented block below a line of text is a formula or a listing, not a wrapped line.
    result, in_code = [], False
    for k, line in enumerate(out):
        if line.startswith('```'):
            in_code = not in_code
        previous = result[-1] if result else ''
        if (not in_code and line.startswith('    ') and previous.strip() and not previous.startswith(' ')
                and not re.match(r'^\s*([-*+]|\d+[.)])\s', previous) and not re.match(r'^\s*([-*+]|\d+[.)])\s', line)
                and previous.rstrip().endswith((':', '='))):
            result.append('')
        result.append(line)
    return '\n'.join(result)


def example_to_markdown(text):
    """The text of an Examples section; code without the ``>>>`` prompts is recognized because it parses."""
    if '>>>' in text or '```' in text:
        return to_markdown(text)
    try:
        ast.parse(_dedent(text.split('\n')))
        return '```python\n' + text + '\n```'
    except SyntaxError:
        return to_markdown(text)
