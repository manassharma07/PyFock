"""
Reads the PyFock package without importing it: modules, classes, functions, parameters and, as documented attributes,
every ``self.name = value`` that is followed by a string. Neither PyFock nor its dependencies have to be installed.
"""

import ast
import re


class Parameter:
    def __init__(self, name, default=None, annotation=None):
        self.name, self.default, self.annotation = name, default, annotation


class Function:
    def __init__(self, name, module, line, parameters, doc, static=False):
        self.name, self.module, self.line, self.parameters = name, module, line, parameters
        self.doc, self.static = doc, static


class Attribute:
    def __init__(self, name, line, value=None, doc=None):
        self.name, self.line, self.value, self.doc = name, line, value, doc


class Class:
    def __init__(self, name, module, line, doc):
        self.name, self.module, self.line, self.doc = name, module, line, doc
        self.init = None
        self.methods = []
        self.attributes = []


class Module:
    def __init__(self, name, path, doc):
        self.name, self.path, self.doc = name, path, doc
        self.classes, self.functions, self.constants = {}, {}, {}
        self.imports = {}           # name -> (module, name in that module)
        self.exports = None         # __all__


class Package:
    """All modules of the package at ``root`` (a pathlib.Path)."""

    def __init__(self, root):
        self.root = root
        self.modules = {}
        for path in sorted(root.rglob('*.py')):
            parts = path.relative_to(root.parent).with_suffix('').parts
            name = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
            self.modules[name] = _read_module(name, path, is_package=parts[-1] == '__init__')

    def find(self, dotted):
        """The module, class or function with this name, following the imports of the package files."""
        if dotted in self.modules:
            module = self.modules[dotted]
            # `pyfock.DFT` is the class, as in `from pyfock import DFT`, not the module of the same name
            short = dotted.rsplit('.', 1)[-1]
            return module.classes.get(short) or module.functions.get(short) or module
        parent, _, name = dotted.rpartition('.')
        module = self.modules.get(parent)
        if module is None:
            return None
        found = module.classes.get(name) or module.functions.get(name)
        if found is None and name in module.imports:
            source, original = module.imports[name]
            origin = self.modules.get(source)
            if origin is not None:
                found = origin.classes.get(original) or origin.functions.get(original)
        return found

    def constant(self, module, name):
        """The value of a module-level constant made of literals and of names of such constants, also imported ones."""
        return self._constants(module)[name]

    def _constants(self, module):
        names = {}
        for name, (source, original) in self.modules[module].imports.items():
            node = self.modules[source].constants.get(original) if source in self.modules else None
            if node is not None:
                try:
                    names[name] = _literal(node, {})
                except ValueError:
                    pass
        for name, node in self.modules[module].constants.items():
            try:
                names[name] = _literal(node, names)
            except ValueError:
                pass
        return names


def _literal(node, names):
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.Tuple):
        return tuple(_literal(item, names) for item in node.elts)
    if isinstance(node, ast.List):
        return [_literal(item, names) for item in node.elts]
    if isinstance(node, ast.Set):
        return {_literal(item, names) for item in node.elts}
    if isinstance(node, ast.Dict):
        return {_literal(k, names): _literal(v, names) for k, v in zip(node.keys, node.values)}
    try:
        return ast.literal_eval(node)
    except Exception:
        raise ValueError('not a literal')


def _read_module(name, path, is_package):
    text = path.read_text(encoding='utf-8')
    tree = ast.parse(text)
    text = [line.encode('utf-8') for line in text.split('\n')]     # the positions of the parser count bytes
    module = Module(name, path, ast.get_docstring(tree))
    package = name if is_package else name.rpartition('.')[0]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            module.functions[node.name] = _read_function(node, name, text)
        elif isinstance(node, ast.ClassDef):
            module.classes[node.name] = _read_class(node, name, text)
        elif isinstance(node, ast.ImportFrom):
            base = package
            for _ in range(node.level - 1):
                base = base.rpartition('.')[0]
            source = '.'.join(p for p in ((base if node.level else ''), node.module or '') if p)
            for alias in node.names:
                module.imports[alias.asname or alias.name] = (source, alias.name)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            module.constants[node.targets[0].id] = node.value
            if node.targets[0].id == '__all__':
                try:
                    module.exports = list(ast.literal_eval(node.value))
                except ValueError:
                    pass
    return module


def _segment(lines, node):
    """The source of an expression in one line; ``ast.get_source_segment`` would split the whole file every time."""
    first, last = node.lineno - 1, node.end_lineno - 1
    if first == last:
        part = lines[first][node.col_offset:node.end_col_offset]
    else:
        part = b' '.join([lines[first][node.col_offset:], *lines[first + 1:last], lines[last][:node.end_col_offset]])
    return re.sub(r'\s+', ' ', part.decode('utf-8'))


def _read_function(node, module, text):
    arguments = node.args
    positional = list(getattr(arguments, 'posonlyargs', [])) + arguments.args
    defaults = [None] * (len(positional) - len(arguments.defaults)) + list(arguments.defaults)
    source = lambda n: None if n is None else _segment(text, n)
    parameters = [Parameter(a.arg, source(d), source(a.annotation)) for a, d in zip(positional, defaults)]
    if arguments.vararg:
        parameters.append(Parameter('*' + arguments.vararg.arg))
    elif arguments.kwonlyargs:
        parameters.append(Parameter('*'))
    parameters += [Parameter(a.arg, source(d), source(a.annotation))
                   for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults)]
    if arguments.kwarg:
        parameters.append(Parameter('**' + arguments.kwarg.arg))
    decorators = {getattr(d, 'id', getattr(d, 'attr', '')) for d in node.decorator_list}
    static = 'staticmethod' in decorators or 'classmethod' in decorators
    if parameters and parameters[0].name in ('self', 'cls'):
        parameters = parameters[1:]
    else:
        static = True               # called on the class, like Basis.load(...)
    function = Function(node.name, module, node.lineno, parameters, ast.get_docstring(node), static)
    function.is_property = 'property' in decorators
    return function


def _read_class(node, module, text):
    result = Class(node.name, module, node.lineno, ast.get_docstring(node))
    attributes = {}
    methods = [n for n in node.body if isinstance(n, ast.FunctionDef)]
    for method in sorted(methods, key=lambda n: n.name != '__init__'):
        function = _read_function(method, module, text)
        if method.name == '__init__':
            result.init = function
        elif function.is_property:
            attributes[method.name] = Attribute(method.name, method.lineno, None, function.doc)
        elif not method.name.startswith('_'):
            result.methods.append(function)
        _read_attributes(method.body, text, attributes)
    result.attributes = [a for a in attributes.values() if not a.name.startswith('_')]
    return result


def _read_attributes(body, text, attributes):
    """Collects ``self.name = value`` and the string that follows it, which documents it."""
    undocumented = []               # the attributes directly above, which a shared string may document as well
    for position, node in enumerate(body):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.attr for t in targets
                     if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self']
            following = body[position + 1] if position + 1 < len(body) else None
            doc = None
            if isinstance(following, ast.Expr) and isinstance(getattr(following, 'value', None), ast.Constant) \
                    and isinstance(following.value.value, str):
                doc = _clean(following.value.value)
            for name in names:
                value = None
                if node.value is not None:
                    value = _segment(text, node.value)
                attribute = attributes.setdefault(name, Attribute(name, node.lineno, value))
                if doc and not attribute.doc:
                    attribute.doc, attribute.line = doc, node.lineno
                    for other in undocumented:
                        if _belong_together(other.name, name):
                            other.doc = doc
                undocumented = [] if doc else undocumented + [attribute]
        elif not isinstance(node, ast.Expr):
            undocumented = []
        for field in ('body', 'orelse', 'finalbody'):
            nested = getattr(node, field, None)
            if isinstance(nested, list) and not isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Lambda)):
                _read_attributes(nested, text, attributes)


def _belong_together(first, second):
    """Whether one string documents both: ``nalpha`` and ``nbeta``, ``atomic_charges`` and ``atomic_spin_...``."""
    spin = re.compile('alpha|beta')
    if spin.search(first) and spin.search(second):
        return True
    prefix = first.split('_')[0]
    return len(prefix) >= 6 and '_' in first and second.startswith(prefix + '_')


def _clean(text):
    lines = text.expandtabs().split('\n')
    margins = [len(line) - len(line.lstrip()) for line in lines[1:] if line.strip()]
    margin = min(margins) if margins else 0
    return '\n'.join([lines[0].strip()] + [line[margin:].rstrip() for line in lines[1:]]).strip()
