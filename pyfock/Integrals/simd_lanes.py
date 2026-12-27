"""
Explicit SIMD loops for the batched four-center integrals (:mod:`~pyfock.Integrals.jk_4c2e_batched`).

The arrays of the batched kernels have the shape ``(row, lane)``: a row is one quantity (a Hermite integral, an
expansion coefficient, an element of an integral block) and a lane one shell quartet. The recurrences and
transformations combine many rows into one, and LLVM does not vectorize such loops on its own, because it cannot
exclude that the rows overlap. The functions of this module are Numba intrinsics that write the loops over the lanes
directly with LLVM vector types. Their width is fixed (:data:`BLOCK` lanes); LLVM maps them to the vector registers
of the CPU (NEON, AVX2, AVX-512), so there is no platform-specific code. They are cached on disk like every other
Numba function.

The element type (float64 or float32) is that of the arrays. All functions work on whole blocks: they process
``n`` rounded up to a multiple of :data:`BLOCK` lanes, and every row must be that long. The lanes beyond ``n`` hold
values without meaning.
"""
from llvmlite import ir
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic

__all__ = ['BLOCK', 'gather_records', 'boys_function', 'hermite_function', 'ket_tiles', 'bra_tiles', 'pair_tiles',
           'recurrence_row', 'scale_rows', 'sum_indexed', 'add_scaled', 'sum_strided', 'exchange_products', 'row_tiles',
           'weighted_rows']

BLOCK = 8
FAST = ('fast',)
INT = ir.IntType(64)
INT32 = ir.IntType(32)
I8 = types.int64


# ----------------------------------------------------------------------------
# Vector values and rows of lanes at the level of LLVM
# ----------------------------------------------------------------------------
class Vec:
    """A vector value with arithmetic operators."""
    __slots__ = ('b', 'v')

    def __init__(self, builder, value):
        self.b, self.v = builder, value

    def _operand(self, other):
        if isinstance(other, Vec):
            return other.v
        return ir.Constant(self.v.type, [float(other)] * self.v.type.count)

    def __add__(self, other):
        return Vec(self.b, self.b.fadd(self.v, self._operand(other), flags=FAST))

    def __sub__(self, other):
        return Vec(self.b, self.b.fsub(self.v, self._operand(other), flags=FAST))

    def __mul__(self, other):
        return Vec(self.b, self.b.fmul(self.v, self._operand(other), flags=FAST))

    def __rtruediv__(self, other):
        return Vec(self.b, self.b.fdiv(self._operand(other), self.v, flags=FAST))

    __radd__ = __add__
    __rmul__ = __mul__

    def sqrt(self):
        return Vec(self.b, self.b.call(_function(self.b, 'llvm.sqrt', self.v.type, self.v.type), [self.v], fastmath=FAST))

    def to(self, element):
        """The vector converted to another floating-point type."""
        if self.v.type.element == element:
            return self
        vec = ir.VectorType(element, self.v.type.count)
        cast = self.b.fptrunc if isinstance(element, ir.FloatType) else self.b.fpext
        return Vec(self.b, cast(self.v, vec))


def _function(builder, name, result, argument):
    kind = {'float': 'f32', 'double': 'f64', 'i1': 'i1'}[str(argument.element)]
    name = f'{name}.v{argument.count}{kind}'
    known = builder.module.globals.get(name)
    return known if known is not None else ir.Function(builder.module, ir.FunctionType(result, [argument]), name)


class Rows:
    """The rows of an array (row, lane), seen by the block of lanes that starts at ``lane``."""

    def __init__(self, context, builder, ty, value, block=BLOCK):
        array = context.make_array(ty)(context, builder, value)
        self.b, self.data = builder, array.data
        self.stride = builder.extract_value(array.shape, 1)
        self.element = context.get_data_type(ty.dtype)
        self.vec = ir.VectorType(self.element, block)
        self.bytes = 4 if isinstance(self.element, ir.FloatType) else 8
        self.lane = None

    def pointer(self, row):
        row = row if isinstance(row, ir.Value) else INT(row)
        offset = self.b.add(self.b.mul(row, self.stride), self.lane)
        return self.b.bitcast(self.b.gep(self.data, [offset]), self.vec.as_pointer())

    def __getitem__(self, row):
        return Vec(self.b, _load(self.b, self.pointer(row), self.bytes))

    def __setitem__(self, row, value):
        store = self.b.store(value.to(self.element).v, self.pointer(row))
        store.align = self.bytes


def _load(builder, pointer, align):
    value = builder.load(pointer)
    value.align = align
    return value


def _splat(builder, scalar, vec):
    if scalar.type != vec.element:
        scalar = builder.fptrunc(scalar, vec.element) if isinstance(vec.element, ir.FloatType) else builder.fpext(scalar, vec.element)
    undefined = ir.Constant(vec, ir.Undefined)
    one = builder.insert_element(undefined, scalar, INT32(0))
    return Vec(builder, builder.shuffle_vector(one, undefined, ir.Constant(ir.VectorType(INT32, vec.count), [0] * vec.count)))


def _reader(context, builder, ty, value):
    """Function that loads element ``i`` of a contiguous one-dimensional array."""
    data = context.make_array(ty)(context, builder, value).data
    return lambda i: builder.load(builder.gep(data, [i]))


def _blocks(builder, n, block=BLOCK):
    """Loop over the blocks of ``n`` lanes."""
    return cgutils.for_range(builder, builder.sdiv(builder.add(n, INT(block - 1)), INT(block)))


def _transpose(builder, rows):
    """Transpose of a square block given as a list of row vectors (a power of two)."""
    n = len(rows)
    h = n
    while h > 1:
        h //= 2
        low = ir.Constant(ir.VectorType(INT32, n), [n + (k & ~h) if k & h else k for k in range(n)])
        high = ir.Constant(ir.VectorType(INT32, n), [n + k if k & h else k | h for k in range(n)])
        out = list(rows)
        for i in range(n):
            if not i & h:
                out[i] = builder.shuffle_vector(rows[i], rows[i | h], low)
                out[i | h] = builder.shuffle_vector(rows[i], rows[i | h], high)
        rows = out
    return rows


def _tiles(builder, count, body):
    """``body(g, start)`` for groups of ``g`` = 4, 2 and 1 consecutive items that cover ``count``."""
    with cgutils.for_range(builder, builder.ashr(count, INT(2))) as loop:
        body(4, builder.shl(loop.index, INT(2)))
    with builder.if_then(builder.icmp_signed('!=', builder.and_(count, INT(2)), INT(0))):
        body(2, builder.and_(count, INT(-4)))
    with builder.if_then(builder.icmp_signed('!=', builder.and_(count, INT(1)), INT(0))):
        body(1, builder.and_(count, INT(-2)))


def _sums(builder, vec, count, loops, terms):
    """``count`` sums over the nested loops of lengths ``loops``: ``terms(*indices)`` gives their next terms."""
    sums = [cgutils.alloca_once(builder, vec) for _ in range(count)]
    for s in sums:
        builder.store(ir.Constant(vec, None), s)

    def nest(level, indices):
        if level == len(loops):
            for s, term in zip(sums, terms(*indices)):
                builder.store(builder.fadd(builder.load(s), term.v, flags=FAST), s)
            return
        with cgutils.for_range(builder, loops[level]) as loop:
            nest(level + 1, indices + [loop.index])
    nest(0, [])
    return [Vec(builder, builder.load(s)) for s in sums]


def _lanes(*arrays):
    return all(isinstance(a, types.Array) and a.ndim == 2 and a.layout == 'C' for a in arrays)


# ----------------------------------------------------------------------------
# Intrinsics
# ----------------------------------------------------------------------------
@intrinsic
def gather_records(typingctx, n, out, data, first, nrow):
    """``out[r, k] = data[first[k] + r]`` for ``r < nrow`` (rounded up to a multiple of the block), by transposes."""
    if not _lanes(out):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, out, data, first, nrow = args
        O = Rows(context, b, signature.args[1], out)
        records = context.make_array(signature.args[2])(context, b, data).data
        start = _reader(context, b, signature.args[3], first)
        source = ir.VectorType(ir.DoubleType(), BLOCK)
        nblock = b.sdiv(b.add(nrow, INT(BLOCK - 1)), INT(BLOCK))
        with _blocks(b, n) as loop:
            O.lane = b.mul(loop.index, INT(BLOCK))
            pointers = [b.gep(records, [start(b.add(O.lane, INT(k)))]) for k in range(BLOCK)]
            with cgutils.for_range(b, nblock) as inner:
                r0 = b.mul(inner.index, INT(BLOCK))
                rows = [Vec(b, _load(b, b.bitcast(b.gep(p, [r0]), source.as_pointer()), 8)).to(O.element).v for p in pointers]
                for r, v in enumerate(_transpose(b, rows)):
                    O[b.add(r0, INT(r))] = Vec(b, v)
        return context.get_dummy_value()
    return types.void(I8, out, data, first, I8), codegen


def boys_function(operator, spacing, tmax, nterm):
    """
    Intrinsic ``f(n, L, pairs, dist, F, table, inverse, p, Px, Py, Pz, c1, c2, omega2)``.

    For one primitive pair ``p, P`` and the primitive pairs ``q, Q`` in the rows 0..3 of ``pairs`` (float64) it sets
    ``dist[0:3] = P - Q`` and, for ``m = 0..L``, ``F[m] = c1 (-2 rho)^m F_m(rho |P - Q|^2) / sqrt(p + q)``, the starting
    values of the Hermite recurrence for ``c1 / r`` (``operator`` 0). For ``erf(omega r) / r`` (1) ``rho`` is replaced
    by ``theta rho`` and the prefactor multiplied by ``sqrt(theta)``, ``theta = omega^2 / (omega^2 + rho)``, and ``c2``;
    ``operator`` 2 is ``c1 / r + c2 erf(omega r) / r`` (the rows above ``L`` of ``F`` are scratch).

    ``table[L, i]`` holds the ``nterm`` Taylor coefficients of ``F_L`` at ``T = i spacing`` and, last, ``exp(-T)``;
    ``inverse[m] = 1 / (2 m - 1)``. Beyond ``tmax`` the asymptotic form is used.
    """
    def codegen(context, builder, signature, args):
        b = builder
        n, L, pairs, dist, F, table, inverse = args[:7]
        ty = signature.args
        pairs, dist, F = (Rows(context, b, ty[k], a) for k, a in ((2, pairs), (3, dist), (4, F)))
        tab = context.make_array(ty[5])(context, b, table)
        first = b.mul(L, b.mul(b.extract_value(tab.shape, 1), INT(BLOCK)))
        weight = _reader(context, b, ty[6], inverse)
        element, vec = F.element, F.vec
        p, px, py, pz, c1, c2, omega2 = (_splat(b, x, pairs.vec) for x in args[7:])
        entry = ir.VectorType(element, BLOCK)

        def constant(x):
            return Vec(b, ir.Constant(vec, [float(x)] * BLOCK))

        def values(T):
            """F[m] = F_m(T), m = 0..L"""
            beyond = b.fcmp_ordered('>=', T.v, constant(tmax).v)
            t = Vec(b, b.select(beyond, constant(tmax).v, T.v))
            i = b.fptosi((t * (1.0 / spacing) + 0.5).v, ir.VectorType(INT32, BLOCK))
            rows = []
            for k in range(BLOCK):
                at = b.add(first, b.mul(b.sext(b.extract_element(i, INT32(k)), INT), INT(BLOCK)))
                rows.append(_load(b, b.bitcast(b.gep(tab.data, [at]), entry.as_pointer()), F.bytes))
            c = [Vec(b, r) for r in _transpose(b, rows)]
            d = Vec(b, b.sitofp(i, vec)) * spacing - t
            f = c[nterm - 1]
            for k in range(nterm - 2, -1, -1):
                f = f * d + c[k]
            e = d * (1 / 720.0) + 1 / 120.0
            for x in (1 / 24.0, 1 / 6.0, 0.5, 1.0, 1.0):
                e = e * d + x
            f_top, exponential = cgutils.alloca_once(b, vec), cgutils.alloca_once(b, vec)
            b.store(f.v, f_top)
            b.store((e * c[BLOCK - 1]).v, exponential)
            some = _function(b, 'llvm.vector.reduce.or', ir.IntType(1), ir.VectorType(ir.IntType(1), BLOCK))
            with b.if_then(b.call(some, [beyond]), likely=False):
                r = 1.0 / T
                g = cgutils.alloca_once(b, vec)
                b.store((r * 0.7853981633974483).sqrt().v, g)
                with cgutils.for_range(b, L) as loop:
                    odd = _splat(b, b.sitofp(b.add(b.mul(loop.index, INT(2)), INT(1)), element), vec)
                    b.store((Vec(b, b.load(g)) * odd * r * 0.5).v, g)
                b.store(b.select(beyond, b.load(g), b.load(f_top)), f_top)
                b.store(b.select(beyond, constant(0.0).v, b.load(exponential)), exponential)
            e = Vec(b, b.load(exponential))
            t2 = T * 2.0
            f_m = f_top
            F[L] = Vec(b, b.load(f_m))
            with cgutils.for_range(b, L) as loop:
                m = b.sub(L, loop.index)
                f = (t2 * Vec(b, b.load(f_m)) + e) * _splat(b, weight(m), vec)
                b.store(f.v, f_m)
                F[b.sub(m, INT(1))] = f

        def scale(prefactor, factor, extra=None):
            power = cgutils.alloca_once(b, vec)
            b.store(prefactor.v, power)
            with cgutils.for_range(b, b.add(L, INT(1))) as loop:
                f = F[loop.index] * Vec(b, b.load(power))
                if extra is not None:
                    f = f + F[b.add(loop.index, extra)]
                F[loop.index] = f
                b.store((Vec(b, b.load(power)) * factor).v, power)

        with _blocks(b, n) as loop:
            pairs.lane = dist.lane = F.lane = b.mul(loop.index, INT(BLOCK))
            q = pairs[0]
            inv = 1.0 / (p + q)
            rho = p * q * inv
            x, y, z = px - pairs[1], py - pairs[2], pz - pairs[3]
            dist[0], dist[1], dist[2] = x, y, z
            T = rho * (x * x + y * y + z * z)
            root = inv.sqrt()
            if operator == 0:
                values(T.to(element))
                scale((root * c1).to(element), (rho * -2.0).to(element))
            else:
                theta = omega2 * (1.0 / (omega2 + rho))
                above = None
                if operator == 2:
                    above = b.add(L, INT(1))
                    values(T.to(element))
                    scale((root * c1).to(element), (rho * -2.0).to(element))
                    with cgutils.for_range(b, above) as inner:
                        F[b.add(inner.index, above)] = F[inner.index]
                values((T * theta).to(element))
                scale((root * theta.sqrt() * c2).to(element), (rho * theta * -2.0).to(element), above)
        return context.get_dummy_value()

    def boys_lanes(typingctx, n, L, pairs, dist, F, table, inverse, p, px, py, pz, c1, c2, omega2):
        if not _lanes(pairs, dist, F):
            return None
        return types.void(I8, I8, pairs, dist, F, table, inverse, *[types.float64] * 7), codegen
    boys_lanes.__name__ = f'boys_lanes_{operator}'
    return intrinsic(boys_lanes)


def hermite_function(L, block=4):
    """
    Intrinsic ``f(n, F, dist, R, factor, row, mode)``: the Hermite integrals ``R_{tuv}``, ``t + u + v <= L``, in the
    order of the Cartesian triples, by the McMurchie-Davidson recurrence
    ``R^{m}_{t+1,u,v} = X R^{m+1}_{tuv} + t R^{m+1}_{t-1,u,v}``, unrolled. ``mode`` 0 stores them, 1 stores them multiplied
    by ``factor[row]``, and 2 adds these products to ``R``.
    """
    triples = [(x, y, l - x - y) for l in range(L + 1) for x in range(l, -1, -1) for y in range(l - x, -1, -1)]

    def codegen(context, builder, signature, args):
        b = builder
        F, dist, R, factor = (Rows(context, b, signature.args[k], args[k], block) for k in (1, 2, 3, 4))
        row, mode = args[5:]
        scaled, added = b.icmp_signed('!=', mode, INT(0)), b.icmp_signed('==', mode, INT(2))
        with _blocks(b, args[0], block) as loop:
            F.lane = dist.lane = R.lane = factor.lane = b.mul(loop.index, INT(block))
            scale = cgutils.alloca_once(b, R.vec)
            b.store(ir.Constant(R.vec, [1.0] * block), scale)
            with b.if_then(scaled):
                b.store(factor[row].v, scale)
            scale = Vec(b, b.load(scale))
            X = [dist[k] for k in range(3)] if L else []
            level = {(0, 0, 0): F[L]}
            for m in range(L - 1, -1, -1):
                new = {(0, 0, 0): F[m]}
                for t in triples[1:]:
                    if sum(t) > L - m:
                        break
                    # along the smallest nonzero order: the second term is then absent most often
                    d = min((k for k in range(3) if t[k]), key=lambda k: t[k])
                    lower = list(t)
                    lower[d] -= 1
                    value = X[d] * level[tuple(lower)]
                    if lower[d]:
                        order = lower[d]
                        lower[d] -= 1
                        value = value + (level[tuple(lower)] if order == 1 else level[tuple(lower)] * float(order))
                    new[t] = value
                level = new
            zero = ir.Constant(R.vec, None)
            for k, t in enumerate(triples):
                R[k] = level[t] * scale + Vec(b, b.select(added, R[k].v, zero))
        return context.get_dummy_value()

    def hermite(typingctx, n, F, dist, R, factor, row, mode):
        if not _lanes(F, dist, R, factor):
            return None
        return types.void(I8, F, dist, R, factor, I8, I8), codegen
    hermite.__name__ = f'hermite_{L}'
    return intrinsic(hermite)


@intrinsic
def recurrence_row(typingctx, n, R, out, dist, d, low, lower, order):
    """One step of the recurrence of :func:`hermite_function` in place:
    ``R[out] = dist[d] R[low] + order R[lower]`` (``order`` 0: without the second term)."""
    if not _lanes(R, dist):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, R, out, dist, d, low, lower, order = args
        R, dist = (Rows(context, b, signature.args[k], a) for k, a in ((1, R), (3, dist)))
        with b.if_else(b.icmp_signed('!=', order, INT(0))) as (two, one):
            with two:
                factor = _splat(b, b.sitofp(order, R.element), R.vec)
                with _blocks(b, n) as loop:
                    R.lane = dist.lane = b.mul(loop.index, INT(BLOCK))
                    R[out] = dist[d] * R[low] + factor * R[lower]
            with one:
                with _blocks(b, n) as loop:
                    R.lane = dist.lane = b.mul(loop.index, INT(BLOCK))
                    R[out] = dist[d] * R[low]
        return context.get_dummy_value()
    return types.void(I8, R, I8, dist, I8, I8, I8, I8), codegen


@intrinsic
def scale_rows(typingctx, n, nrow, out, R, factor, row, add):
    """``out[r] = add out[r] + R[r] factor[row]``, ``r < nrow``."""
    if not _lanes(out, R, factor):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, nrow, out, R, factor, row, add = args
        O, R, factor = (Rows(context, b, signature.args[k], a) for k, a in ((2, out), (3, R), (4, factor)))
        keep, zero = b.icmp_signed('!=', add, INT(0)), ir.Constant(O.vec, None)
        with cgutils.for_range(b, nrow) as rows:
            with _blocks(b, n) as loop:
                O.lane = R.lane = factor.lane = b.mul(loop.index, INT(BLOCK))
                O[rows.index] = R[rows.index] * factor[row] + Vec(b, b.select(keep, O[rows.index].v, zero))
        return context.get_dummy_value()
    return types.void(I8, I8, out, R, factor, I8, I8), codegen


@intrinsic
def ket_tiles(typingctx, n, nout, out, o, so, add, E, e0, se, R, index, i0, si, m):
    """``out[o + t so] = add out[o + t so] + sum_p E[e0 + p se] R[index[i0 + t si + p]]``, ``t < nout``, ``p < m``."""
    if not _lanes(out, E, R):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, nout, out, o, so, add, E, e0, se, R, index, i0, si, m = args
        O, E, R = (Rows(context, b, signature.args[k], a) for k, a in ((2, out), (6, E), (9, R)))
        ix = _reader(context, b, signature.args[10], index)
        keep, zero = b.icmp_signed('!=', add, INT(0)), ir.Constant(O.vec, None)

        def body(g, t0):
            rows = [b.add(o, b.mul(b.add(t0, INT(j)), so)) for j in range(g)]
            lists = [b.add(i0, b.mul(b.add(t0, INT(j)), si)) for j in range(g)]
            with _blocks(b, n) as loop:
                O.lane = E.lane = R.lane = b.mul(loop.index, INT(BLOCK))

                def terms(p):
                    e = E[b.add(e0, b.mul(p, se))]
                    return [e * R[ix(b.add(l, p))] for l in lists]
                for r, v in zip(rows, _sums(b, O.vec, g, [m], terms)):
                    O[r] = v + Vec(b, b.select(keep, O[r].v, zero))
        _tiles(b, nout, body)
        return context.get_dummy_value()
    return types.void(I8, I8, out, I8, I8, I8, E, I8, I8, R, index, I8, I8, I8), codegen


@intrinsic
def bra_tiles(typingctx, n, nc, out, o, add, e, H, index, i0, m):
    """``out[o + c] = add out[o + c] + sum_p e[i0 + p] H[index[i0 + p] nc + c]``, ``c < nc``, with scalars ``e``."""
    if not _lanes(out, H):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, nc, out, o, add, e, H, index, i0, m = args
        O, H = (Rows(context, b, signature.args[k], a) for k, a in ((2, out), (6, H)))
        ex, ix = _reader(context, b, signature.args[5], e), _reader(context, b, signature.args[7], index)
        keep, zero = b.icmp_signed('!=', add, INT(0)), ir.Constant(O.vec, None)

        def body(g, c0):
            rows = [b.add(o, b.add(c0, INT(j))) for j in range(g)]
            with _blocks(b, n) as loop:
                O.lane = H.lane = b.mul(loop.index, INT(BLOCK))

                def terms(p):
                    q = b.add(i0, p)
                    c = _splat(b, ex(q), O.vec)
                    h = b.add(b.mul(ix(q), nc), c0)
                    return [c * H[b.add(h, INT(j))] for j in range(g)]
                for r, v in zip(rows, _sums(b, O.vec, g, [m], terms)):
                    O[r] = v + Vec(b, b.select(keep, O[r].v, zero))
        _tiles(b, nc, body)
        return context.get_dummy_value()
    return types.void(I8, I8, out, I8, I8, e, H, index, I8, I8), codegen


@intrinsic
def pair_tiles(typingctx, n, nout, out, o, A, a0, sj, sa1, sa2, B, b0, m1, m2):
    """``out[o + j] = sum_{p < m1} sum_{q < m2} A[a0 + j sj + p sa1 + q sa2] B[b0 + p m2 + q]``, ``j < nout``."""
    if not _lanes(out, A, B):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, nout, out, o, A, a0, sj, sa1, sa2, B, b0, m1, m2 = args
        O, A, B = (Rows(context, b, signature.args[k], a) for k, a in ((2, out), (4, A), (9, B)))

        def body(g, j0):
            rows = [b.add(o, b.add(j0, INT(j))) for j in range(g)]
            starts = [b.add(a0, b.mul(b.add(j0, INT(j)), sj)) for j in range(g)]
            with _blocks(b, n) as loop:
                O.lane = A.lane = B.lane = b.mul(loop.index, INT(BLOCK))

                def terms(p, q):
                    d = B[b.add(b.add(b0, b.mul(p, m2)), q)]
                    k = b.add(b.mul(p, sa1), b.mul(q, sa2))
                    return [d * A[b.add(s, k)] for s in starts]
                for r, v in zip(rows, _sums(b, O.vec, g, [m1, m2], terms)):
                    O[r] = v
        _tiles(b, nout, body)
        return context.get_dummy_value()
    return types.void(I8, I8, out, I8, A, I8, I8, I8, I8, B, I8, I8, I8), codegen


@intrinsic
def sum_indexed(typingctx, n, A, a0, B, index, m):
    """Sum over the ``n`` lanes (all of them valid or zero in ``B``) of ``sum_p A[a0 + p] B[index[p]]``."""
    if not _lanes(A, B):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, A, a0, B, index, m = args
        A, B = (Rows(context, b, signature.args[k], a) for k, a in ((1, A), (3, B)))
        ix = _reader(context, b, signature.args[4], index)
        total = cgutils.alloca_once(b, B.vec)
        b.store(ir.Constant(B.vec, None), total)
        with _blocks(b, n) as loop:
            A.lane = B.lane = b.mul(loop.index, INT(BLOCK))
            value, = _sums(b, B.vec, 1, [m], lambda p: [A[b.add(a0, p)].to(B.element) * B[ix(p)]])
            b.store((Vec(b, b.load(total)) + value).v, total)
        value, result = b.load(total), None
        for k in range(BLOCK):
            x = b.extract_element(value, INT32(k))
            result = x if result is None else b.fadd(result, x, flags=FAST)
        return result if isinstance(B.element, ir.DoubleType) else b.fpext(result, ir.DoubleType())
    return types.float64(I8, A, I8, B, index, I8), codegen


@intrinsic
def add_scaled(typingctx, n, out, o, e, H, index, m):
    """``out[o] += sum_p e[p] H[index[p]]`` with scalars ``e``; ``out`` may be float64 with a float32 ``H``."""
    if not _lanes(out, H):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, out, o, e, H, index, m = args
        O, H = (Rows(context, b, signature.args[k], a) for k, a in ((1, out), (4, H)))
        ex, ix = _reader(context, b, signature.args[3], e), _reader(context, b, signature.args[5], index)
        with _blocks(b, n) as loop:
            O.lane = H.lane = b.mul(loop.index, INT(BLOCK))
            value, = _sums(b, H.vec, 1, [m], lambda p: [_splat(b, ex(p), H.vec) * H[ix(p)]])
            O[o] = O[o] + value.to(O.element)
        return context.get_dummy_value()
    return types.void(I8, out, I8, e, H, index, I8), codegen


@intrinsic
def sum_strided(typingctx, n, out, o, e, e0, H, h0, stride, m):
    """``out[o] = sum_p e[e0 + p] H[h0 + p stride]`` with scalars ``e``."""
    if not _lanes(out, H):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, out, o, e, e0, H, h0, stride, m = args
        O, H = (Rows(context, b, signature.args[k], a) for k, a in ((1, out), (5, H)))
        ex = _reader(context, b, signature.args[3], e)
        with _blocks(b, n) as loop:
            O.lane = H.lane = b.mul(loop.index, INT(BLOCK))
            O[o], = _sums(b, O.vec, 1, [m], lambda p: [_splat(b, ex(b.add(e0, p)), O.vec) * H[b.add(h0, b.mul(p, stride))]])
        return context.get_dummy_value()
    return types.void(I8, out, I8, e, I8, H, I8, I8, I8), codegen


@intrinsic
def exchange_products(typingctx, n, nz, nw, out, o, D, xz, xw, yz, yw, factor, row):
    """``out[o + z nw + w] = factor[row] (D[xz + z] D[yw + w] + D[xw + w] D[yz + z])``."""
    if not _lanes(out, D, factor):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, nz, nw, out, o, D, xz, xw, yz, yw, factor, row = args
        O, D, factor = (Rows(context, b, signature.args[k], a) for k, a in ((3, out), (5, D), (10, factor)))
        with _blocks(b, n) as loop:
            O.lane = D.lane = factor.lane = b.mul(loop.index, INT(BLOCK))
            f = factor[row]
            with cgutils.for_range(b, nz) as lz:
                first, second = f * D[b.add(xz, lz.index)], f * D[b.add(yz, lz.index)]
                at = b.add(o, b.mul(lz.index, nw))
                with cgutils.for_range(b, nw) as lw:
                    O[b.add(at, lw.index)] = first * D[b.add(yw, lw.index)] + second * D[b.add(xw, lw.index)]
        return context.get_dummy_value()
    return types.void(I8, I8, I8, out, I8, D, I8, I8, I8, I8, factor, I8), codegen


@intrinsic
def row_tiles(typingctx, n, nout, out, o, A, index, i0, si, sa, B, b0, sb, m):
    """``out[o + j] = sum_p A[index[i0 + j] si + p sa] B[b0 + p sb]``, ``j < nout``, ``p < m``."""
    if not _lanes(out, A, B):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, nout, out, o, A, index, i0, si, sa, B, b0, sb, m = args
        O, A, B = (Rows(context, b, signature.args[k], a) for k, a in ((2, out), (4, A), (9, B)))
        ix = _reader(context, b, signature.args[5], index)

        def body(g, j0):
            starts = [b.mul(ix(b.add(b.add(i0, j0), INT(j))), si) for j in range(g)]
            with _blocks(b, n) as loop:
                O.lane = A.lane = B.lane = b.mul(loop.index, INT(BLOCK))

                def terms(p):
                    d = B[b.add(b0, b.mul(p, sb))]
                    k = b.mul(p, sa)
                    return [d * A[b.add(s, k)] for s in starts]
                for j, v in enumerate(_sums(b, O.vec, g, [m], terms)):
                    O[b.add(b.add(o, j0), INT(j))] = v
        _tiles(b, nout, body)
        return context.get_dummy_value()
    return types.void(I8, I8, out, I8, A, index, I8, I8, I8, B, I8, I8, I8), codegen


@intrinsic
def weighted_rows(typingctx, n, out, o, E, e0, G, g0, index, i0, si, m):
    """``out[o] += sum_p E[e0 + p] G[g0 + index[i0 + p si]]``."""
    if not _lanes(out, E, G):
        return None

    def codegen(context, builder, signature, args):
        b = builder
        n, out, o, E, e0, G, g0, index, i0, si, m = args
        O, E, G = (Rows(context, b, signature.args[k], a) for k, a in ((1, out), (3, E), (5, G)))
        ix = _reader(context, b, signature.args[7], index)
        with _blocks(b, n) as loop:
            O.lane = E.lane = G.lane = b.mul(loop.index, INT(BLOCK))
            value, = _sums(b, O.vec, 1, [m],
                           lambda p: [E[b.add(e0, p)] * G[b.add(g0, ix(b.add(i0, b.mul(p, si))))]])
            O[o] = O[o] + value
        return context.get_dummy_value()
    return types.void(I8, out, I8, E, I8, G, I8, index, I8, I8, I8), codegen
