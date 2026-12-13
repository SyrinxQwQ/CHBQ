#!/usr/bin/env python3
"""Exact certificates for codimension-one sections of N=3 L3 + H.

No third party packages; Python 3.  All arithmetic is in Q(omega),
omega^2+omega+1=0.  The Hermitian convention is h(x,y)=bar(x)^T G y.
This verifies lattice identities, not a claim identifying any global braid
group quotient with a finite group.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product


@dataclass(frozen=True)
class E:
    a: F = F(0)
    b: F = F(0)

    def __post_init__(self):
        object.__setattr__(self, "a", F(self.a))
        object.__setattr__(self, "b", F(self.b))

    def __add__(self, y):
        y = cast(y)
        return E(self.a + y.a, self.b + y.b)

    __radd__ = __add__

    def __neg__(self):
        return E(-self.a, -self.b)

    def __sub__(self, y):
        return self + (-cast(y))

    def __rsub__(self, y):
        return cast(y) - self

    def __mul__(self, y):
        y = cast(y)
        return E(self.a * y.a - self.b * y.b, self.a * y.b + self.b * y.a - self.b * y.b)

    __rmul__ = __mul__

    def conj(self):
        return E(self.a - self.b, -self.b)

    def norm(self):
        return self.a * self.a - self.a * self.b + self.b * self.b

    def __truediv__(self, y):
        y = cast(y)
        z = self * y.conj()
        return E(z.a / y.norm(), z.b / y.norm())

    def __pow__(self, n):
        if n < 0:
            return (ONE / self) ** (-n)
        ans = ONE
        for _ in range(n):
            ans = ans * self
        return ans

    def integral(self):
        return self.a.denominator == self.b.denominator == 1

    def __bool__(self):
        return bool(self.a or self.b)

    def __repr__(self):
        return f"({self.a})+({self.b})w"


def cast(x):
    return x if isinstance(x, E) else E(x)


ZERO, ONE, w = E(0), E(1), E(0, 1)
th = 1 + 2 * w
assert w * w + w + 1 == ZERO and th * th == E(-3)


def basis(n, i):
    return [ONE if j == i else ZERO for j in range(n)]


def vadd(*vs):
    return [sum(xs, ZERO) for xs in zip(*vs)]


def scale(a, v):
    return [a * x for x in v]


def blockdiag(*blocks):
    n = sum(map(len, blocks))
    ans = [[ZERO for _ in range(n)] for _ in range(n)]
    pos = 0
    for block in blocks:
        for i, row in enumerate(block):
            for j, x in enumerate(row):
                ans[pos + i][pos + j] = cast(x)
        pos += len(block)
    return ans


def chain(n):
    ans = [[ZERO for _ in range(n)] for _ in range(n)]
    for i in range(n):
        ans[i][i] = E(3)
        if i + 1 < n:
            ans[i][i + 1] = -th
            ans[i + 1][i] = th
    return ans


def h(x, y, gram):
    return sum(
        (x[i].conj() * gram[i][j] * y[j] for i in range(len(x)) for j in range(len(y))), ZERO
    )


def gramof(columns, gram):
    return [[h(x, y, gram) for y in columns] for x in columns]


def det(matrix):
    a = [row[:] for row in matrix]
    out = ONE
    for i in range(len(a)):
        p = next((j for j in range(i, len(a)) if a[j][i]), None)
        if p is None:
            return ZERO
        if p != i:
            a[i], a[p] = a[p], a[i]
            out = -out
        c = a[i][i]
        out = out * c
        for j in range(i + 1, len(a)):
            d = a[j][i] / c
            for k in range(i, len(a)):
                a[j][k] = a[j][k] - d * a[i][k]
    return out


def columns_matrix(columns):
    return [list(row) for row in zip(*columns)]


def divisible(z, d):
    return (z / d).integral()


def special(v, G):
    return all(divisible(h(v, basis(len(G), i), G), E(3)) for i in range(len(G)))


G3, GH = chain(3), [[ZERO, th], [-th, ZERO]]
G = blockdiag(G3, G3, G3, GH)
ee = [basis(11, i) for i in range(11)]
a1, a2, a3, b1, b2, b3, c1, c2, c3, e, f = ee
A = vadd(a1, scale(-th, a2), scale(-2, a3))
B = vadd(b1, scale(-th, b2), scale(-2, b3))
C = vadd(c1, scale(-th, c2), scale(-2, c3))
for v in [A, B, C]:
    assert h(v, v, G) == E(6) and special(v, G)

# An ordinary norm-three root and its exact complement.
u = a3
z = vadd(a1, scale(-th, a2), scale(-1, a3))
ordinary_columns = [a1, u, z, b1, b2, b3, c1, c2, c3, e, f]
assert gramof(ordinary_columns, G) == blockdiag([[E(3)]], [[E(3)]], [[E(3)]], G3, G3, GH)
ordinary_det = det(columns_matrix(ordinary_columns))
assert ordinary_det.norm() == 3
assert not special(a1, G)

# Two mutually perpendicular special roots; a complete integral isometry.
R = vadd(A, B, scale(th, vadd(e, scale(w, f))))
S = vadd(A, scale(-w, B), scale(th, vadd(e, scale(-(w * w), f))))
p = vadd(A, B, scale(2 * w, e), scale(-2, f))
q = vadd(a3, scale(-w, e), scale(-w, S))
beta1 = a1
beta2 = vadd(b3, a2, R, scale(-(w * w), S), scale(w * w, p), scale(-th, q))
beta3 = scale(-1, b2)
beta4 = b1
special_columns = [R, S, beta1, beta2, beta3, beta4, c1, c2, c3, p, q]
assert special(R, G) and special(S, G)
assert gramof(special_columns, G) == blockdiag([[E(3)]], [[E(3)]], chain(4), G3, GH)
special_det = det(columns_matrix(special_columns))
assert special_det.norm() == 1
assert all(x.integral() for v in special_columns for x in v)

# One of the sixteen index-three Kondo overlattices of the ordinary section.
glue9 = scale(ONE / th, vadd(u, B))
kondo_columns = [z, c1, c2, c3, b1, b2, b3, scale(-1, glue9), e, f]
assert gramof(kondo_columns, G) == blockdiag([[E(3)]], G3, chain(4), GH)
# It is an overlattice of P because th*glue9=u+B, hence quotient E/(th).
# The omitted coefficient in this basis is measured by h(b1+b3,-)/th.
eta = vadd(b1, b3)
values = [h(eta, x, G) / th for x in kondo_columns]
assert all(x.integral() for x in values)
assert all(divisible(x, th) for i, x in enumerate(values) if i != 7)
assert not divisible(values[7], th)

# Enumerate isotropic lines in D(P)=F3^4, q=+,+,-,-.
lines16 = []
for v in product(range(3), repeat=4):
    if not any(v):
        continue
    first = next(x for x in v if x)
    if first != 1:
        continue
    if (v[0] ** 2 + v[1] ** 2 - v[2] ** 2 - v[3] ** 2) % 3 == 0:
        lines16.append(v)
assert len(lines16) == 16

# All sixteen overlattices, not only one, are isometric to the displayed
# Kondo lattice.  Block sign changes and block swaps have two orbits of
# eight isotropic lines.  The following integral long reflection joins them.
v_switch = vadd(u, B, C, scale(th, vadd(e, scale(w, f))))
assert h(v_switch, v_switch, G) == E(6)
P_columns = ordinary_columns[1:]
assert all(divisible(h(v_switch, x, G), E(3)) for x in P_columns)
# Reflection x -> x-h(v_switch,x)/3*v_switch preserves P.
disc_basis = [scale(ONE / th, x) for x in (u, z, B, C)]
assert [h(v_switch, x, G) / 3 for x in disc_basis] == [ONE / th, ZERO, E(2) / th, E(2) / th]


def normalized3(x):
    x = tuple(a % 3 for a in x)
    a = next(a for a in x if a)
    return tuple((a0 * pow(a, -1, 3)) % 3 for a0 in x)


def disc_switch(x):
    k = (x[0] + 2 * x[2] + 2 * x[3]) % 3
    return normalized3((x[0] - k, x[1], x[2] - k, x[3] - k))


assert disc_switch((0, 1, 1, 0)) == (1, 1, 2, 1)
orbit = {(1, 0, 1, 0)}
pending = list(orbit)
while pending:
    x = pending.pop()
    images = [
        disc_switch(x),
        normalized3((x[1], x[0], x[2], x[3])),
        normalized3((x[0], x[1], x[3], x[2])),
    ]
    images += [normalized3(tuple(-a if i == j else a for i, a in enumerate(x))) for j in range(4)]
    for y in images:
        if y not in orbit:
            orbit.add(y)
            pending.append(y)
assert orbit == set(lines16)

# Long norm-six root: its complement in L3 is the first two basis vectors.
long_columns = [A, a1, a2, b1, b2, b3, c1, c2, c3, e, f]
assert gramof(long_columns, G) == blockdiag([[E(6)]], chain(2), G3, G3, GH)
long_det = det(columns_matrix(long_columns))
assert long_det.norm() == 4

# Earlier same-dimensional comparison: an extra cubic nodal hyperplane.
# This is retained as a separate certificate, not the codimension-one method.
t = scale(ONE / th, vadd(A, B, C))
r_extra = vadd(t, e, scale(w, f))
assert h(t, t, G) == E(6)
assert h(r_extra, r_extra, G) == E(3)
assert h(r_extra, e, G) == -(w * w) * th
assert h(r_extra, f, G) == th
assert not r_extra[0].integral()
assert all(x.integral() for x in scale(th, r_extra))
tr_e = vadd(e, scale((w - 1) * h(r_extra, e, G) / 3, r_extra))
assert tr_e == vadd(e, scale(-w, r_extra))
assert not all(x.integral() for x in tr_e)
assert h(scale(th, r_extra), scale(th, r_extra), G) == E(9)

print("Conventions: omega^2+omega+1=0; theta=1+2omega; h=bar(x)^T G y.")
print("Ordinary norm-3 root: complement 2 L1 + 2 L3 + H; index =", ordinary_det.norm())
print("Special roots R,S: norm 3, mutually orthogonal, all pairings in 3E.")
print("Integral isometry N = 2 L1 + L4 + L3 + H; determinant =", special_det)
print("Special R complement is the Kondo lattice L1 + L3 + L4 + H.")
print(
    "Ordinary section has",
    len(lines16),
    "isotropic discriminant lines / index-3 Kondo overlattices.",
)
print("Block symmetries plus an explicit norm-6 reflection act transitively on all 16 lines.")
print("One explicit Kondo overlattice: add (u+B)/theta; eta=b1+b3 gives its kernel condition.")
print("Long norm-6 section: L2 + 2 L3 + H; index of split lattice =", long_det.norm())
print(
    "Extra cubic mirror: norm 3 outside N; primitive same-line N vector has norm 9; tr_r(e)=e-omega*r."
)
print("All exact assertions passed.")
print("Special integral change-of-basis matrix (columns R,S,beta1..beta4,c1..c3,p,q):")
for row in columns_matrix(special_columns):
    print(" | ".join(map(str, row)))
