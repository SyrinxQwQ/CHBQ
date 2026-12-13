#!/usr/bin/env python3
"""Exact arithmetic for M=2L1 in 3L4+H and its eleven-dimensional ball.

Scope is deliberately arithmetic: root coordinates, discriminant action,
scalar kernels and arithmetic images of words. This does not claim based
braid identities or a presentation for a completed orbifold group.
"""

from pathlib import Path
from itertools import product
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
ONE = np.array([1, 0], dtype=object)
OM = np.array([0, 1], dtype=object)
OM2 = np.array([-1, -1], dtype=object)
TH = np.array([1, 2], dtype=object)


def mul(a, b):
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    return np.stack(
        [
            a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1],
            a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0] - a[..., 1] * b[..., 1],
        ],
        axis=-1,
    )


def bar(a):
    a = np.asarray(a, dtype=object)
    return np.stack([a[..., 0] - a[..., 1], -a[..., 1]], axis=-1)


def mm(a, b):
    return mul(a[:, :, None, :], b[None, :, :, :]).sum(axis=1)


def gram(a, g):
    return mm(mm(bar(a).transpose(1, 0, 2), g), a)


def ez(a):
    n, m = a.shape[:2]
    out = sp.zeros(2 * n, 2 * m)
    for i in range(n):
        for j in range(m):
            x, y = map(sp.Rational, a[i, j])
            out[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = sp.Matrix([[x, -y], [y, x - y]])
    return out


def real_gram(a):
    n = len(a)
    out = sp.zeros(2 * n)
    for i in range(n):
        for j in range(n):
            x, y = map(sp.Rational, a[i, j])
            b = sp.Matrix([[2 * x - y, -x - y], [-x + 2 * y, 2 * x - y]]) / 3
            assert all(z.q == 1 for z in b)
            out[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = b
    assert out == out.T
    return out


def chain(n):
    a = np.zeros((n, n, 2), dtype=object)
    for i in range(n):
        a[i, i] = [3, 0]
    for i in range(n - 1):
        a[i, i + 1] = -TH
        a[i + 1, i] = TH
    return a


def vec(n, d):
    a = np.zeros((n, 2), dtype=object)
    for k, x in d.items():
        a[k] = x
    return a


def identity(n):
    a = np.zeros((n, n, 2), dtype=object)
    a[:, :, 0] = np.eye(n, dtype=int)
    return a


def power(a, n):
    b = identity(len(a))
    while n:
        if n % 2:
            b = mm(b, a)
        a = mm(a, a)
        n //= 2
    return b


def frac_key(x):
    return tuple(z - sp.floor(z) for z in x)


def arr(a):
    return np.vectorize(int)(a).tolist()


def main():
    ag = np.zeros((14, 14, 2), dtype=object)
    for o in [0, 4, 8]:
        ag[o : o + 4, o : o + 4] = chain(4)
    ag[12, 13] = TH
    ag[13, 12] = -TH
    aq = real_gram(ag)
    assert aq.det() == 1
    normals = []
    for o in [4, 8]:
        normals.append(vec(14, {o: -TH, o + 1: [-2, 0], o + 2: TH, o + 3: ONE}))
    normal = np.stack(normals, axis=1)
    keep = [0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13]
    emb = identity(14)[:, keep]
    g = gram(emb, ag)
    assert np.array_equal(
        gram(normal, ag), np.array([[[3, 0], [0, 0]], [[0, 0], [3, 0]]], dtype=object)
    )
    assert not mm(mm(bar(normal).transpose(1, 0, 2), ag), emb).any()
    assert np.array_equal(g[:4, :4], chain(4))
    assert np.array_equal(g[4:7, 4:7], chain(3))
    assert np.array_equal(g[7:10, 7:10], chain(3))
    complete = np.concatenate([normal, emb], axis=1)
    cz = ez(complete)
    czi = cz.inv()
    assert abs(cz.det()) == 9
    primitive = {}
    for name, b in [("M", normal), ("N", emb)]:
        sn = smith_normal_form(ez(b), domain=sp.ZZ)
        dd = [abs(int(sn[j, j])) for j in range(sn.cols)]
        assert dd == [1] * sn.cols
        primitive[name] = dd
    q = real_gram(g)
    sn = smith_normal_form(q, domain=sp.ZZ)
    snf = sorted(abs(int(sn[i, i])) for i in range(24))
    assert q.det() == 9 and snf == [1] * 22 + [3, 3]
    # Positivity of the L4,L3,L3 blocks and one split Hermitian plane.
    for n in [3, 4]:
        r = real_gram(chain(n))
        assert all(r[:j, :j].det() > 0 for j in range(1, 2 * n + 1))
    assert np.array_equal(g[10:, 10:], np.array([[[0, 0], TH], [-TH, [0, 0]]], dtype=object))

    roots = {"a": vec(12, {10: ONE, 11: OM2})}
    labels = ["a"]
    for j, o, n in [(1, 0, 4), (2, 4, 3), (3, 7, 3)]:
        for s, d in [
            ("b", {o + n - 1: -ONE, 11: -ONE}),
            ("c", {o + n - 2: ONE}),
            ("d", {o + n - 3: -ONE}),
        ]:
            roots[f"{s}{j}"] = vec(12, d)
            labels.append(f"{s}{j}")
        if n == 4:
            roots["e1"] = vec(12, {0: ONE})
            labels.append("e1")
            roots["f1"] = vec(12, {0: -TH, 1: [-2, 0], 2: TH, 3: ONE})
            labels.append("f1")
    b = np.stack([roots[s] for s in labels], axis=1)
    y = np.zeros((12, 12, 2), dtype=object)
    for i in range(12):
        y[i, i] = [3, 0]
    edges = []
    for arm in [["b1", "c1", "d1", "e1", "f1"], ["b2", "c2", "d2"], ["b3", "c3", "d3"]]:
        for s, t in zip(["a"] + arm[:-1], arm):
            i, j = labels.index(s), labels.index(t)
            y[i, j] = -TH
            y[j, i] = TH
            edges.append([s, t])
    assert np.array_equal(gram(b, g), y)
    assert abs(ez(b).det()) == 1
    e = identity(12)

    def refl(r):
        row = mul(bar(r[:, None, :]), g).sum(axis=0)
        t = e + mul(
            mul(r[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=object)
        ) / sp.Integer(3)
        assert all(sp.Rational(v).q == 1 for v in t.flat)
        assert np.array_equal(gram(t, g), g) and np.array_equal(power(t, 3), e)
        return t

    rr = {s: refl(r) for s, r in roots.items()}
    word_certificates = []
    for i, j, k in [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)]:
        w = ["a", f"b{i}", f"c{i}", f"d{i}", f"b{j}", f"c{j}", f"b{k}"]
        p = e
        for s in w:
            p = mm(p, rr[s])
        assert np.array_equal(power(p, 9), e)
        word_certificates.append(
            {
                "word": w,
                "power": 9,
                "arithmetic_matrix": "I12",
                "does_not_determine_completed_meridian_word": True,
            }
        )

    # Enumerate all nine discriminant classes exactly.
    qi = q.inv()
    classes = {tuple([sp.Rational(0)] * 24)}
    for i in range(24):
        classes |= {frac_key(sp.Matrix(x) + j * qi[:, i]) for x in list(classes) for j in range(3)}
    assert len(classes) == 9
    zero = tuple([sp.Rational(0)] * 24)
    nz = sorted(classes - {zero})
    u = sp.Matrix(nz[0])
    line = {frac_key(j * u) for j in range(3)}
    v = sp.Matrix(next(x for x in nz if x not in line))
    coords = list(product(range(3), repeat=2))
    vectors = [sp.Matrix(frac_key(i * u + j * v)) for i, j in coords]
    index = {frac_key(x): i for i, x in enumerate(vectors)}
    qvals = [(x.T * q * x)[0] % 2 for x in vectors]
    omz = sp.diag(*([sp.Matrix([[0, -1], [1, -1]])] * 12))
    omega = [index[frac_key(omz * x)] for x in vectors]
    assert omega == list(range(9))
    aut = []
    for a0, a1, a2, a3 in product(range(3), repeat=4):
        if (a0 * a3 - a1 * a2) % 3 == 0:
            continue
        mat = [[a0, a1], [a2, a3]]
        p = [coords.index(((a0 * i + a1 * j) % 3, (a2 * i + a3 * j) % 3)) for i, j in coords]
        if all(qvals[p[i]] == qvals[i] for i in range(9)):
            aut.append({"matrix": mat, "permutation": p})
    assert len(aut) == 8
    scalar = []
    for sign, k in product([1, -1], range(3)):
        p = [index[frac_key(sign * omz**k * x)] for x in vectors]
        scalar.append({"sign": sign, "omega_power": k, "permutation": p})
    assert len({tuple(x["permutation"]) for x in scalar}) == 2
    stable_scalar = [x for x in scalar if x["permutation"] == list(range(9))]
    assert len(stable_scalar) == 3 and all(x["sign"] == 1 for x in stable_scalar)

    # Explicit integral isometries realize every discriminant automorphism.
    s2 = sp.eye(24)
    s3 = sp.eye(24)
    sw = sp.eye(24)
    for i in range(8, 14):
        s2[i, i] = -1
    for i in range(14, 20):
        s3[i, i] = -1
    for i in range(8, 14):
        sw[i, i] = sw[i + 6, i + 6] = 0
        sw[i, i + 6] = sw[i + 6, i] = 1
    realized = []
    for a0, a1, a2 in product(range(2), repeat=3):
        t = s2**a0 * s3**a1 * sw**a2
        assert t.T * q * t == q and t * omz == omz * t
        p = [index[frac_key(t * x)] for x in vectors]
        realized.append({"sign2": a0, "sign3": a1, "swap": a2, "permutation": p})
    assert {tuple(x["permutation"]) for x in realized} == {tuple(x["permutation"]) for x in aut}
    # The three projectively invisible scalars extend fixing the normal vectors.
    kappas = []
    for k in range(3):
        t = cz * sp.diag(sp.eye(4), omz**k) * czi
        assert all(z.q == 1 for z in t) and t.T * aq * t == aq
        assert t * ez(normal) == ez(normal)
        kappas.append(
            {
                "omega_power": k,
                "Allcock_integer_matrix": [[int(z) for z in row] for row in t.tolist()],
            }
        )
    minus = cz * sp.diag(sp.eye(4), -sp.eye(24)) * czi
    assert any(z.q != 1 for z in minus)

    # Actual scalar compensation is a square word in the two normal meridians.
    def ambient_refl(r):
        row = mul(bar(r[:, None, :]), ag).sum(axis=0)
        return identity(14) + mul(
            mul(r[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=object)
        ) / sp.Integer(3)

    rn = [ambient_refl(r) for r in normals]
    znormal = mm(power(rn[0], 2), power(rn[1], 2))
    kap1 = cz * sp.diag(sp.eye(4), omz) * czi
    ambient_omega = sp.diag(*([sp.Matrix([[0, -1], [1, -1]])] * 14))
    assert ez(znormal) == ambient_omega**2 * kap1
    out = {
        "verified": True,
        "scope": "Exact arithmetic only. No global completed-orbifold or based-meridian presentation is inferred.",
        "ambient": "3L4+H, integral Eisenstein chain basis; underlying even unimodular real lattice",
        "M": "2L1; normal vectors nu2,nu3 in separate L4 factors",
        "N": "L4+2L3+H; Eisenstein signature (11,1)",
        "M_columns": arr(normal),
        "N_columns": arr(emb),
        "N_Gram": arr(g),
        "M_N_gluing_index": 9,
        "primitive_Smith": primitive,
        "N_real_determinant": 9,
        "N_real_Smith": snf,
        "Y533_labels": labels,
        "Y533_root_columns": arr(b),
        "Y533_Gram": arr(y),
        "Y533_edges": edges,
        "Y533_real_basis_index": 1,
        "E7_arithmetic_word_certificates": word_certificates,
        "discriminant_coordinates": coords,
        "discriminant_vectors": [[str(z) for z in x] for x in vectors],
        "discriminant_q": [str(z) for z in qvals],
        "discriminant_omega": omega,
        "discriminant_E_linear_isometry_order": 8,
        "discriminant_automorphisms": aut,
        "scalar_discriminant_actions": scalar,
        "scalar_discriminant_image_order": 2,
        "explicit_discriminant_isometries": realized,
        "stable_projective_scalar_kernel_order": 3,
        "stable_scalar_kernel": stable_scalar,
        "stable_U_projective_image_index_in_full_PU": 4,
        "stable_scalars_extend_pointwise_M": kappas,
        "I_M_direct_sum_minus_I_N_is_integral": False,
        "projective_scalar_compensation": {
            "kappa": "I_M direct-sum omega I_N",
            "projectively_equal_representative": "omega^2 I_M direct-sum I_N",
            "actual_ambient_word": "R_nu2^2 R_nu3^2",
            "completed_square_word_value": "1 after imposing each meridian square=1",
            "does_not_identify_physical_normal_involutions": True,
        },
        "geometric_caution": "A chosen completion and its rigidification remain separate input. Arithmetic images of E7 words are all identity and cannot establish whether their completed images survive.",
    }
    (HERE / "eleven_a_lattice_exact.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS M=2L1 primitive, N=L4+2L3+H primitive; gluing index9.")
    print("PASS signature(11,1), real det9, Smith1^22,3,3.")
    print("PASS Y533 twelve roots form a literal integral E-basis.")
    print("PASS all six E7 words have trivial arithmetic image.")
    print(
        "PASS discriminant C3^2, E-linear orthogonal group order8; all realized by explicit integral isometries."
    )
    print(
        "PASS scalar discriminant image order2; stable projective scalar kernel mu3; projective index4."
    )
    print("PASS I_M+omega I_N integral; I_M-I_N not integral.")


if __name__ == "__main__":
    main()
