#!/usr/bin/env python3
"""Exact finite local calculation; global cover proof is in the companion note."""

from collections import Counter
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def mul(a, b):
    return np.stack(
        (
            a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1],
            a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0] - a[..., 1] * b[..., 1],
        ),
        axis=-1,
    )


def bar(a):
    return np.stack((a[..., 0] - a[..., 1], -a[..., 1]), axis=-1)


def mm(a, b):
    return mul(a[:, :, None, :], b[None, :, :, :]).sum(axis=1)


def eye(n):
    out = np.zeros((n, n, 2), dtype=np.int64)
    out[:, :, 0] = np.eye(n, dtype=np.int64)
    return out


def chain(n):
    gram = 3 * eye(n)
    for i in range(n - 1):
        gram[i, i + 1] = [-1, -2]
        gram[i + 1, i] = [1, 2]
    return gram


def generators(n):
    gram = chain(n)
    ident = eye(n)
    result = []
    for i in range(n):
        v = ident[:, i]
        row = mul(bar(v[:, None, :]), gram).sum(axis=0)
        num = mul(mul(v[:, None, :], row[None, :, :]), np.array([-1, 1]))
        assert not np.any(num % 3)
        result.append(ident + num // 3)
    return result


def power(x, n):
    out = eye(len(x))
    for _ in range(n):
        out = mm(out, x)
    return out


def closure(gens):
    ident = eye(len(gens[0]))
    todo = [ident]
    seen = {tuple(ident.ravel())}
    for x in todo:
        for y in gens:
            z = mm(x, y)
            key = tuple(z.ravel())
            if key not in seen:
                seen.add(key)
                todo.append(z)
    return todo


def main():
    ident = eye(3)
    gram = chain(3)
    gens = generators(3)
    prod = ident.copy()
    for g in gens:
        prod = mm(prod, g)
    omega = np.array([0, 1], dtype=np.int64)
    assert np.array_equal(power(prod, 4), mul(ident, omega))
    group = closure(gens)
    assert len(group) == 648
    for g in group:
        assert np.array_equal(mm(mm(bar(g).transpose(1, 0, 2), gram), g), gram)
    normal = ident[:, :2]
    r = np.array([[-1, 0], [1, 2], [2, 0]], dtype=np.int64)
    assert not np.any(mm(mm(bar(normal).transpose(1, 0, 2), gram), r[:, None, :]))
    assert np.array_equal(
        mm(mm(bar(r[:, None, :]).transpose(1, 0, 2), gram), r[:, None, :])[0, 0], [6, 0]
    )
    stab = []
    scalar = []
    kernel = []
    transverse = Counter()
    for g in group:
        if np.any(g[2, :2]):
            continue
        gr = mm(g, r[:, None, :])[:, 0]
        assert not np.any(gr[2] % 2)
        alpha = gr[2] // 2
        assert np.array_equal(gr, mul(r, alpha))
        stab.append(g)
        transverse[tuple(map(int, alpha))] += 1
        if np.array_equal(alpha, [1, 0]):
            kernel.append(g)
        lam = g[0, 0]
        if np.array_equal(g[:, :2], mul(normal, lam)):
            scalar.append({"normal_scalar": lam.tolist(), "transverse_scalar": alpha.tolist()})
    assert len(stab) == 72 and len(kernel) == 24 and len(scalar) == 6
    assert set(transverse.values()) == {24}
    assert set(transverse) == {(1, 0), (0, 1), (-1, -1)}
    p4 = eye(4)
    for g in generators(4):
        p4 = mm(p4, g)
    assert np.array_equal(power(p4, 10), mul(eye(4), omega))
    data = {
        "verified": True,
        "scope": "Exact finite local root and phase actions; global sign cover is proved separately.",
        "G_L3_order": len(group),
        "L2_normalizer_order": len(stab),
        "tangential_kernel_order": len(kernel),
        "tangential_quotient_order": len(transverse),
        "normal_L2_frame": "first two chain coordinate vectors",
        "perpendicular_vector": r.tolist(),
        "perpendicular_vector_norm": 6,
        "P3_power_4_scalar": [0, 1],
        "P4_power_10_scalar": [0, 1],
        "scalar_normal_actions": scalar,
        "transverse_eigenvalue_histogram": {str(k): v for k, v in transverse.items()},
        "raw_generic_multiplicities": {"ordinary": 3, "filled_L3": 24},
        "effective_projective_generic_orders": {"ordinary": 3, "filled_L3": 3},
        "normalized_base_multiplicities": {"ordinary": 1, "filled_L3": 8},
        "signs": {"ordinary_meridian": -1, "filled_meridian": 1},
        "automorphic_weight": 24,
        "square_root_weight": 12,
    }
    (HERE / "fi23_tube_sign_certificate.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
