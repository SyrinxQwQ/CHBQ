#!/usr/bin/env python3
"""Independent integral K/P and physical anti-gluing audit for grid markings.

The eight maps are read from the already certified actual vanishing-root
interface.  No finite representation, access path, or monodromy matching
is substituted for the discriminant calculation below.
"""

from pathlib import Path
from itertools import product
import json, time
import numpy as np
import sympy as sp
import lattice_exact as a
from baby_4l1_q222_lattice import old_model

HERE = Path(__file__).resolve().parent


def frac(v):
    return tuple(t - sp.floor(t) for t in v)


def normline(v):
    v = np.asarray(v, dtype=int).reshape(-1) % 3
    if not np.any(v):
        return tuple(map(int, v))
    v = v * int(v[np.flatnonzero(v)[0]]) % 3
    return tuple(map(int, v))


def main():
    started = time.time()
    data = json.loads((HERE.parent / "geometry/kondo_grid_interface.json").read_text())
    ag, _, _, _, M, P, pg = old_model()
    B = a.vec(10, {2: a.ONE, 3: -a.TH, 4: -2 * a.ONE})
    C = a.vec(10, {5: a.ONE, 6: -a.TH, 7: -2 * a.ONE})
    D = np.stack([a.identity(10)[:, 0], a.identity(10)[:, 1], B, C], axis=1)
    Dz = a.ez(a.mul(D, -a.TH) / sp.Integer(3))
    zz = list(product(range(3), repeat=4))
    dfrac = {frac(sum((Dz[:, 2 * k] * x[k] for k in range(4)), sp.zeros(20, 1))): x for x in zz}
    assert len(dfrac) == 81
    Mz = a.ez(a.mul(M, -a.TH) / sp.Integer(3))
    mfrac = {frac(sum((Mz[:, 2 * k] * x[k] for k in range(4)), sp.zeros(28, 1))): x for x in zz}
    Pz = a.ez(P)
    # anti(v) is the unique normal coefficient vector with v+m/theta integral.
    anti = sp.Matrix.hstack(*(sp.Matrix(mfrac[frac(-Pz * Dz[:, 2 * k])]) for k in range(4)))
    assert int(anti.det()) % 3
    maps = []
    records = []
    for rec in data["all_unit_compatible_markings"]:
        L = sp.Matrix(rec["native_to_fixed_P_rational_Z_matrix"])
        classes = {dfrac[frac(L[:, j])] for j in range(20)}
        nz = {normline(x) for x in classes if any(x)}
        assert len(nz) == 1
        v = next(iter(nz))
        geo = normline((v[1], -v[0], v[2], v[3]))
        line_set = {tuple(int(t) % 3 for t in sp.Matrix(v) * i) for i in range(3)}
        assert classes <= line_set
        assert abs(L.det()) == sp.Rational(1, 3)
        maps.append(L)
        records.append(
            {
                "bits": rec["exclusive_neighbour_bits"],
                "K_over_P_line_in_Q222_discriminant_basis": list(v),
                "K_over_P_line_in_geometry_discriminant_basis": list(geo),
                "physical_anti_glue_line": list(normline(anti * sp.Matrix(v))),
                "native_to_P_real_determinant_absolute": "1/3",
            }
        )
    bybits = {tuple(r["bits"]): i for i, r in enumerate(records)}
    ia = bybits[(0, 0, 1)]
    ib = bybits[(1, 1, 0)]
    T = maps[ib] * maps[ia].inv()
    assert all(t.q == 1 for t in T) and abs(T.det()) == 1
    assert T.T * a.real_gram(pg) * T == a.real_gram(pg)
    action = sp.Matrix.hstack(*(sp.Matrix(dfrac[frac(T * Dz[:, 2 * k])]) for k in range(4)))
    # Work with rational inverse then reduce; its denominator is prime to3.
    anti_np = np.array(anti, dtype=np.int64) % 3
    ainv = np.array(
        anti.inv().applyfunc(lambda x: int(x.p) * pow(int(x.q), -1, 3) % 3), dtype=np.int64
    )
    physical = anti_np @ np.array(action, dtype=np.int64) @ ainv % 3
    hist = {}
    examples = []
    for v in zz:
        x = np.array(v, dtype=np.int64)
        y = physical @ x % 3
        pair = (int(np.count_nonzero(x)), int(np.count_nonzero(y)))
        hist[str(pair)] = hist.get(str(pair), 0) + 1
        if pair in ((1, 4), (4, 1)) and len(examples) < 8:
            examples.append({"physical_class": list(v), "image": y.tolist()})
    assert sum(hist.values()) == 81
    out = {
        "verified": True,
        "scope": "Integral discriminant audit. No candidate is identified with the actual complete relative normal frame by its K/P line alone.",
        "Q222_discriminant_basis": ["u_old/theta", "z_old/theta", "B/theta", "C/theta"],
        "geometry_discriminant_basis": ["z_old/theta", "-u_old/theta", "B/theta", "C/theta"],
        "physical_normal_order": ["f1=L4", "d1=-L8", "nu2=L6", "nu3=L10"],
        "Q222_to_physical_anti_glue_matrix": np.array(anti, dtype=int).tolist(),
        "eight_markings": records,
        "A_compatible_choices": [[0, 0, 1], [1, 1, 0]],
        "gA_compatible_choices": [[0, 1, 0], [1, 0, 1]],
        "A_choice_001_to_110_discriminant_action": np.array(action, dtype=int).tolist(),
        "A_choice_001_to_110_physical_discriminant_action": physical.tolist(),
        "physical_support_transition_counts": hist,
        "support_one_four_examples": examples,
        "remaining_condition": "Choose the complete physical normal anti-gluing/relative frame, not only the native K/P overlattice line.",
        "seconds": time.time() - started,
    }
    (HERE / "grid_parent_marking_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
