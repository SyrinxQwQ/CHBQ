#!/usr/bin/env python3
"""Embed the Fi23 lattice and its retained normal marking in Allcock's code lattice."""

from pathlib import Path
import sys, json, itertools, time, math
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_decomp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar


def main():
    start = time.monotonic()
    oldpath = ROOT / "ten_c/roots/incidence_slice.json"
    old = json.loads(oldpath.read_text())
    lat = json.loads((HERE / "fi23_lattice_exact.json").read_text())
    oldA = np.array(old["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)
    points = old["projective_points_and_line_covectors"]
    th = np.array([1, 2], dtype=np.int64)
    codegen = (
        np.array(
            [[1] + [int(sum(x * y for x, y in zip(p, l)) % 3 == 0) for p in points] for l in points]
        )
        % 3
    )
    rank = 0
    for j in range(14):
        choices = np.flatnonzero(codegen[rank:, j])
        if not len(choices):
            continue
        z = rank + choices[0]
        codegen[[rank, z]] = codegen[[z, rank]]
        codegen[rank] = codegen[rank] * int(codegen[rank, j]) % 3
        for k in range(13):
            if k != rank:
                codegen[k] = (codegen[k] - codegen[k, j] * codegen[rank]) % 3
        rank += 1
    assert rank == 7
    code = {
        tuple((np.array(c) @ codegen[:rank]) % 3) for c in itertools.product(range(3), repeat=rank)
    }

    def inA(v):
        return tuple((v[:, 0] + v[:, 1]) % 3) in code

    normals = []
    for pt in [[0, 0, 1], [0, 1, 0], [1, 0, 0]]:
        z = np.zeros((14, 2), dtype=np.int64)
        z[1 + points.index(pt)] = th
        normals.append(z)
    nu1, nu2, nu3 = normals
    u11 = ar.mul(-nu1 - 2 * oldA[:, 0] + ar.mul(oldA[:, 1], th) + oldA[:, 2], -th)
    assert not np.any(u11 % 3)
    u11 = u11 // 3
    A = np.stack([u11] + [oldA[:, j] for j in [0, 1, 2, 3, 4, 5, 7, 8, 9, 10]], axis=1)
    B3 = 2 * oldA[:, 6] - ar.mul(oldA[:, 7], th) - oldA[:, 8]
    alpha = ar.mul(B3 + nu3, -th)
    assert not np.any(alpha % 3)
    alpha = alpha // 3
    M = np.stack([nu3, alpha, nu2], axis=1)
    assert all(inA(v) for v in list(A.transpose(1, 0, 2)) + list(M.transpose(1, 0, 2)))
    AG = np.zeros((14, 14, 2), dtype=np.int64)
    AG[:, :, 0] = np.diag([-1] + [1] * 13)
    N = np.array(lat["N_Gram"], dtype=np.int64)
    assert np.array_equal(ar.mm(ar.mm(ar.bar(A).transpose(1, 0, 2), AG), A), N)
    MG = np.zeros((3, 3, 2), dtype=np.int64)
    MG[:2, :2] = ar.chain(2)
    MG[2, 2] = [3, 0]
    assert np.array_equal(ar.mm(ar.mm(ar.bar(M).transpose(1, 0, 2), AG), M), MG)
    assert not ar.mm(ar.mm(ar.bar(M).transpose(1, 0, 2), AG), A).any()
    full = np.concatenate([M, A], axis=1)
    coordindex = abs(int(ar.e_to_z(full).det()))
    assert coordindex == 12 * 3**7
    f1 = np.array(lat["Fi22_normal_root"], dtype=np.int64)
    assert np.array_equal(ar.mul(A, f1[None, :, :]).sum(axis=1), nu1)

    # Complete preimages of divisibility conditions; used in positive
    # root ellipsoid enumerations, not an a priori height cutoff.
    NS = []
    for name, H, modulus in [("N3", N, 3), ("N2theta", ar.mul(N, -th) // 3, 2)]:
        if name == "N2theta":
            assert not np.any(ar.mul(N, -th) % 3)
        ZH = ar.e_to_z(H)
        sd, su, sv = smith_normal_decomp(ZH, domain=sp.ZZ)
        assert sd == su * ZH * sv and abs(int(sv.det())) == 1
        K = sv * sp.diag(*[modulus // math.gcd(abs(int(sd[i, i])), modulus) for i in range(22)])
        assert all(int(x) % modulus == 0 for x in ZH * K)
        NS.append(
            {
                "name": name,
                "modulus": modulus,
                "basis_real_columns": [list(map(int, K.row(i))) for i in range(22)],
                "index": abs(int(K.det())),
            }
        )
    out = {
        "verified": True,
        "scope": "Exact primitive normal/complement embedding and finite trace-search sublattices; no global homotopy asserted.",
        "ambient_convention": old["ambient_convention"],
        "points": points,
        "normal_labels": ["nu3", "alpha=(B3+nu3)/theta", "nu2"],
        "M_to_Allcock_columns": M.tolist(),
        "N_to_Allcock_columns": A.tolist(),
        "M_Gram": MG.tolist(),
        "N_Gram": N.tolist(),
        "M_plus_N_index_in_Allcock": 12,
        "M_plus_N_index_in_E14": coordindex,
        "nu1_restored_as_f1_exactly": True,
        "old_normal_columns_nu1_nu2_nu3": [x.tolist() for x in normals],
        "extra_trace_search_lattices": NS,
        "old_fan_normal_axis_matching": {
            "f123": "nu1 = new ordinary f1",
            "f213": "nu2 lies in retained M and is removed by effective rigidification",
        },
        "old_fan_transfer_status": "Axis labels verified; transfer of the old fan to the new ten-ball completion must be separately justified.",
        "seconds": time.monotonic() - start,
    }
    (HERE / "fi23_ambient_embedding.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS actual Allcock code membership, primitive M=L2+L1, full perpendicular N.")
    print("PASS f1 equals old physical normal nu1, no unit phase; retained nu2 lies in M.")
    print("PASS trace search sublattice indices:", [(x["name"], x["index"]) for x in NS])
    print("seconds", round(out["seconds"], 3))


if __name__ == "__main__":
    main()
