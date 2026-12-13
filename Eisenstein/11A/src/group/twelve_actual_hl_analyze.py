#!/usr/bin/env python3
"""Audit the thirteen actual source values at the single native eta marking."""

import os
from pathlib import Path
import ctypes, json, struct, subprocess
import numpy as np
import golay_cover_dictionary as C
import golay_parabolic_decode as D

HERE = Path(__file__).resolve().parent


def main():
    prefix = HERE / "twelve_actual_hl"
    data = prefix.with_name(prefix.name + "_values.bin").read_bytes()
    n = struct.unpack("<i", data[:4])[0]
    hp = np.frombuffer(data[4:112], dtype="<i4").copy()
    values = np.frombuffer(data[112:], dtype=C.DT).copy()
    assert n == len(values) == 13
    with np.load(HERE / "twelve_actual_hl_values.npz") as parent:
        assert np.array_equal(hp, parent["Hperm"])
        for field in C.DT.names:
            assert np.array_equal(values[field], parent["records"][field]), field
    so = HERE / "golay_cover_native.so"
    cpp = HERE / "golay_cover_native.cpp"
    if not so.exists() or so.stat().st_mtime < cpp.stat().st_mtime:
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(cpp),
                "-o",
                str(so),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(so))
    ptr = ctypes.c_void_p
    lib.gc_product.argtypes = [ptr, ptr, ptr, ptr]

    def mul(a, b):
        out = np.zeros(1, dtype=C.DT)
        lib.gc_product(a.ctypes.data, b.ctypes.data, out.ctypes.data, hp.ctypes.data)
        return out

    def mat(a):
        v = a["matrix"][0]
        bits = np.arange(27, dtype=np.uint32)
        return (((v[:27, None] >> bits) & 1) | (((v[27:, None] >> bits) & 1) << 1)).astype(np.uint8)

    def identity(a):
        z = mat(a)
        s = int(z[0, 0])
        return bool(
            s
            and np.array_equal(z, D.MUL[s, np.eye(27, dtype=np.uint8)])
            and int(a["raw_X"][0]) == 0
        )

    unit = np.zeros(1, dtype=C.DT)
    unit["matrix"][0] = C.packed_matrix(np.eye(27, dtype=np.uint8))

    def order(a):
        z = unit.copy()
        for k in range(1, 61):
            z = mul(z, a)
            if identity(z):
                return k
        raise AssertionError("Order exceeds 60 in the local group")

    queries = json.loads((HERE / "twelve_actual_hl_prepare.json").read_text())["queries"]
    assert all(q["raw_mark"] == q["final_raw_mark"] == 59378 for q in queries)
    orders = [order(values[i : i + 1]) for i in range(n)]
    pairs = [[order(mul(values[i : i + 1], values[j : j + 1])) for j in range(n)] for i in range(n)]
    assert orders == [2] * n and pairs[0][1:] == [2] * 12
    assert all(pairs[i][j] == 2 for i in range(4, 13) for j in range(i + 1, 13))
    result = {
        "verified": True,
        "shared_raw_mark": 59378,
        "exact_inherited_corner_nodes": 855778,
        "queries": [
            {"name": q["name"], "order": orders[i], "raw_X": int(values[i]["raw_X"])}
            for i, q in enumerate(queries)
        ],
        "pair_product_orders": pairs,
        "nine_actual_grid_nooses_pairwise_commute": True,
        "scope": "Thirteen closed HL words at the same relative marking.",
    }
    (HERE / "twelve_actual_hl_analyze.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS 13 involutions, 12 commuting with the origin, 9 commuting grid nooses.")


if __name__ == "__main__":
    main()
