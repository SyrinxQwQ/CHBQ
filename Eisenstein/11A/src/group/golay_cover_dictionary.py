#!/usr/bin/env python3
"""Calibrate the fourteen inherited CoverValues and decode Golay W completely.

All target lifts are calibrated from the existing 1706-dimensional certificate,
including its chosen central adjustments. The final odd parity bit is NOT
invented from the length of an open-path HL word.
"""

import os
from pathlib import Path
import argparse, ctypes, json, subprocess, time
import numpy as np
import golay_parabolic_decode as d

HERE = Path(__file__).resolve().parent
DT = np.dtype([("matrix", "<u4", (54,)), ("raw_X", "<u8"), ("features", "<u8", (3, 2, 46))])
assert DT.itemsize == 2432


def packed_matrix(m):
    out = np.zeros(54, dtype=np.uint32)
    for j in range(2):
        out[27 * j : 27 * (j + 1)] = (
            ((m >> j) & 1).astype(np.uint32) << np.arange(27, dtype=np.uint32)
        ).sum(axis=1, dtype=np.uint32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prior",
        type=Path,
        help="Re-extract the two certified ATLAS input CoverValues; otherwise use the bundled frozen inputs.",
    )
    arg = ap.parse_args()
    start = time.time()
    so = HERE / "golay_cover_native.so"
    if not so.exists() or so.stat().st_mtime < (HERE / "golay_cover_native.cpp").stat().st_mtime:
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(HERE / "golay_cover_native.cpp"),
                "-o",
                str(so),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(so))
    ptr = ctypes.c_void_p
    lib.gc_product.argtypes = [ptr, ptr, ptr, ptr]
    lib.gc_inverse.argtypes = [ptr, ptr, ptr]
    source = np.load(HERE / "golay_source_values.npz")
    hp = source["Hperm"].astype("<i4")
    I = np.zeros(1, dtype=DT)
    I["matrix"][0] = packed_matrix(np.eye(27, dtype=np.uint8))

    def mul(a, b):
        c = np.zeros(1, dtype=DT)
        lib.gc_product(a.ctypes.data, b.ctypes.data, c.ctypes.data, hp.ctypes.data)
        return c

    def inv(a):
        c = np.zeros(1, dtype=DT)
        lib.gc_inverse(a.ctypes.data, c.ctypes.data, hp.ctypes.data)
        return c

    def mat(a):
        m = a["matrix"][0]
        return (
            ((m[:27, None] >> np.arange(27, dtype=np.uint32)) & 1)
            | (((m[27:, None] >> np.arange(27, dtype=np.uint32)) & 1) << 1)
        ).astype(np.uint8)

    def eq(a, b):
        z = d.mm(mat(a), d.inverse(mat(b)))
        s = int(z[0, 0])
        return bool(
            s
            and np.array_equal(z, d.MUL[s, np.eye(27, dtype=np.uint8)])
            and int(a["raw_X"][0]) == int(b["raw_X"][0])
        )

    def evaluate(w, gens):
        out = I.copy()
        for x in w:
            out = mul(out, gens[abs(x) - 1] if x > 0 else inv(gens[abs(x) - 1]))
        return out

    frozen = HERE / "golay_cover_AB_inputs.npz"
    slpfile = HERE / "golay_cover_fourteen_slp.json"
    if arg.prior:
        F = arg.prior / "finite"
        ex = np.load(F / "exterior_1702_intertwiner.npz")
        cg = np.load(F / "cover_glue_data.npz")
        v = ex["AB_glue_lifts"].copy()
        v[:, :, 2] = d.BAR[v[:, ex["H3_permutation"], 2]]
        AB = []
        for i, tag in enumerate(["A", "B"]):
            c = I.copy()
            c["matrix"][0] = packed_matrix(ex[tag + "27"])
            c["raw_X"][0] = int(cg["X_" + tag][0, 0]) + 2 * int(cg["X_" + tag][0, 1])
            for j in range(3):
                for p in range(2):
                    b = np.packbits((v[i, :, j] >> p) & 1, bitorder="little")
                    c["features"][0, j, p].view(np.uint8)[: len(b)] = b
            AB.append(c)
        np.savez_compressed(frozen, AB=np.concatenate(AB))
        slpfile.write_bytes((F / "atlas_fourteen_slp.json").read_bytes())

    else:
        AB = [v.reshape(1) for v in np.load(frozen)["AB"]]
    slp = json.loads(slpfile.read_text())
    seed = evaluate(slp["root_seed_word"] * slp["root_seed_power"], AB)
    conj = [evaluate(w, AB) for w in slp["conjugating_generator_words"]]
    big = np.load(HERE / "parent_fourteen_1706.npz")["generators"]
    allgen = []
    shifts = []
    for i, entry in enumerate(slp["root_conjugators"]):
        c = evaluate(entry["conjugator"], conj)
        g = mul(mul(c, seed), inv(c))
        assert np.array_equal(mat(g), source["old14_matrices27"][i]), entry["tag"]
        raw = int(big[i, -2, 0]) & 3
        shifts.append(int(g["raw_X"][0]) ^ raw)
        g["raw_X"][0] = raw
        assert eq(mul(g, g), I)
        allgen.append(g)
    np.savez_compressed(
        HERE / "golay_fourteen_cover_values.npz", records=np.concatenate(allgen), Hperm=hp
    )
    tags = [x["tag"] for x in slp["root_conjugators"]]
    dic = ["a", "b2", "c2", "e23", "c3", "b3", "s", "e12", "d3"]
    gens = {x: allgen[tags.index(y)] for x, y in zip(d.q.LABELS, dic)}
    dec = json.loads((HERE / "golay_parabolic_decode.json").read_text())
    target = I.copy()
    target["matrix"][0] = packed_matrix(source["matrices27"][0])
    target["raw_X"][0] = source["raw_X"][0]
    target["features"][0] = source["features"][0].reshape(3, 2, 46)
    out = I.copy()
    for x in dec["decoded_word"]:
        out = mul(out, gens[x])
    if dec["projective_remaining_d1"]:
        out = mul(allgen[3], out)
    residual = mul(target, inv(out))
    z = mat(residual)
    s = int(z[0, 0])
    assert np.array_equal(z, d.MUL[s, np.eye(27, dtype=np.uint8)])
    result = {
        "scope": "Complete 4.E6 finite value in the fixed old14/Q222 dictionary; odd full-parent parity remains a separate geometric calibration.",
        "parent": "native A",
        "old14_central_calibration_shifts": shifts,
        "remaining_projective_scalar": s,
        "remaining_raw_X": int(residual["raw_X"][0]),
        "remaining_A_code": (
            (int(residual["raw_X"][0]) >> 1) | ((int(residual["raw_X"][0]) & 1) << 1)
        ),
        "d1_exponent": dec["projective_remaining_d1"],
        "Q222_word": dec["decoded_word"],
        "word_length": len(dec["decoded_word"]),
        "all_fourteen_involutions_checked": True,
        "verified": True,
        "elapsed_seconds": time.time() - start,
    }
    (HERE / "golay_cover_dictionary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS",
        {
            k: result[k]
            for k in [
                "remaining_projective_scalar",
                "remaining_raw_X",
                "remaining_A_code",
                "d1_exponent",
                "word_length",
                "elapsed_seconds",
            ]
        },
    )


if __name__ == "__main__":
    main()
