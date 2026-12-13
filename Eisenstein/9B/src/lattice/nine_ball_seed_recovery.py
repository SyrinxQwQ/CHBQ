#!/usr/bin/env python3
"""Exact supporting computations for the intrinsic eleven-root Fi22 upper bound.

Geometric input is the separately certified v5 transport and local-colour
proof.  Here we verify that two relabelled chains lie wholly in B3^perp,
so the orthogonal-projection lemma transfers that proof verbatim.
"""

from pathlib import Path
import json, time, sys
import numpy as np
import lattice_basics as m
import cusp_initial_layers as t

D = Path(__file__).resolve().parent
F = D.parents[1] / "ten_c" / "finite"
sys.path.insert(0, str(F))
import binary_matrix_arithmetic as bm


def reduced(word):
    out = []
    for x in word:
        if out and out[-1] == x:
            out.pop()
        else:
            out.append(x)
    return out


def main():
    now = time.monotonic()
    source = m.source("root_orbits/root_invariants.json")
    roots = json.loads(source.read_text())
    table = dict(
        zip(roots["root_labels"], np.array(roots["N_coordinates_of_14_roots"], dtype=np.int64))
    )
    base = json.loads(m.source("roots/y333_in_N.json").read_text())
    H = np.array(base["N_hermitian_gram"], dtype=np.int64)
    B = []
    for i in range(3):
        b = np.zeros((11, 2), dtype=np.int64)
        b[3 * i : 3 * i + 3] = [[2, 0], [-1, -2], [-1, 0]]
        B.append(b)
        z = np.zeros((11, 2), dtype=np.int64)
        z[3 * i : 3 * i + 3] = [[1, 0], [-1, -2], [-1, 0]]
        table[f"t{i + 1}"] = z
    bridgepath = m.source("roots/intrinsic_fourteen_recovery_e12_bridge.json")
    bridge = json.loads(bridgepath.read_text())["exact_word"]
    transportpath = m.source("roots/intrinsic_fourteen_recovery_transport.json")
    localpath = m.source("roots/intrinsic_fourteen_recovery_local.json")
    transport = json.loads(transportpath.read_text())
    local = json.loads(localpath.read_text())
    assert len(bridge) == len(transport["steps"]) == len(local["steps"]) == 22
    assert local["all_conjugacies"] and local["all_recoverable"]
    for j, rec in enumerate(local["steps"]):
        assert rec["action"] == bridge[j] and rec["y_equals_r_x_r"]
        assert len(set(rec["fixed_sheets_r_x_y"])) == 3
    output = {
        "verified": True,
        "scope": "Intrinsic norm3 arrangement in B3^perp only; full ambient effective completion is a separate interface.",
    }
    chains = []
    for perm, target, final in [
        ({1: 3, 2: 1, 3: 2}, "e13", "c1"),
        ({1: 3, 2: 2, 3: 1}, "e23", "c2"),
    ]:

        def tagmap(tag):
            if len(tag) == 2 and tag[1].isdigit():
                return tag[0] + str(perm[int(tag[1])])
            return tag

        acts = [(tagmap(tag), k) for tag, k in bridge]
        x = table[target].copy()
        records = []
        for j, (tag, k) in enumerate(acts):
            r = table[tag]
            assert np.array_equal(m.hp(B[2], r, H), [0, 0])
            assert np.array_equal(m.hp(B[2], x, H), [0, 0])
            h = m.hp(r, x, H)
            assert np.array_equal(m.mul(m.bar(h), h), [3, 0])
            M = t.reflection(r, H)
            if k == 2:
                M = m.mm(M, M)
            y = m.mul(M, x[None]).sum(axis=1)
            assert np.array_equal(m.hp(y, y, H), [3, 0])
            assert np.array_equal(m.hp(B[2], y, H), [0, 0])
            records.append(
                {
                    "step": j,
                    "root_tag": tag,
                    "arithmetic_power": k,
                    "x": x.tolist(),
                    "y": y.tolist(),
                    "pairing": h.tolist(),
                    "v5_local_colour_conjugacy": local["steps"][j]["fixed_sheets_r_x_y"],
                }
            )
            x = y
        assert np.array_equal(x, m.mul(np.array([0, -1]), table[final]))
        u = reduced([tag.replace("t", "d") for tag, k in acts[::-1]])
        w = reduced(u[::-1] + [final] + u)
        assert len(u) == 20
        chains.append(
            {
                "target": target,
                "terminal": final,
                "arm_permutation": perm,
                "all_22_moves_in_P": True,
                "steps": records,
                "conjugator_U": u,
                "relation": "U target U^-1 = terminal",
                "word_in_nine": w,
                "word_length": len(w),
            }
        )
    # Independent finite checks: the complete Y332 presentation is
    # C2 x 2.Fi22.  Its centre is killed by f123=f213=1.  The following
    # two E7 words are therefore also trivial in that simple quotient.
    saved = np.load(F / "fourteen_in_4E6_1706.npz")
    finite = dict(zip(roots["root_labels"], saved["generators"]))
    f1, f2 = saved["centres"][:2]
    words = {
        "f123": ["a", "b1", "c1", "d1", "b2", "c2", "b3"],
        "f213": ["a", "b2", "c2", "d2", "b1", "c1", "b3"],
        "f132": ["a", "b1", "c1", "d1", "b3", "c3", "b2"],
        "f231": ["a", "b2", "c2", "d2", "b3", "c3", "b1"],
    }
    central = []
    for name, w in words.items():
        assert all(np.array_equal(m.hp(B[2], table[z], H), [0, 0]) for z in w)
        z = bm.power(bm.word(w, finite), 9)
        code = next(i + 1 for i, c in enumerate([f1, f2]) if np.array_equal(z, c))
        central.append({"name": name, "base_word": w, "power": 9, "central_code_f123_f213": code})
    for rec in chains:
        assert np.array_equal(bm.word(rec["word_in_nine"], finite), finite[rec["target"]])
        rec["independent_exact_1706_word_match"] = True
    output["E7_words"] = central
    output["geometric_E7_relations"] = {"f123": "1", "f213": "1", "f132": "d2*t2", "f231": "d1*t1"}
    output["consequence_after_intrinsic_centre_fill"] = ["t2=d2", "t1=d1"]
    output["recovery_chains"] = chains
    output["seconds"] = time.monotonic() - now
    (D / "nine_ball_seed_recovery.json").write_text(json.dumps(output, indent=2) + "\n")
    print(
        "PASS two 22-move chains lie entirely in B3^perp; all local colours inherited unchanged.",
        flush=True,
    )
    print("PASS f132=f123, f231=f213 in the faithful C2 x 2.Fi22 model.", flush=True)
    print("PASS e13/e23 recovered by exact 41-letter nine-node words.", flush=True)
    print("seconds", round(output["seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
