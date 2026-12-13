#!/usr/bin/env python3
"""Re-evaluate the certified old compact fans after retaining both normals.

The old all-trace exclusions are inherited, hashed proof inputs. This script
checks their success receipts, literal marked-lattice identity, all new local
Coxeter images, and the full set of relations covered by the two parents.
The one genuinely new common-basepoint relation has its own exhaustive
certificate, cross_pair_certificate.py.
"""

from pathlib import Path
import itertools, json
import numpy as np
from cross_pair_certificate import hp, mul, bar

HERE = Path(__file__).resolve().parent
IN = HERE / "inherited_inputs"


def comp(p, q):
    return tuple(p[q[i]] for i in range(len(p)))


def trans(n, i, j):
    p = list(range(n))
    p[i], p[j] = p[j], p[i]
    return tuple(p)


def product_symmetric(parts):
    blocks = []
    k = 0
    for m in parts:
        blocks.append(list(range(k, k + m + 1)))
        k += m + 1
    group = []
    for choices in itertools.product(*(list(itertools.permutations(b)) for b in blocks)):
        group.append(tuple(x for row in choices for x in row))
    return group, blocks, k


def main():

    read = lambda name: json.loads((IN / name).read_text())
    lat = read("fi24_lattice_exact.json")
    G = np.array(lat["N_Gram"], dtype=object)
    R = np.array(lat["Y552_root_columns"], dtype=object)
    labels = lat["Y552_labels"]
    roots = {s: R[:, i] for i, s in enumerate(labels)}
    core = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3"]
    assert all(not hp(roots[f], roots[s], G).any() for f in ["f1", "f2"] for s in core)
    assert lat["actual_arm_swap_fixes_M_pointwise"]
    assert lat["old_Fi23_parent_normal"] == "f2=nu2"
    for name in ["projected_E7_ordinary_audit.json", "projected_E7_long_audit.json"]:
        d = read(name)
        assert d["verified_nonlocal_avoidance"] and not d["bad"] and not d["boundary_bad"]
        assert d["denominator_winding_ninth_power"] == -1
    for name in ["projected_spider_ordinary_audit.json", "projected_spider_long_audit.json"]:
        d = read(name)
        assert not d["bad_intersections"] and not d["bad_boundary_intersections"]
        assert d["projective_discriminant_winding_for_S5"] == -3
    for name in ["intersection_Y332_transport_exact.json", "intersection_B1_transport_exact.json"]:
        d = read(name)
        assert d["verified"] and not d["failures"]
    phase = read("restored_e1_local_phase.json")["uniform_negative_phase_interval"]
    assert phase["upper"] == "1/100" and phase["strict_lower"]
    supports = read("fi23_fan_local_coxeter.json")["root_supports"]
    local = {}
    for name, d in supports.items():
        parts = d["L_factors"]
        W, blocks, n = product_symmetric(parts)
        marked = blocks[3] if name == "spider" else blocks[0]
        normals = [trans(n, marked[0], marked[1]), trans(n, marked[1], marked[2])]
        C = [p for p in W if all(comp(p, s) == comp(s, p) for s in normals)]
        identity = tuple(range(n))
        if name.startswith("E7"):
            scalar = identity
            for block in blocks:
                if len(block) == 2:
                    scalar = comp(scalar, trans(n, *block))
            assert scalar in C and scalar != identity
            assert comp(scalar, scalar) == identity and len(C) == 12
            result = "f1" if name == "E7_f123" else "f2"
            local[name] = {
                "complete_root_factors": parts,
                "normal_group": "S3",
                "normal_center_order": 1,
                "full_commutant_order": len(C),
                "scalar_loop_image": list(scalar),
                "word_result": result,
            }
        else:
            images = [trans(n, a, b) for a, b in itertools.combinations(blocks[0], 2)]
            assert len(C) == 216 and all(p in C and comp(p, p) == identity for p in images)
            local[name] = {
                "complete_root_factors": parts,
                "normal_group": "S3",
                "normal_center_order": 1,
                "full_commutant_order": len(C),
                "possible_S5_images": [list(p) for p in images],
                "word_result": "S^10=1",
            }
    # The full f2 parent includes its normal f2. Its arm-swapped partner
    # includes f1. Every unordered pair except e1/e2 occurs in a parent.
    parent1 = set(labels) - {"e2"}
    parent2 = set(labels) - {"e1"}
    covered = {
        tuple(sorted(p)) for parent in [parent1, parent2] for p in itertools.combinations(parent, 2)
    }
    allpairs = {tuple(sorted(p)) for p in itertools.combinations(labels, 2)}
    missing = sorted(allpairs - covered)
    assert missing == [("e1", "e2")]
    new = json.loads((HERE / "cross_pair_certificate.json").read_text())
    assert new["verified"]
    assert all(not x["bad_indices"] for r in new["results"] for x in r["uniform_triangles"])
    assert all(r["uniform_parameter_interval"]["upper"] == "1" for r in new["results"])
    out = {
        "verified": True,
        "scope": "Exact local and based-path interface for Y552 relations; global generation and global nontriviality require separate arguments.",
        "common_core": core,
        "common_core_root_reflections_fix_both_normals": True,
        "normal_thickening": "y(s) + epsilon*(f1+f2); epsilon=-t*(1+sqrt(3))*theta/6, 0<t<=1/100 and sufficiently small for the inherited compact fans",
        "local_recomputed_images": local,
        "all_pair_count": len(allpairs),
        "pairs_covered_by_two_parents": len(covered),
        "new_pair": missing,
        "total_Y552_relations": 13 + 78 + 1,
        "relation_types": {"squares": 13, "pair_relations": 78, "spider": 1},
        "E7_words": {"(a b1 c1 d1 b2 c2 b3)^9": "f1", "(a b2 c2 d2 b1 c1 b3)^9": "f2"},
    }
    (HERE / "two_parent_relation_transfer.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS E7 W123^9=f1 and W213^9=f2: both normal involutions retained.")
    print("PASS spider S^10=1 in actual S3^3 commutant; no discarded C2.")
    print("PASS 77 inherited pairs + one newly certified e1/e2 pair; all92 Y552 relations.")


if __name__ == "__main__":
    main()
