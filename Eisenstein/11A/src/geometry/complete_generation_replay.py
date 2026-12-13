#!/usr/bin/env python3
"""Clean replay of the completed 59040-state twelve-seed generation proof.

No coset enumeration or Dehn search is rerun. Geometric source, normal
anti-gluing, and common-central comparison lemmas are named prerequisites;
this verifies their exact frozen finite/word interface and the index-one
deductions made from it.
"""

import os
from pathlib import Path
import argparse, json, struct, subprocess, sys, time
import numpy as np

HERE = Path(__file__).resolve().parent
PREFIX = "kondo_groupoid_generation_frame110.bin"


def run(name, *args):
    subprocess.run([sys.executable, str(HERE / name), *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relations-already-checked", action="store_true")
    args = ap.parse_args()
    start = time.monotonic()
    if not args.relations_already_checked:
        run("hurwitz_relation_replay.py")
    run("kondo_special_mask.py")
    run("kondo_five_line_folds.py")
    src = np.load(HERE / "kondo_relative_actions.npz")
    base = np.array([0, 2, 0, 0, 1, 0, 2, 2, 1, 0], dtype=np.int16)
    old = int(np.flatnonzero(np.all(src["vectors"] == base, axis=1))[0])
    swap = np.arange(59040, dtype=np.int32)
    swap[0], swap[old] = swap[old], swap[0]
    expected = swap[src["permutations"][:, swap]].astype("<i4")
    relationfiles = [
        "kondo_valid_relations.json",
        "kondo_extended_relations.json",
        "hurwitz_full_dehn_abs24.json",
        "hurwitz_full_fast1234_short40.json",
    ]
    rels = []
    for name in relationfiles:
        d = json.loads((HERE / name).read_text())
        assert d["verified"]
        rels += d["relator_words"]
    infinity = [
        1,
        0,
        5,
        7,
        2,
        4,
        6,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        25,
        27,
        29,
        19,
        21,
        20,
        22,
        23,
        24,
        32,
        31,
        33,
        30,
        28,
        26,
        3,
    ]
    rels.append([x + 1 for x in infinity])
    assert len(rels) == 2113
    fn = HERE / PREFIX
    with fn.open("rb") as f:
        n, ng, nr = struct.unpack("<3I", f.read(12))
        assert (n, ng, nr) == (59040, 34, 2113)
        actual = np.frombuffer(f.read(4 * n * ng), dtype="<i4").reshape(ng, n)
        assert np.array_equal(actual, expected)
        for word in rels:
            length = struct.unpack("<I", f.read(4))[0]
            assert np.frombuffer(f.read(4 * length), dtype="<i4").tolist() == word
        assert not f.read(1)
    seedbytes = Path(str(fn) + ".seeds").read_bytes()
    seeds = [5, 19, 24, *range(10, 19)]
    assert struct.unpack("<I", seedbytes[:4])[0] == 12
    assert np.frombuffer(seedbytes[4:], dtype="<i4").tolist() == seeds
    assert Path(str(fn) + ".special").read_bytes() == (HERE / "kondo_special_mask.bin").read_bytes()
    assert (
        Path(str(fn) + ".foldpairs").read_bytes()
        == (HERE / "kondo_five_line_folds_110.bin").read_bytes()
    )
    exe = HERE / "kondo_coset_replay"
    cpp = Path(str(exe) + ".cpp")
    if not exe.exists() or exe.stat().st_mtime < cpp.stat().st_mtime:
        subprocess.run(
            [os.environ.get("CXX", "g++"), "-O3", "-std=c++17", str(cpp), "-o", str(exe)],
            check=True,
        )
    subprocess.run([str(exe), str(fn)], check=True)
    result = json.loads(Path(str(fn) + ".independent_replay.json").read_text())
    assert result["verified"] and result["marked_stabilizer_seed_index"] == 1
    bound = [
        PREFIX,
        PREFIX + ".seeds",
        PREFIX + ".special",
        PREFIX + ".foldpairs",
        PREFIX + ".tc_certificate",
        "kondo_coset_replay.cpp",
    ]
    out = {
        "verified": True,
        "actual_physical_marking": "110 with the fixed X+ native-to-old-parent convention",
        "state_count": 59040,
        "source_generators": 34,
        "seed_node_indices_zero_based": seeds,
        "marked_stabilizer_seed_index": 1,
        "short_global_relations": 2113,
        "special_comparison_edges": 612,
        "five_line_fold_rows": 3504,
        "relation_proofs_replayed_in_this_run": not args.relations_already_checked,
        "no_coset_search_rerun": True,
        "no_Dehn_search_rerun": True,
        "independent_replay": result,
        "scope": "Generation of the comparison image of the actual framed source by twelve actual node seeds, using the previously proved complete coloured-source, common-central theta/kernel, special-node, and correctly marked five-line lemmas. The proof is a valid-relation upper bound, not a claim that the listed relation subset is the full geometric presentation.",
        "seconds": round(time.monotonic() - start, 4),
    }
    (HERE / "complete_generation_replay.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS complete actual110 generation replay: twelve seeds generate the full marked stabilizer; seconds",
        out["seconds"],
    )


if __name__ == "__main__":
    main()
