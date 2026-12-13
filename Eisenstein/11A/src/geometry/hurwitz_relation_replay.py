#!/usr/bin/env python3
"""Replay the actual short-relation derivations used by the final TC.

No Dehn search, rule completion, coset search, or source-word selection is
rerun. Compact witnesses contain only the rules actually used. Optional
--prepare-compact makes these small files from the original frozen binary
traces; ordinary replay thereafter needs no large rewrite-input binaries.
"""

import os
from pathlib import Path
import argparse, json, struct, subprocess, time
import numpy as np
from hurwitz_full_dehn import canonical, inverse, word_order

HERE = Path(__file__).resolve().parent


def ints(f, n):
    b = f.read(4 * n)
    assert len(b) == 4 * n
    return list(struct.unpack("<" + "i" * n, b))


def compact_fast(k):
    prefix = HERE / f"hurwitz_full_fast{k}"
    meta = json.loads(prefix.with_suffix(".json").read_text())
    wanted = {r["trace_output_record"] for r in meta["witnesses"]}
    records = []
    used = set()
    with Path(str(prefix) + ".rewrite_output.bin").open("rb") as f:
        count = ints(f, 1)[0]
        for index in range(count):
            source, root, nw, nt = ints(f, 4)
            word = ints(f, nw)
            trace = np.array(ints(f, 3 * nt), dtype=np.int32).reshape(-1, 3)
            if index in wanted:
                records.append(
                    {"source": source, "root": root, "word": word, "trace": trace.tolist()}
                )
                used.update(int(rid) for op, i, rid in trace if op == 2)
        assert not f.read(1)
    rules = {}
    with Path(str(prefix) + ".rewrite_input.bin").open("rb") as f:
        nr, nw = ints(f, 2)
        for rid in range(nr):
            source, nl, ns = ints(f, 3)
            lhs = ints(f, nl)
            rhs = ints(f, ns)
            if rid in used:
                rules[str(rid)] = {"source_relation": source, "lhs": lhs, "rhs": rhs}
    out = {
        "known_relation_files": meta["known_relation_files"],
        "source_word_files": meta["source_word_files"],
        "records": records,
        "rules": rules,
        "output_relation_file": prefix.with_suffix(".json").name,
        "scope": "Compact exact replay data; source and rule identities are rechecked, not assumed from these flags.",
    }
    Path(str(prefix) + ".compact_witnesses.json").write_text(
        json.dumps(out, separators=(",", ":")) + "\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-compact", action="store_true")
    ap.add_argument(
        "--skip-source-slp",
        action="store_true",
        help="Use only when the source SLP expansion was separately checked",
    )
    args = ap.parse_args()
    started = time.monotonic()
    if args.prepare_compact:
        for k in range(1, 5):
            compact_fast(k)
    sourcefiles = [
        "hurwitz_34_complete.short_relators.json",
        "hurwitz_34_complete.odd_short_relators.json",
    ]
    sources = {fn: json.loads((HERE / fn).read_text()) for fn in sourcefiles}
    source_input = HERE / "hurwitz_frozen_relation_sources.bin"
    with source_input.open("wb") as f:
        f.write(struct.pack("<I", sum(len(d["relator_words"]) for d in sources.values())))
        for d in sources.values():
            for root, w in zip(d["original_SLP_roots"], d["relator_words"]):
                f.write(struct.pack("<ii", root, len(w)))
                f.write(np.array(w, dtype="<i4").tobytes())
    if not args.skip_source_slp:
        exe = HERE / "hurwitz_source_word_replay"
        cpp = Path(str(exe) + ".cpp")
        if not exe.exists() or exe.stat().st_mtime < cpp.stat().st_mtime:
            subprocess.run(
                [os.environ.get("CXX", "g++"), "-O3", "-std=c++17", str(cpp), "-o", str(exe)],
                check=True,
            )
        subprocess.run([str(exe), str(HERE / "hurwitz_34_complete"), str(source_input)], check=True)

    # The first 502 accepted short relations have a chronological witness.
    firstfiles = ["kondo_valid_relations.json", "kondo_extended_relations.json"]
    initial = []
    for name in firstfiles:
        initial.extend(tuple(w) for w in json.loads((HERE / name).read_text())["relator_words"])
    meta = json.loads((HERE / "hurwitz_full_dehn_abs24.json").read_text())
    proof = json.loads((HERE / "hurwitz_full_dehn_abs24.witnesses.json").read_text())
    relations = initial + [tuple(r["word"]) for r in proof["accepted"]]
    assert [list(w) for w in relations[len(initial) :]] == meta["relator_words"]
    words = sources[sourcefiles[0]]["relator_words"]
    roots = sources[sourcefiles[0]]["original_SLP_roots"]
    rules = proof["rules"]
    checked = set()
    steps = 0
    for pos, r in enumerate(proof["accepted"]):
        assert (
            r["relation_id"] == len(initial) + pos
            and roots[r["source_index"]] == r["original_SLP_root"]
        )
        w = tuple(words[r["source_index"]])
        for op in r["trace"]:
            steps += 1
            if op[0] == "canonical":
                w = canonical(w)
            elif op[0] == "cancel":
                i = op[1]
                assert w[i] == -w[i + 1]
                w = w[:i] + w[i + 2 :]
            else:
                _, i, rid = op
                q = rules[str(rid)]
                lhs = tuple(q["lhs"])
                rhs = tuple(q["rhs"])
                sid = q["source_relation"]
                assert sid < len(initial) + pos
                if rid not in checked:
                    assert word_order(rhs) < word_order(lhs)
                    assert canonical(lhs + inverse(rhs)) == canonical(relations[sid])
                    checked.add(rid)
                assert w[i : i + len(lhs)] == lhs
                w = w[:i] + rhs + w[i + len(lhs) :]
        assert w == tuple(r["word"])
    print(
        "PASS chronological 502-relation compact replay;",
        steps,
        "exact substitutions/cancellations",
        flush=True,
    )

    counts = []
    for k in range(1, 5):
        prefix = HERE / f"hurwitz_full_fast{k}"
        q = json.loads(Path(str(prefix) + ".compact_witnesses.json").read_text())
        meta = json.loads(prefix.with_suffix(".json").read_text())
        rels = []
        words = []
        roots = []
        for fn in q["known_relation_files"]:
            rels.extend(tuple(w) for w in json.loads((HERE / fn).read_text())["relator_words"])
        for fn in q["source_word_files"]:
            words.extend(tuple(w) for w in sources[fn]["relator_words"])
            roots.extend(sources[fn]["original_SLP_roots"])
        checked = set()
        obtained = set()
        ns = 0
        for rec in q["records"]:
            assert rec["root"] == roots[rec["source"]]
            w = words[rec["source"]]
            for op, i, rid in rec["trace"]:
                ns += 1
                if op == 0:
                    w = canonical(w)
                elif op == 1:
                    assert w[i] == -w[i + 1]
                    w = w[:i] + w[i + 2 :]
                else:
                    assert op == 2
                    r = q["rules"][str(rid)]
                    lhs = tuple(r["lhs"])
                    rhs = tuple(r["rhs"])
                    sid = r["source_relation"]
                    if rid not in checked:
                        assert 0 <= sid < len(rels) and word_order(rhs) < word_order(lhs)
                        assert canonical(lhs + inverse(rhs)) == canonical(rels[sid])
                        checked.add(rid)
                    assert w[i : i + len(lhs)] == lhs
                    w = w[:i] + rhs + w[i + len(lhs) :]
            assert w == tuple(rec["word"])
            obtained.add(w)
        assert obtained == {tuple(w) for w in meta["relator_words"]}
        counts.append(len(obtained))
        print(
            "PASS fast",
            k,
            "compact proof",
            len(obtained),
            "relations;",
            ns,
            "operations",
            flush=True,
        )
    subset = json.loads((HERE / "hurwitz_full_fast1234_short40.json").read_text())
    expect = {
        canonical(tuple(w))
        for k in range(1, 5)
        for w in json.loads((HERE / f"hurwitz_full_fast{k}.json").read_text())["relator_words"]
        if len(w) <= 40
    }
    assert expect == {tuple(w) for w in subset["relator_words"]}
    out = {
        "verified": True,
        "fixed_source_words": sum(len(d["relator_words"]) for d in sources.values()),
        "source_slp_expansion_checked": not args.skip_source_slp,
        "initial_abs24_relations": len(proof["accepted"]),
        "fast_relation_counts": counts,
        "final_short40_subset": len(expect),
        "no_search_rerun": True,
        "no_global_involutions_used": True,
        "scope": "Exact relation derivations only. The coloured-source, theta/common-central, and local completion arguments remain the geometric inputs.",
        "seconds": round(time.monotonic() - started, 4),
    }
    (HERE / "hurwitz_relation_replay.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS all short-relation proofs used by final generation certificate; seconds",
        out["seconds"],
    )


if __name__ == "__main__":
    main()
