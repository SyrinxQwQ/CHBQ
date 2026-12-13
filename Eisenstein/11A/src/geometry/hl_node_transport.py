#!/usr/bin/env python3
"""Actual node-pencil noose in the old HL critical-value fibration.

The connection certificate fixes all sixteen labelled critical points.
This script first moves the regular level observer from 1 to -2^-80,
then follows a specified, already fixed, pencil noose.  Every cell uses
the same complex Krawczyk and critical-value tube certificate as the
connection.  No unrecorded splitting B17 -> B16 is used: the resulting
word retains the Maxwell part and the observer strand separately.
"""

from pathlib import Path
import argparse, json, time
import hl_critical_certificate as C
from flint import acb, arb

HERE = Path(__file__).resolve().parent


def undyadic(z):
    return acb(arb(z[0][0]) * arb(2) ** z[0][1], arb(z[1][0]) * arb(2) ** z[1][1])


def reduce_word(word):
    ans = []
    for a in word:
        if ans and ans[-1] == -a:
            ans.pop()
        else:
            ans.append(a)
    return ans


def observer_segment(start, end, values, depth=0):
    assert depth < 100
    vv = [values + [start], values + [end]]
    # The critical values are fixed.  Test the whole moving line segment.
    for z in values:
        z0 = start - z
        z1 = end - z
        d = z1 - z0
        if (z0 * d.conjugate()).real > 0:
            dist = abs(z0)
        elif (z1 * d.conjugate()).real < 0:
            dist = abs(z1)
        else:
            dist = abs((z0 * d.conjugate()).imag) / abs(d)
        assert dist > 0
    w = C.braid(vv)
    if w is None:
        m = (start + end) / 2
        return observer_segment(start, m, values, depth + 1) + observer_segment(
            m, end, values, depth + 1
        )
    return w


def main(index, tag=""):
    started = time.time()
    connection = json.loads((HERE / "hl_critical_certificate.json").read_text())
    noose = json.loads((HERE / f"kondo_branch_node_{index:02}.json").read_text())
    roots = [[undyadic(v) for v in Z] for Z in connection["target_critical_point_centers"]]
    C.FAMILY = C.Family(C.md.FAMILY)
    C.EXACT_ORIGIN = 5
    assert all(abs(z) < arb(2) ** -160 for z in roots[5])
    roots[5] = [acb(0)] * 4
    C.OBSERVER = -(arb(2) ** -80)
    values = [C.evaluate(C.FAMILY.f, C.box(Z, C.POINT_RADIUS), acb(0, 1)) for Z in roots]
    values[5] = acb(0)
    assert all(abs(v) < arb("1/4") for v in values)
    # Fixed upper-side observer path; all critical values lie in |u|<1/4.
    observer_vertices = [acb(1), acb(1, 1), acb(C.OBSERVER, 1), acb(C.OBSERVER)]
    observer_word = []
    for u, v in zip(observer_vertices, observer_vertices[1:]):
        observer_word += observer_segment(u, v, values)
    current = roots
    word = []
    segments = []
    vertices = [undyadic(v) for v in noose["vertices"]]

    def save_running(T, rr):
        data = {
            "node_index": index,
            "segment_index": i,
            "current_parameter": C.dyadic(T),
            "roots": [[C.dyadic(z) for z in Z] for Z in rr],
            "completed_segments": segments,
            "cells": C.CELLS,
            "statistics": C.STATS,
        }
        (HERE / f"hl_node_{index:02}{tag}_running.json").write_text(
            json.dumps(data, indent=2) + "\n"
        )

    C.CHECKPOINT = save_running
    for i, (u, v) in enumerate(zip(vertices, vertices[1:])):
        n = len(C.CELLS)
        current, w = C.track(u, v, current)
        word += w
        segments.append({"index": i, "cells": len(C.CELLS) - n, "braid_B17": reduce_word(w)})
        print("SEGMENT", i, "cells", len(C.CELLS) - n, "word", len(w), flush=True)
        # A durable exact checkpoint is written after every large edge.
        checkpoint = {
            "node_index": index,
            "completed_segment": i,
            "roots": [[C.dyadic(z) for z in Z] for Z in current],
            "word": reduce_word(word),
            "segments": segments,
            "cells": C.CELLS,
            "statistics": C.STATS,
        }
        (HERE / f"hl_node_{index:02}{tag}_checkpoint.json").write_text(
            json.dumps(checkpoint, indent=2) + "\n"
        )
    permutation = []
    for Z in current:
        matches = [
            j
            for j, ZZ in enumerate(roots)
            if all(abs(Z[k] - ZZ[k]) < 2 * C.POINT_RADIUS for k in range(4))
        ]
        assert len(matches) == 1, matches
        permutation.append(matches[0])
    out = {
        "verified_finite_transport": True,
        "node_index": index,
        "scope": "Actual B17 critical-value/observer transport. Attach the independent "
        "leading-cubic no-infinity certificate. The Maxwell correction is "
        "not discarded and an old HL F16 word is not yet asserted.",
        "observer": C.dyadic(acb(C.OBSERVER)),
        "observer_path": [C.dyadic(v) for v in observer_vertices],
        "observer_braid_B17": reduce_word(observer_word),
        "pencil_noose_vertices": noose["vertices"],
        "node_braid_B17": reduce_word(word),
        "critical_point_label_permutation": permutation,
        "segments": segments,
        "cells": C.CELLS,
        "statistics": C.STATS,
        "seconds": time.time() - started,
    }
    (HERE / f"hl_node_{index:02}{tag}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS node",
        index,
        "B17 length",
        len(out["node_braid_B17"]),
        "elapsed",
        out["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    main(args.index, args.tag)
