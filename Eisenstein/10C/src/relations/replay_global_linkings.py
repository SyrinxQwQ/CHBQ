#!/usr/bin/env python3
"""Regenerate all five delta windings and eighteen complete global source cocycles."""

from pathlib import Path
import argparse, json, os, subprocess, sys, time
import numpy as np


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    d = Path(__file__).resolve().parent
    root = d.parent
    rows = []
    start = time.monotonic()
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env["OPENBLAS_NUM_THREADS"] = "1"

    def run(script, args, label):
        log = out / (label + ".log")
        t = time.monotonic()
        print("RUN", label, flush=True)
        with log.open("w") as stream:
            r = subprocess.run(
                [sys.executable, str(d / script), *map(str, args)],
                cwd=root,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if r.returncode:
            print(log.read_text()[-5000:], file=sys.stderr)
            raise RuntimeError(label + " failed")
        return time.monotonic() - t

    def link_map(x):
        return {tuple(v["root_T_real"]): v["winding"] for v in x["nonzero_windings"]}

    def clean(stem):
        for suffix in ["_vectors.txt", "_roots.npy"]:
            q = d / (stem + suffix)
            if q.exists():
                q.unlink()

    def checkpoint():
        (out / "summary.json").write_text(
            json.dumps(
                {
                    "passed": len(rows) == 23,
                    "fresh_enumeration_and_exact_winding": True,
                    "stages": rows,
                    "seconds": time.monotonic() - start,
                },
                indent=2,
            )
            + "\n"
        )

    saved = {}
    try:
        for i in range(5):
            stem = f"normal_geometry_delta{i}_linking"
            f = d / (stem + ".json")
            saved[f] = f.read_bytes()
            old = json.loads(saved[f])
            seconds = run(
                "normal_center_global_relator_roots.py", ["--delta", i], f"delta{i}_roots"
            )
            seconds += run("normal_geometry_delta_linking.py", ["--delta", i], f"delta{i}_winding")
            x = json.loads(f.read_text())
            assert x["verified"] and not x["bad_polygons"]
            assert x["candidate_count"] == x["zero_winding_count"] + len(x["nonzero_windings"])
            assert link_map(x) == link_map(old), (i, "integer winding dictionary")
            target = out / f"delta_{i}.json"
            target.write_bytes(f.read_bytes())
            c = d / f"normal_center_delta{i}_long_candidates.json"
            (out / f"delta_{i}_enumeration.json").write_bytes(c.read_bytes())
            rows.append(
                {
                    "kind": "delta",
                    "index": i,
                    "passed": True,
                    "candidates": x["candidate_count"],
                    "nonzero_windings": len(x["nonzero_windings"]),
                    "seconds": seconds,
                }
            )
            clean(f"normal_center_delta{i}_long_candidates")
            checkpoint()
            print("PASS delta", i, flush=True)
        names = [f"nonlocal_{i}" for i in range(1, 17)] + ["projective80", "PGL48"]
        for name in names:
            stem = "normal_geometry_" + name + "_cocycle"
            f = d / (stem + ".json")
            tab = d / (stem + "_table.npy")
            saved[f] = f.read_bytes()
            saved[tab] = tab.read_bytes()
            old = json.loads(saved[f])
            oldtab = np.load(tab).copy()
            seconds = run("normal_geometry_global_cocycle.py", ["--name", name], name)
            x = json.loads(f.read_text())
            newtab = np.load(tab)
            assert x["verified"] and not x["short_bad_polygons"]
            assert link_map(x) == link_map(old), (name, "complete integer winding dictionary")
            assert np.array_equal(newtab, oldtab), (name, "all 177144 source cells")
            target = out / (name + ".json")
            target.write_bytes(f.read_bytes())
            rows.append(
                {
                    "kind": "global_source",
                    "name": name,
                    "passed": True,
                    "candidates": x["candidate_count"],
                    "nonzero_windings": len(x["nonzero_windings"]),
                    "all_marked_cells": len(newtab),
                    "seconds": seconds,
                }
            )
            clean(stem)
            checkpoint()
            print("PASS source", name, flush=True)
        assert len(rows) == 23
        checkpoint()
        print("PASS all five delta and eighteen complete source linkings", flush=True)
    finally:
        for f, content in saved.items():
            f.write_bytes(content)


if __name__ == "__main__":
    main()
