#!/usr/bin/env python3
"""Replay the local-root / centralizer interface, after the main finite proof."""

from pathlib import Path
import argparse, subprocess, sys

p = argparse.ArgumentParser()
p.add_argument("--gap", required=True)
args = p.parse_args()
here = Path(__file__).resolve().parent
root = here.parents[1]


def run(stage, program):
    print("RUN", stage, flush=True)
    out = here / (stage + ".out")
    with out.open("w") as f:
        subprocess.run(program, cwd=root, stdout=f, stderr=subprocess.STDOUT, check=True)


for stage in [
    "local_graph_interface",
    "local_configuration_stabilizers",
    "orthogonal_ribbon_generators",
    "braid_pair_root_generators",
    "orthogonal_triple_ribbon_generators",
    "recursive_ribbon_centralizer",
    "mixed_triple_root_generators",
]:
    run(stage, [args.gap, "-q", "--quitonbreak", str(here / (stage + ".g"))])
for stage in ["ribbon_root_geometry", "verify_ribbon_pair_relations", "recursive_ribbon_geometry"]:
    run(stage, [sys.executable, str(here / (stage + ".py"))])
print("PASS all local interface stages")
