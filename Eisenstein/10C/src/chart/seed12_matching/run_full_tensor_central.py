#!/usr/bin/env python3
"""Pilot, parallel exhaustive check, and disjoint-coverage aggregation."""

import os
from pathlib import Path
import argparse, json, subprocess, time, sys, numpy as np

D = Path(__file__).resolve().parent
Q = D.parents[1]
N = 177144
p = argparse.ArgumentParser()
p.add_argument("--workers", type=int, default=8)
p.add_argument("--pilot-only", action="store_true")
p.add_argument("--skip-compile", action="store_true")
p.add_argument("--inverse-sidecar", type=Path)
p.add_argument("--compact", type=Path)
p.add_argument("--compact-index", type=Path)
a = p.parse_args()
assert 1 <= a.workers <= 8
assert bool(a.compact) == bool(a.compact_index) and not (a.compact and a.inverse_sidecar)
auxiliary = (a.compact or D / "exterior_full_slp.V.bin").resolve()
auxindex = a.compact_index or a.inverse_sidecar
if auxindex:
    auxindex = auxindex.resolve()
started = time.monotonic()
binary = D / "verify_full_tensor_central"
inputs = [
    D / "exterior_full_slp.records.bin",
    D / "exterior_full_slp.node_to_record.bin",
    auxiliary,
    D / "exterior_cover_seeds.bin",
    D / "full_tensor_grammar.bin",
    D / "full_geometric_cochain.bin",
    D / "full_geometric_replay.edge_corrections.bin",
    Q / "chart/weighted_replay/complete.weighted_edges",
]
if auxindex:
    inputs.append(auxindex)
producer = json.loads((D / "exterior_full_slp.json").read_text())
assert (
    producer["complete"]
    and producer["all_event_central_values_match"]
    and not producer["mismatches"]
)
stats = {str(f): (f.stat().st_size, f.stat().st_mtime_ns) for f in inputs}
if not a.skip_compile:
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-O3",
            "-march=native",
            "-std=c++17",
            "-DQ10_OPTIMIZED_EXTERIOR",
            "-DQ10_SCALAR_APPLY",
            str(D / "verify_full_tensor_central.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )


def command(out, lo, hi):
    v = [
        str(binary),
        str(Q),
        str(inputs[0]),
        str(inputs[1]),
        str(inputs[2]),
        str(inputs[3]),
        str(out),
        str(lo),
        str(hi),
        "1",
    ]
    if auxindex:
        v.append(str(auxindex))
    return v


pilot = D / "full_tensor_pilot.json"
plog = D / "full_tensor_pilot.out"
print("PILOT four complete source marks", flush=True)
with plog.open("w") as f:
    subprocess.run(command(pilot, 0, 4), stdout=f, stderr=subprocess.STDOUT, check=True)
pr = json.loads(pilot.read_text())
assert pr["passed"] and pr["marks_checked"] == 4 and pr["total_instances_checked"] == 1056
print("PILOT PASS", pr["seconds"], "seconds", flush=True)
if a.pilot_only:
    sys.exit(0)
processes = []
ranges = []
for j in range(a.workers):
    lo = N * j // a.workers
    hi = N * (j + 1) // a.workers
    out = D / f"full_tensor_worker_{j}.json"
    log = D / f"full_tensor_worker_{j}.out"
    f = log.open("w")
    proc = subprocess.Popen(command(out, lo, hi), stdout=f, stderr=subprocess.STDOUT)
    processes.append((j, proc, f, out, log))
    ranges.append((lo, hi))
    print("START worker", j, "range", lo, hi, "pid", proc.pid, flush=True)
last_update = 0
while True:
    done = 0
    for j, proc, f, out, log in processes:
        code = proc.poll()
        if code is not None:
            done += 1
            if code:
                for _, other, of, _, _ in processes:
                    if other.poll() is None:
                        other.terminate()
                raise RuntimeError(f"Worker{j} failed with{code}; inspect{log}")
    if done == len(processes):
        break
    if time.monotonic() - last_update > 30:
        print(
            "RUNNING finished workers",
            done,
            "/",
            len(processes),
            "elapsed",
            round(time.monotonic() - started, 2),
            flush=True,
        )
        last_update = time.monotonic()
    time.sleep(1)
results = []
hist = np.zeros(4, dtype=np.int64)
kind = np.zeros(296, dtype=np.int64)
for (j, proc, f, out, log), (lo, hi) in zip(processes, ranges):
    f.close()
    r = json.loads(out.read_text())
    assert r["passed"] and (r["first_mark"], r["last_mark"], r["stride"]) == (lo, hi, 1)
    assert (
        r["marks_checked"] == hi - lo
        and r["source_instances_checked"] == 248 * (hi - lo)
        and r["local_instances_checked"] == 16 * (hi - lo)
    )
    assert not r["finite_geometric_mismatches"] and not r["projective27_failures"]
    hist += r["normal_code_histogram"]
    kind += r["kind_counts"]
    results.append(r)
assert (
    ranges[0][0] == 0
    and ranges[-1][1] == N
    and all(ranges[i][1] == ranges[i + 1][0] for i in range(len(ranges) - 1))
)
geo = np.memmap(
    D / "full_geometric_cochain.bin", dtype=np.uint8, mode="r", offset=32, shape=(296, N)
)
expected = np.array([np.count_nonzero(geo == j) for j in range(4)])
assert np.array_equal(hist, expected) and sum(hist) == 264 * N
assert np.array_equal(kind, np.count_nonzero(geo != 255, axis=1))
for f in inputs:
    assert stats[str(f)] == (f.stat().st_size, f.stat().st_mtime_ns), f

summary = {
    "verified": True,
    "marks": N,
    "workers": a.workers,
    "disjoint_complete_mark_partition": True,
    "source_instances_checked": 248 * N,
    "local_instances_checked": 16 * N,
    "total_instances_checked": 264 * N,
    "finite_geometric_mismatches": 0,
    "all_kind_counts_match_geometry": True,
    "all_normal_code_histograms_match_geometry": True,
    "normal_code_histogram": hist.tolist(),
    "kind_counts": kind.tolist(),
    "pilot": pr,
    "workers_results": results,
    "seconds": time.monotonic() - started,
    "scope": "Every one of the46,766,016 source/applicable-local marked-groupoid cells has been checked in the independent finite4.G model against the actual geometric A cocycle. The identification of this presentation with the intended root-framed orbifold and its diagonal rigidification remains a separately cited geometric theorem.",
}
(D / "full_tensor_central_complete_certificate.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)
print(
    "FULL FINITE CENTRAL VERIFIER PASS:", 264 * N, "cells; seconds", summary["seconds"], flush=True
)
