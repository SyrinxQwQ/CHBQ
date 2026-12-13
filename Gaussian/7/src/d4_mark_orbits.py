"""Verify the three orbits of the local D4 stabilizer on all 1,071 marks."""

import argparse
from itertools import combinations
import json
from pathlib import Path


def q(x):
    # Three anisotropic D4 planes and one hyperbolic Gaussian plane.
    return (sum(bool(x & (3 << j)) for j in (0, 2, 4)) + int((x & 192) == 192)) % 2


def B(a, b):
    return q(a ^ b) ^ q(a) ^ q(b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    isotropic = [i for i in range(1, 256) if q(i) == 0]
    planes = {tuple(sorted((v, w, v ^ w))) for v, w in combinations(isotropic, 2) if B(v, w) == 0}
    assert len(planes) == 1071
    roots = [1, 2, 3] + [i for i in range(4, 256, 4) if q(i) == 1]
    assert len(roots) == 31

    def conjugate(plane, r):
        return tuple(sorted(v ^ (r if B(v, r) else 0) for v in plane))

    counts = {}
    while planes:
        plane = min(planes)
        queue = [plane]
        seen = {plane}
        for z in queue:
            for r in roots:
                m = conjugate(z, r)
                if m not in seen:
                    seen.add(m)
                    queue.append(m)
        degree = len({0, *[v & 3 for v in plane]}).bit_length() - 1
        assert degree not in counts
        counts[degree] = {"size": len(queue), "example": plane}
        local = [plane]
        local_set = {plane}
        for z in local:
            for r in roots[:3]:
                m = conjugate(z, r)
                if m not in local_set:
                    local_set.add(m)
                    local.append(m)
        counts[degree]["S3_orbit_size"] = len(local)
        assert len(local) == (1, 3, 6)[degree]
        planes.difference_update(seen)
    print("D4 stabilizer orbits", counts, flush=True)
    args.output.write_text(json.dumps(counts))


if __name__ == "__main__":
    main()
