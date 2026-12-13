"""Appendix B. Project the E7 fan to the orthogonal eight-ball."""

from pathlib import Path
import sys, json

sys.path.insert(0, str(Path("ten_c/roots").resolve()))
from central_word_fan_exact import (
    K,
    omega,
    h,
    matvec,
    vadd,
    vsub,
    scale,
    W,
    p,
    pp,
    tau,
    cw,
    roots,
    check_fan,
)


def project(B2, d3, t3, candidates, fixed, long_only):
    base = vsub(vsub(tau, scale(h(B2, tau) / 6, B2)), scale(h(d3, tau) / 3, d3))
    assert h(p, base) == pp and h(t3, base)

    for r in (B2, d3):
        assert not h(r, base) and not h(r, p)
        assert all(not h(r, roots[tag]) for tag in cw["f123"]["base_word"])
    for vec in [candidates[k] for k in fixed]:
        assert all(not h(vec, roots[tag]) for tag in cw["f123"]["base_word"])
        assert matvec(W, vec) == vec
    units = [K(1), omega, omega * omega, K(-1), -omega, -omega * omega]

    def line(u, v):
        return any(u == scale(a, v) for a in units)

    if long_only:
        assert sum(line(candidates[k], B2) for k in fixed) == 1
        for k in fixed:
            u = candidates[k]
            if line(u, B2):
                assert not h(u, base)
            else:
                assert h(u, base) and h(u, u) == 6 and not h(u, B2)
                assert vadd(scale(h(d3, u) / 3, d3), scale(h(t3, u) / 3, t3)) == u
    else:
        assert all(any(line(candidates[k], v) for k in fixed) for v in [d3, t3])
    return base


bridge = json.loads(Path("ten_b/lattice/orthogonal8_E7_bridge.json").read_bytes())
for long_only, count, tests in [(False, 800, 621), (True, 95, 79)]:
    label = "long_axis_tests" if long_only else "ordinary_axis_tests"
    assert bridge[label] == tests
    assert check_fan(long_only, project) == (count, tests)
    print(count, "candidates and", tests, "axis tests passed")
