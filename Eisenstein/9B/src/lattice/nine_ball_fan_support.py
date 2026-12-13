#!/usr/bin/env python3
"""Project the 10C spider and E7 fans to the 9B lattice."""

import runpy


from pathlib import Path
import json, time
import lattice_basics as m

D = Path(__file__).resolve().parent


def load(which):
    name = "spider_fan_exact.py" if which == "spider" else "central_word_fan_exact.py"
    file = m.source("roots/" + name)
    return runpy.run_path(str(file))


def test(which):
    q = load(which)
    K = q["K"]
    e = q["e"]
    h = q["h"]
    scale = q["scale"]
    sub = q["vsub"]
    sign = q["sign"]
    norm = q["norm"]
    B = [K() for _ in range(11)]
    B[6] = K(2)
    B[7] = -1 - 2 * q["omega"]
    B[8] = K(-1)
    assert h(B, B) == 6

    def proj(v):
        return sub(v, scale(h(B, v) / 6, B))

    tau = q["tau"]
    p = q["p"]
    tp = proj(tau)
    assert not h(B, p) and proj(p) == p
    assert h(tp, tp) == -11 - 9 * q["sqrt3"]
    roots = q["roots"]
    word = q["sj"]["word"] if which == "spider" else q["cw"]["f123"]["base_word"]
    assert all(not h(B, roots[tag]) for tag in word)
    pref = []
    ends = [tp]
    feet = []
    oldends = [tau]
    oldfeet = []

    def act(v):
        for tag in reversed(pref):
            v = q["reflect"](roots[tag], v)
        return v

    for tag in word:
        r = roots[tag]
        foot = sub(tp, scale(h(r, tp) / 3, r))
        oldfoot = sub(tau, scale(h(r, tau) / 3, r))
        v0 = act(tp)
        vq = act(foot)
        v1 = act(q["reflect"](r, tp))
        ov0 = act(tau)
        ovq = act(oldfoot)
        ov1 = act(q["reflect"](r, tau))
        assert v0 == ends[-1] and ov0 == oldends[-1]
        assert proj(ov0) == v0 and proj(ovq) == vq and proj(ov1) == v1
        assert all(not h(B, v) for v in [v0, vq, v1])
        feet.append(vq)
        ends.append(v1)
        oldfeet.append(ovq)
        oldends.append(ov1)
        pref.append(tag)
    M = q["S"] if which == "spider" else q["W"]
    assert q["matvec"](M, B) == B
    fan = q["fan"]
    radius = []
    radius_ok = True
    for k, ball in enumerate(fan["balls"]):
        c = [e(a) for a in ball["center_E_N"]]
        cc = h(c, c)
        vv = [p, ends[k]] + ([feet[k - 1]] if k else []) + ([feet[k]] if k < len(word) else [])
        signs = []
        exact = []
        for v in vv:
            margin = (
                (2 * cc * h(v, v) - norm(h(c, v)))
                if which == "spider"
                else (31 * cc * h(v, v) - 20 * norm(h(c, v)))
            )
            s = sign(margin)
            signs.append(s)
            exact.append(margin.encoded())
            radius_ok &= s > 0
        radius.append({"ball": k, "signs": signs, "exact_margins": exact})
    out = {
        "word": word,
        "each_letter_root_orthogonal_B3": True,
        "negative_eigenpoint_in_B3_perp": True,
        "reflection_product_fixes_B3_exactly": True,
        "projected_paths_are_standard_tau9_paths": True,
        "old_ball_cover_still_valid_after_projection": radius_ok,
        "radius_checks": radius,
    }
    if which == "spider":
        rr = [[e(a) for a in q["sj"]["primitive_support_roots"][k]] for k in ["r", "s"]]
        assert all(not h(B, r) for r in rr)
        out["local_intrinsic_support"] = "the same primitive L2 (four mirrors)"
        out["intrinsic_square_quotient_relation"] = "(a b1 c1 a b2 c2 a b3 c3)^10=1"
    else:
        d3 = roots["d3"]
        t3 = [K() for _ in range(11)]
        t3[6] = K(1)
        t3[7] = -1 - 2 * q["omega"]
        t3[8] = K(-1)
        assert not h(d3, p) and not h(t3, p)
        assert h(B, d3) == -3 and h(B, t3) == 3
        assert proj(d3) == proj(t3)
        u = [K() for _ in range(11)]
        u[7] = 1 + 2 * q["omega"]
        u[8] = K(1)
        assert scale(-2, proj(d3)) == u and h(u, u) == 6
        assert not h(B, u) and not h(u, p)
        assert all(not h(u, roots[t]) for t in word)
        out["local_intrinsic_support"] = "empty: the old d3,t3 mirrors are not roots of P"
        out["two_old_root_projections_equal"] = "proj(d3)=proj(t3)=-(theta*a32+a33)/2"
        out["new_projected_trace_root_norm"] = 6
        out["intrinsic_orbifold_relation"] = "(a b1 c1 d1 b2 c2 b3)^9=1"
        out["arm_swap_12_preserves_B3_and_tau9"] = True
        out["second_intrinsic_orbifold_relation"] = "(a b2 c2 d2 b1 c1 b3)^9=1"
    print(which, "support PASS; projected old ball cover", radius_ok, flush=True)
    return out


def main():
    now = time.monotonic()
    out = {"spider": test("spider"), "E7": test("E7")}
    out["scope"] = (
        "Intrinsic P norm3 fan transfer is exact. Projected inherited trace tests require a new cone-sign calculation, even when the old covering balls remain valid."
    )
    out["seconds"] = time.monotonic() - now
    (D / "nine_ball_fan_support.json").write_text(json.dumps(out, indent=2) + "\n")
    print("seconds", round(out["seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
