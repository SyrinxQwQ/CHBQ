#!/usr/bin/env python3
"""Choose an enclosing ball; this numerical file is not a certificate."""

from pathlib import Path
import json, sys
import numpy as np
import sympy as sp
import eleven_a_lattice_exact as ar
from exact_geometry_helpers import hp, rational

HERE = Path(__file__).resolve().parent


def prepare():
    j = json.loads((HERE / "eleven_a_lattice_exact.json").read_text())
    g = np.array(j["N_Gram"], dtype=object)
    b = np.array(j["Y533_root_columns"], dtype=object)
    r = {s: b[:, i] for i, s in enumerate(j["Y533_labels"])}
    tau = np.zeros((12, 2, 2), dtype=object)
    block = rational(
        [
            [["1/3", "2/3"], ["1/3", "2/3"]],
            [["2", "0"], ["1", "0"]],
            [["-5/3", "-10/3"], ["-1", "-2"]],
        ]
    )
    for o in [1, 4, 7]:
        tau[o : o + 3] = block
    tau[10:] = rational([[["-4", "0"], ["-2", "0"]], [["0", "-4"], ["-1/3", "-8/3"]]])
    base = tau.copy()
    for k in range(2):
        base[:, k] -= ar.mul(r["f1"], ar.TH) / sp.Integer(600)

    def project(v, tags):
        rr = np.stack([r[s] for s in tags], axis=1)
        gi = ar.ez(ar.gram(rr, g)).inv()
        out = v.copy()
        for k in range(2):
            hh = np.array([hp(r[s], v[:, k], g) for s in tags], dtype=object)
            co = np.array(list(gi * sp.Matrix(list(hh.flat))), dtype=object).reshape(len(tags), 2)
            out[:, k] -= ar.mul(rr, co[None, :, :]).sum(axis=1)
        return out

    cases = []
    for s in j["Y533_labels"]:
        if s == "e1":
            continue
        v0 = [tau, project(tau, ["e1"]), project(tau, [s]), project(tau, ["e1", s])]
        v1 = [base, project(base, ["e1"]), project(base, [s]), project(base, ["e1", s])]
        cases.append((s, v0, v1))
    return j, g, r, tau, base, cases


def prepare_a3():
    j, g, r, tau, base, _ = prepare()
    rr = np.stack([r[s] for s in ["f1", "e1", "d1"]], axis=1)
    gi = ar.ez(ar.gram(rr, g)).inv()

    def apex(v):
        out = v.copy()
        for k in range(2):
            hh = np.array([hp(r[s], v[:, k], g) for s in ["f1", "e1", "d1"]], dtype=object)
            co = np.array(list(gi * sp.Matrix(list(hh.flat))), dtype=object).reshape(3, 2)
            out[:, k] -= ar.mul(rr, co[None, :, :]).sum(axis=1)
        return out

    def foot(v, s):
        out = v.copy()
        for k in range(2):
            out[:, k] -= ar.mul(r[s], hp(r[s], v[:, k], g)) / sp.Integer(3)
        return out

    q0, q1 = apex(tau), apex(base)
    cases = []
    for s in ["f1", "e1", "d1"]:
        p0, p1 = foot(tau, s), foot(base, s)
        cases.append((s, [tau, p0, p0, q0], [base, p1, p1, q1]))
    return j, g, r, tau, base, cases


def main():
    from scipy.optimize import minimize

    a3 = "--a3" in sys.argv
    j, g, r, tau, base, cases = prepare_a3() if a3 else prepare()
    om = complex(-0.5, np.sqrt(3) / 2)
    gc = np.array(g[..., 0], float) + om * np.array(g[..., 1], float)

    def cx(v):
        a = np.array(v[:, 0], float) + np.sqrt(3) * np.array(v[:, 1], float)
        return a[:, 0] + om * a[:, 1]

    vv = np.array([cx(v) for _, v0, v1 in cases for v in v0 + v1])
    norm = np.real(np.einsum("ni,ij,nj->n", vv.conj(), gc, vv))
    assert (norm < 0).all()

    def obj(x):
        c = x[:12] + 1j * x[12:]
        nc = np.real(c.conj() @ gc @ c)
        if nc >= 0:
            return 1e6 + nc * 1e6
        return float(np.max(abs(vv.conj() @ gc @ c) ** 2 / (nc * norm) - 1))

    c = np.mean(vv / np.sqrt(-norm)[:, None], axis=0)
    z = minimize(
        obj,
        np.r_[c.real, c.imag],
        method="Nelder-Mead",
        options={"maxiter": 15000, "xatol": 1e-10, "fatol": 1e-10},
    )
    c = z.x[:12] + 1j * z.x[12:]
    cc2 = c.imag / (np.sqrt(3) / 2)
    cc1 = c.real + cc2 / 2
    cint = np.rint(np.stack([cc1, cc2], axis=-1) * 100000).astype(np.int64)
    ce = cint[:, 0] + om * cint[:, 1]
    radii = abs(vv.conj() @ gc @ ce) ** 2 / (np.real(ce.conj() @ gc @ ce) * norm) - 1
    out = {
        "center_N": cint.tolist(),
        "approx_max_radius": float(max(radii)),
        "optimizer_success": bool(z.success),
    }
    name = "eleven_a_A3_probe.json" if a3 else "eleven_a_e1_pair_probe.json"
    (HERE / name).write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
