#!/usr/bin/env python3
"""Choose, then exactly verify elsewhere, a covering ball for A3 access."""

from pathlib import Path
import json, numpy as np, sympy as sp
from scipy.optimize import minimize
from cross_pair_certificate import hp, mul, ez, rational, qhp

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "cross_pair_input.json").read_text())
G = np.array(data["N_Gram"], dtype=object)
B = np.array(data["root_columns"], dtype=object)
r = {s: B[:, i] for i, s in enumerate(data["root_labels"])}
b = rational(data["basepoint"])
tau = rational(data["tau11_unperturbed"])


def project(v, tags):
    R = np.stack([r[s] for s in tags], axis=1)
    GG = np.array([[hp(r[s], r[t], G) for t in tags] for s in tags], dtype=object)
    gi = ez(GG).inv()
    out = v.copy()
    for k in range(2):
        hs = np.array([hp(r[s], v[:, k], G) for s in tags], dtype=object)
        co = np.array(list(gi * sp.Matrix(list(hs.flat))), dtype=object).reshape(len(tags), 2)
        out[:, k] -= mul(R, co[None, :, :]).sum(axis=1)
    return out


def vertices(v):
    return (
        [project(v, ["f1", "e1"])]
        + [project(v, ["f1", "e1", s]) for s in ["f2", "e2", "d2"]]
        + [project(v, ["f1", "e1", "f2", "e2", "d2"])]
    )


v0, v1 = vertices(tau), vertices(b)
omega = complex(-0.5, np.sqrt(3) / 2)
Gc = np.array(G[..., 0], float) + omega * np.array(G[..., 1], float)


def cplx(v):
    t = np.array(v[:, 0], float) + np.sqrt(3) * np.array(v[:, 1], float)
    return t[:, 0] + omega * t[:, 1]


V = np.array([cplx(v) for v in v0 + v1])
norm = np.real(np.einsum("ni,ij,nj->n", V.conj(), Gc, V))
assert (norm < 0).all()


def obj(x):
    c = x[:12] + 1j * x[12:]
    cc = np.real(c.conj() @ Gc @ c)
    if cc >= 0:
        return 1e6 + cc * 1e6
    dd = abs(V.conj() @ Gc @ c) ** 2 / (cc * norm) - 1
    return float(np.max(dd))


c = np.mean(V / np.sqrt(-norm)[:, None], axis=0)
opt = minimize(
    obj,
    np.r_[c.real, c.imag],
    method="Nelder-Mead",
    options={"maxiter": 10000, "xatol": 1e-11, "fatol": 1e-11},
)
c = opt.x[:12] + 1j * opt.x[12:]
second = c.imag / (np.sqrt(3) / 2)
first = c.real + second / 2
ci = np.rint(np.stack([first, second], axis=-1) * 10000).astype(np.int64)
ce = ci[:, 0] + omega * ci[:, 1]
radii = abs(V.conj() @ Gc @ ce) ** 2 / (np.real(ce.conj() @ Gc @ ce) * norm) - 1
print("OPT", opt.success, opt.fun, "radii", radii)
print("CENTER", ci.tolist())
out = {
    "center": ci.tolist(),
    "approx_sinh_squared_radii": radii.tolist(),
    "vertex_tags": [[], ["f2"], ["e2"], ["d2"], ["f2", "e2", "d2"]],
}
(HERE / "braid_source_access_probe.json").write_text(json.dumps(out, indent=2) + "\n")
