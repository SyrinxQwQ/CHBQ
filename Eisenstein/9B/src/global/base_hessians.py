from pathlib import Path
import sympy as s, json, time

D = Path(__file__).resolve().parent
x = s.symbols("x0:5")
q = s.symbols("q0:5")
d = json.loads((D.parent / "presentation/six_node_chart_pencil.json").read_text())
bs = [s.sympify(z, locals={str(v): v for v in x}) for z in d["five_cubics"]]
Q = s.expand(sum(a * b for a, b in zip(q, bs)))
outs = []
for j in range(6):
    if j < 5:
        vs = [v for i, v in enumerate(x) if i != j]
        f = Q.subs(x[j], 1)
        H = s.hessian(f, vs).subs({v: 0 for v in vs})
    else:
        vs = list(x[:4])
        f = Q.subs(x[4], 1)
        H = s.hessian(f, vs).subs({v: 1 for v in vs})
    det = s.factor(H.det())
    print(j, det, flush=True)
    outs.append(str(det))
g = s.factor(s.polys.polytools.terms_gcd(s.gcd_list([s.sympify(t) for t in outs])))
print("GCD", g, flush=True)
(D / "base_hessians.json").write_text(
    json.dumps({"Q": str(Q), "hessian_determinants": outs, "gcd": str(g)}, indent=2) + "\n"
)
