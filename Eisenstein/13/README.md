# 13 · Descent to the Bimonster

[Theorem 1](../../paper/Bimonster.tex#L86) · [Verification sequence](verify.py) · [Tower index](../)

The parent mirror carries the Monster covering. The final comparison uses the orthogonal, braided and mixed overlaps of the marked mirrors.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Lemmas 35–37](../../paper/Bimonster.tex#L2249) | [Check the three centralizers in the finite model](src/finite/verify_finite_certificate.py) | `model` |
| [Proposition 38](../../paper/Bimonster.tex#L2347) | [Match root columns, phases and basepoints](src/geometry/verify_l2_normalizer.py) | `geometry` |
| [Proposition 38](../../paper/Bimonster.tex#L2347) | [Access paths and the completed atlas](src/geometry/verify_access.py) | `geometry` |
| [Proposition 39](../../paper/Bimonster.tex#L2367) | [Check the completed labels on triple overlaps](src/finite/audit_completed_label_coherence.py) | `gluing` |
| [Proposition 40](../../paper/Bimonster.tex#L2401) | [Identify the orthogonal anchor](src/finite/verify_s4_anchor.py) | `gluing` |

The braided overlap uses eleven nooses and 22 access triangles. The length-272 central word has order three. The default run evaluates the saved finite certificate and checks the gluing data. The full run rebuilds `finite_certificate.json` in the integral Monster and Bimonster models before evaluating it.

Run from the repository root.

```sh
python run.py 13
python run.py 13 --only model
```
