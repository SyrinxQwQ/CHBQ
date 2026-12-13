# 7 · The Gaussian seven-ball

[Theorem 1](../../paper/F4.tex#L247) · [Verification sequence](verify.py) · [Tower index](../)

The points and lines of the Fano plane label fourteen ordinary meridians. The same marking identifies their involutions in $Q_7\cong F_4(3)$.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Propositions 3–7](../../paper/F4.tex#L279) | [Lattice, octagon and cusp symmetries](src/verify_lattice_geometry.py) | `lattice` |
| [Proposition 8](../../paper/F4.tex#L514) | [Fano involutions and centres of incident pairs](src/verify_fano.py) | `lattice` |
| [Theorem 9](../../paper/F4.tex#L560) | [Membership words for the marked meridians](src/verify_membership.py) | `quotient` |
| [Propositions 10–11](../../paper/F4.tex#L631) | [Six generators and the marked chart](src/audit_full_q7_certificate.py) | `quotient` |
| [Proposition 12](../../paper/F4.tex#L787) | [Generic braids and the degree drop](src/certify_generic_chart.py) | `paths` |
| [Proposition 13](../../paper/F4.tex#L811) | [Fibre, Weierstrass and degree-drop fillings](src/certify_fillings.py) | `fillings` |

The default checks read the saved braids and filling words. Compare `membership.json` and `fillings.json` in the output. The full run also isolates the 132 exceptional values, follows the paths and checks the polynomial identities. Select one event with `--branch 0` through `--branch 131`.

Run from the repository root.

```sh
python run.py 7
python run.py 7 --only paths --branch 0
```
