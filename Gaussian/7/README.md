# 7 · The Gaussian seven-ball

[Theorem 1](../../paper/F4.tex#L241) · [Theorem 9](../../paper/F4.tex#L558) · [Appendix A](../../paper/F4.tex#L959) · [Verification sequence](verify.py) · [Tower index](../)

The fourteen point and line meridians of the Fano plane generate $G_7$. Their images in $Q_7\cong F_4(3)$ have order three. For an incident point and line the cube of the product is an involution.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Proposition 6](../../paper/F4.tex#L366) | [Octagon bounds for roots and null vectors](src/verify_lattice_geometry.py) | `lattice` |
| [Proposition 7](../../paper/F4.tex#L479) | [Johnson module and fixed space](src/verify_johnson.py) | `lattice` |
| [Proposition 8](../../paper/F4.tex#L512), [§3.1](../../paper/F4.tex#L616) | [Fano relations and octagon recoveries](src/verify_fano.py) | `lattice` |
| [Proposition 10](../../paper/F4.tex#L629) | [Six matrix factorizations](src/verify_membership.py) and [witnesses of orders 41 and 73](src/audit_full_q7_certificate.py) | `quotient` |
| [§3.2.1](../../paper/F4.tex#L639) | [Action on the 1,071 isotropic planes](src/verify_lattice_geometry.py) | `lattice` |
| [Proposition 11](../../paper/F4.tex#L661) | [Permutations of the six Weierstrass points](src/certify_marking.py) | `fillings` |
| [Proposition 12](../../paper/F4.tex#L785) | [Projection factors and nodal pencil](src/verify_polynomial_data.py) | `fillings` |
| [Proposition 12](../../paper/F4.tex#L785) | [Radial meridians, 132 collision braids and the degree drop](src/certify_generic_chart.py) | `paths` |
| [Proposition 12](../../paper/F4.tex#L785) | [Marked relators and transport squares](src/verify_fillings.py) and [braid actions](src/audit_full_q7_certificate.py) | `quotient` |
| [Proposition 12](../../paper/F4.tex#L785) | [Filling paths](src/certify_fillings.py) and [vanishing pairs](src/certify_f1_marking.py) | `fillings` |
| [Proposition 13](../../paper/F4.tex#L809) | [Local orbits of the 1,071 markings](src/d4_mark_orbits.py) | `lattice` |

The default run checks `lattice` and `quotient` using the saved braids and filling words. The reports are in `results/Gaussian/7/quick/`. The `--full` option adds `paths` and `fillings`. To reconstruct a single collision, choose a branch from 0 to 131.

Run from the repository root.

```sh
python run.py 7
python run.py 7 --only paths --branch 0
```
