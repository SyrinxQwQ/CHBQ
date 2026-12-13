# 9 · The Gaussian nine-ball

[Theorem 2](../../paper/F4.tex#L255) · [Verification sequence](verify.py) · [Tower index](../)

The two normal copies of the seven-ball supply central involutions. The calculation follows their images through the double-normal lattice and the scalar relation.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Lemma 14](../../paper/F4.tex#L905) | [Orthogonal normal pair and lattice inclusions](src/verify_q9_lattice.py) | `lattice` |
| [Theorem 2](../../paper/F4.tex#L255) | [Fano matrices and the scalar relation](src/verify_q9_algebra.py) | `algebra` |
| [Lemma 4](../../paper/F4.tex#L295) | [Local cubic quotient of the braid group](src/local_braid_cubic.g) | `cubic` |

The two reports are `q9_lattice_certificate.json` and `q9_algebra_certificate.json`. The minors $6,-3,-16$ have gcd $1$, giving Smith invariants $(1,1)$. The full run also computes the local group of order $24$ and its centre of order $2$ in GAP.

Run from the repository root.

```sh
python run.py 9
python run.py 9 --only algebra
```
