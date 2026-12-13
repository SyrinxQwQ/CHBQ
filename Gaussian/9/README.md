# 9 · The Gaussian nine-ball

[Theorem 2](../../paper/F4.tex#L249) · [§A.4](../../paper/F4.tex#L1074) · [Verification sequence](verify.py) · [Tower index](../)

In $L_9=D_B\perp D_A\perp L_5$ the spherical word lifts to $\eta=c_Ac_B$. The two normal blocks can be interchanged. The proof uses this symmetry to deduce $c_A=1$ from $c_B=1$.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Lemma 4](../../paper/F4.tex#L293) | [Local cubic quotient of the braid group](src/local_braid_cubic.g) | `cubic` |
| [Lemma 14](../../paper/F4.tex#L903) | [Local centres and the abelianization matrix](src/verify_q9_algebra.py) | `algebra` |
| [Theorem 2](../../paper/F4.tex#L249) | [Block interchange and the graph on 32 roots](src/verify_q9_lattice.py) | `lattice` |

The default run writes `q9_lattice_certificate.json` and `q9_algebra_certificate.json` to `results/Gaussian/9/quick/`. The minors $6,-3,-16$ have gcd $1$, giving Smith invariants $(1,1)$. The `--full` option adds the GAP calculation of the local group of order $24$ and its centre of order $2$.

Run from the repository root.

```sh
python run.py 9
python run.py 9 --only algebra
```
