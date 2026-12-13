# 9B · Determinantal scrolls and the Fischer group

[Theorem 12](../../paper/Bimonster.tex#L974) · [Verification sequence](verify.py) · [Tower index](../)

The restriction from $10C$ fixes the marked nooses in the determinantal chart. The resulting presentation is compared with the Fischer action on $3\,510$ points.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Proposition 13](../../paper/Bimonster.tex#L1032) | [Recover the based nooses](src/lattice/nine_ball_seed_recovery.py) | `nooses` |
| [Proposition 14](../../paper/Bimonster.tex#L1059) | [Chart, boundary and marked cover](src/geometry/determinantal_chart_certificate.py) | `chart` |
| [Proposition 15](../../paper/Bimonster.tex#L1147) | [Fixed-fibre braids and two coset enumerations](src/global/relation383_independent_check.py) | `presentation` |
| [Proposition 15](../../paper/Bimonster.tex#L1147) | [Transport of the 383 fibre branches](src/presentation/determinantal_braid_transport_strict.cpp) | `paths` |
| [Proposition 15](../../paper/Bimonster.tex#L1147) | [Radial braid for the scalar action](src/presentation/determinantal_mu3_certified.cpp) | `radial` |
| [Proposition 15](../../paper/Bimonster.tex#L1147) | [Seven-node wall transports](src/presentation/determinantal_seventh_wall_certified.cpp) | `walls` |

The upper bound in Proposition 15 uses 383 of the 387 projection values. The 383 branch relations, 20 relations from ten walls, ten involution squares and the scalar cube give 414 relations. The default run checks the stored path data and the coset tables. The full run also reconstructs the projection and transports. Select a path from 0 to 382 or a wall from 0 to 9. See `source_relations.json` and `finite_source.json` for the two sides of the comparison.

Run from the repository root.

```sh
python run.py 9B
python run.py 9B --only walls --branch 0
```
