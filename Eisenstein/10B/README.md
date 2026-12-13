# 10B · Restriction to the Fischer group of degree 31,671

[Theorem 25](../../paper/Bimonster.tex#L1811) · [Verification sequence](verify.py) · [Tower index](../)

The $9B$ tube and the additional ordinary meridian give the $Y_{532}$ presentation. The orthogonal eight-ball of Appendix B controls the common unitary image.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Proposition 26](../../paper/Bimonster.tex#L1854) | [Lattice embeddings, phases and the ordinary skeleton](src/lattice/fi23_ambient_embedding.py) | `lattice` |
| [Theorem 25](../../paper/Bimonster.tex#L1811) | [Subgroup chain and ribbon centralizers](src/finite/replay_local_interfaces.py) | `interfaces` |
| [Appendix B](../../paper/Bimonster.tex#L2703) | [Nodal chart and eight-dimensional moduli rank](src/verification/nodal_moduli_rank.py) | `fan` |
| [Lemma 44](../../paper/Bimonster.tex#L2747) | [Projected fan in the orthogonal section](src/verification/eight_ball_fan_scope_check.py) | `fan` |
| [Proposition 45](../../paper/Bimonster.tex#L2786) | [Braids of the nodal pencil](src/eight_direct_transport.py) | `paths` |
| [Proposition 45](../../paper/Bimonster.tex#L2786) | [Unitary action on the 693 root lines](src/eight_presentation/unitary_fischer_identification.py) | `section` |
| [Proposition 46](../../paper/Bimonster.tex#L2812) | [Order-three lift and its action on the centre](src/eight_presentation/diagonal_outer_lift.g) | `lift` |

The default run checks the supplied 249 braids and the induced relations. The full run also reconstructs their transports and the subgroup chain. For one path, select a branch from 0 to 248. The `fan` stage checks the seven marked roots, the projected vertices and the 621 ordinary and 79 long-root axis tests. The `lift` stage compares the order of the group with the order of the graph of its proposed automorphism.

Run from the repository root.

```sh
python run.py 10B
python run.py 10B --only lift
```
