# 11B · The central extension of the Fischer group

[Theorem 33](../../paper/Bimonster.tex#L2150) · [Verification sequence](verify.py) · [Tower index](../)

The two marked normal lines span $L_2$. Transport from $10B$ identifies the common generators and the arm exchange in the $Y_{442}$ presentation.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Proposition 34](../../paper/Bimonster.tex#L2199) | [Move the parent relations through the two marked embeddings](src/lattice/two_parent_relation_transfer.py) | `transport` |
| [Proposition 34](../../paper/Bimonster.tex#L2199) | [Compare the two overlap maps](src/geometry/overlap_glue_eleven.py) | `transport` |
| [Theorem 33](../../paper/Bimonster.tex#L2150) | [Finite model and arm exchange](src/group/verify_finite_model.py) | `finite` |
| [Theorem 33](../../paper/Bimonster.tex#L2150) | [Parent images and mixed generators](src/checks/finite_interfaces.py) | `finite` |

The default run checks the lattice, ordinary skeleton and finite model. The full run recomputes the parent and mixed subgroup images in GAP. The centre of order three is tested again in §9 using the same marked braid source.

Run from the repository root.

```sh
python run.py 11B
python run.py 11B --only transport
```
