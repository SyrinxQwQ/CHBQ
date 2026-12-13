# 10C · Three ordinary normal lines

[Theorem 9](../../paper/Bimonster.tex#L668) · [Verification sequence](verify.py) · [Tower index](../)

The computation compares the relative monodromy of the cubic threefold chart with the marked central cover. Both sides use the same twelve seeds.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Lemma 10](../../paper/Bimonster.tex#L724) | [Fermat mirrors for six triangle and four orthogonal-pair types](src/roots/fermat_mirrors.py) | `roots` |
| [Lemma 10](../../paper/Bimonster.tex#L724) | [Five delta windings and eighteen global cocycles](src/relations/replay_global_linkings.py) | `linkings` |
| [Lemma 10](../../paper/Bimonster.tex#L724) | [Normal cochains for 120 pairs and 110 triangles](src/roots/normal_center_triangle_cocycle.py) | `cocycles` |
| [Proposition 11](../../paper/Bimonster.tex#L829) | [Common marking of the geometric cells](src/chart/seed12_matching/joint_central_geometry_check.py) | `geometry` |
| [Proposition 11](../../paper/Bimonster.tex#L829) | [Generation before imposing special meridian relations](src/chart/seed12_matching/check_generation_without_special.py) | `presentation` |
| [Theorem 9](../../paper/Bimonster.tex#L668) | [Fourteen root words in the finite model](src/finite/verify_saved_atlas_slps.py) | `finite` |
| [Theorem 9](../../paper/Bimonster.tex#L668) | [Central values at every marked object](src/chart/seed12_matching/run_full_tensor_central.py) | `tensor` |

The default run checks the geometric tables, marked presentation and finite matrices, then reads the aggregate central counts. The full run reconstructs the mirror and winding tables, the exterior model and the tensor calculation. Its $177\,144$ markings carry $248+16$ cells each, giving $46\,766\,016$ comparisons. Inspect `central_cells.json` for the counts of the four central values. The tensor stage requires the most disk space.

Run from the repository root.

```sh
python run.py 10C
python run.py 10C --only roots
```
