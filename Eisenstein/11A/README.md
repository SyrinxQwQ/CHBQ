# 11A · Four normal lines and the Baby Monster

[Theorem 16](../../paper/Bimonster.tex#L1176) · [Verification sequence](verify.py) · [Tower index](../)

Two restrictions use the same four marked normal lines. The common six-dimensional unitary action is compared first, followed by the radical and the central character.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Proposition 18](../../paper/Bimonster.tex#L1239) | [Normal frames and the inherited paths](src/lattice/four_normal_frame_returns.py) | `parents` |
| [Lemma 19](../../paper/Bimonster.tex#L1327) | [Generation on the 59,040 marked objects](src/geometry/complete_generation_replay.py) | `unitary` |
| [Proposition 22](../../paper/Bimonster.tex#L1441) | [Restriction to the six-dimensional Prym space](src/group/parent_prym_six.py) | `unitary` |
| [Proposition 23](../../paper/Bimonster.tex#L1512) | [The radical as an exterior cube](src/verification/four_normal_radical_witness.py) | `mixed` |
| [Proposition 23](../../paper/Bimonster.tex#L1512) | [Central character on 2,007,360 arrows](src/geometry/kondo_abelian_verify.cpp) | `descent` |
| [Lemma 24](../../paper/Bimonster.tex#L1564) | [Nine tangent generators and their 693 conjugates](src/verification/mixed_tangent_generation.py) | `mixed` |

The default run checks access, the unitary restrictions, the mixed witnesses and the centralizer bounds in `cech_commutant27.json` and `cech_mixed_bounds.json`. The full run also reconstructs the parent values and the generation and central-character deductions. The two-letter witness $b_1s$ and the stored 35-letter word both act trivially on $\operatorname{im}(J-I)$.

Run from the repository root.

```sh
python run.py 11A
python run.py 11A --only mixed
```
