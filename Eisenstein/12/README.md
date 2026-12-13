# 12 · Descent to the Monster

[Theorem 27](../../paper/Bimonster.tex#L1792) · [Verification sequence](verify.py) · [Tower index](../)

The two $11A$ parents meet in the $10B$ source. The same normal phases are used in the local return words and in the two embeddings into the Monster.

| Argument | Computation | Stage |
| --- | --- | --- |
| [Lemmas 28–29](../../paper/Bimonster.tex#L1817) | [Centralizers and the common image](src/finite/verify_overlap.py) | `overlap` |
| [Propositions 30–31](../../paper/Bimonster.tex#L1885) | [Parent embeddings and access for the ten nooses](src/upper/verify_access.py) | `parents` |
| [Proposition 32](../../paper/Bimonster.tex#L1932) | [Returns of the marked normal flags](src/upper/verify_normal_returns.py) | `returns` |
| [Proposition 32](../../paper/Bimonster.tex#L1932) | [All 648 ordered flags in the local lattice](src/upper/verify_l4_returns.py) | `returns` |

The last calculation enumerates 72 vectors on 12 root lines. The 648 transports form nine spans with 72 flags each. Each word is evaluated in the ambient $L_4$ while fixing $\nu$. The overlap calculation compares the group invariants with the data used in §9. Both chapter modes run the same checks.

Run from the repository root.

```sh
python run.py 12
python run.py 12 --only returns
```
