# Eisenstein tower · $k=2$

[Classification](../README.md) · [Verification guide](../VERIFY.md) · [Requirements](requirements.txt)

## The Bimonster Really Lives on Allcock’s 13-Ball

[Paper](../paper/Bimonster.pdf) · [TeX](../paper/Bimonster.tex)

[Theorem 2](../paper/Bimonster.tex#L163) lists the six restrictions that enter the proof of [Theorem 1](../paper/Bimonster.tex#L86). The table follows the order of the proof. The last row gives the descent to the full ball.

| Section | Theorem | Normal lattice | Full group | Computation |
| --- | --- | --- | --- | --- |
| §3 | 9 | $3L_1$ | $C_2\times 2^2.{}^2E_6(2)$ | [10C](10C/) |
| §4 | 12 | $L_2\perp 2L_1$ | $C_2\times 2.\mathrm{Fi}_{22}$ | [9B](9B/) |
| §5 | 16 | $2L_1$ | $C_2\times 2.\mathbb B$ | [11A](11A/) |
| §6 | 25 | $L_2\perp L_1$ | $C_2\times\mathrm{Fi}_{23}$ | [10B](10B/) |
| §7 | 27 | $L_1$ | $C_2\times\mathbb M$ | [12](12/) |
| §8 | 33 | $L_2$ | $(3.\mathrm{Fi}_{24}')\mathbin{:}2$ | [11B](11B/) |
| §9 | 1 | $0$ | $(\mathbb M\times\mathbb M)\rtimes C_2$ | [13](13/) |

## Running the computations

```sh
python -m pip install -r Eisenstein/requirements.txt
python run.py Eisenstein
```

The [extension argument in §2](../paper/Bimonster.tex#L209) uses marked overlaps. Each chapter loads the earlier root columns, words and normal data it needs directly. To examine the final gluing or one of its inputs, select the corresponding stage.

```sh
python run.py 12 --only overlap
python run.py 11B --only finite
python run.py 13 --only gluing
```

`python run.py Eisenstein --full` includes the central tensor calculation, the 383 and 249 path families and the finite group reconstructions. Appendix A is indexed under the theorem that uses each computation. [Appendix B](../paper/Bimonster.tex#L2703) belongs to [10B](10B/).
