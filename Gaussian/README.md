# Gaussian tower · $k=3$

[Classification](../README.md) · [Verification guide](../VERIFY.md) · [Requirements](requirements.txt)

## The exceptional group $F_4(3)$ as a complex hyperbolic braid quotient

[Paper](../paper/F4.pdf) · [TeX](../paper/F4.tex) · [Appendix A](../paper/F4.tex#L959)

The fourteen point and line meridians of the Fano plane give a common marking. The seven-ball calculation identifies their image in the Chevalley group. The nine-ball calculation uses the two corresponding normal central elements.

| Paper | Conclusion | Chapter |
| --- | --- | --- |
| §§2–3, Theorems 1 and 9 | $Q_7\cong F_4(3)$ and ordinary meridian generation | [7-ball](7/) |
| §4, Theorem 2 and Lemma 14 | $Q_9=1$ | [9-ball](9/) |

## Running the computations

```sh
python -m pip install -r Gaussian/requirements.txt
python run.py Gaussian
python run.py 7 --only lattice
python run.py 9 --full
```

For the path calculations in §3 and Appendix A.3 use `python run.py 7 --full`. The nine-ball calculation imports the [Fano marking](7/src/fano_model.py) directly. It can run before the seven-ball calculation.
