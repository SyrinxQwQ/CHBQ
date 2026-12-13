# CHBQ · Complex Hyperbolic Ball Quotients

CHBQ aims to classify complex hyperbolic ball quotients in the Eisenstein and Gaussian towers. Mirror roots span the normal lattice $M$, and the subball lies in $M^\perp$. The group column records the quotient obtained by imposing $m^k=1$ on mirror meridians. **(?)** marks a conjectural group.

[Eisenstein computations](Eisenstein/) · [Gaussian computations](Gaussian/) · [Verification guide](VERIFY.md)

## Eisenstein tower · $k=2$

Each mirror in Allcock’s 13-ball is perpendicular to a root of Hermitian norm $3$ over $\mathbb Z[\omega]$, where $\omega$ is a primitive cube root of unity. The positive definite root lattice normal to a mirror intersection is an orthogonal sum of copies of $A_2$, $D_4$, $E_6$ and $E_8$. These four irreducible blocks have Eisenstein ranks $1$, $2$, $3$ and $4$, respectively. Imposing $m^2=1$ gives the corresponding local groups $S_2$, $S_3$, $S_4$ and $S_5$. The ranks add up to the codimension $13-d$ of a $d$-ball. For example, the three partitions of $3$ give $E_6$ (10A), $D_4\oplus A_2$ (10B) and $A_2^{\oplus 3}$ (10C). Counting partitions into parts of size at most $4$ gives $1,1,2,3,5,6$ cases from dimension $13$ down to $8$. In dimension $7$, $A_2^{\oplus 6}$ can occur either primitively or with index $3$ in a saturation with the same roots.

The group column retains one central involution for 11A and two for 10C. For 12, 10B and 9B it gives the effective group. The [Eisenstein index](Eisenstein/) lists the full orbifold groups and their normal lattices.

| ID | Normal lattice $M$ | Group | Moduli space | Proof |
| --- | --- | --- | --- | --- |
| [13](Eisenstein/13/) | $0$ | $\mathbb M\wr C_2$ | Unknown | [[1]](paper/Bimonster.pdf) Thm. 1 |
| [12](Eisenstein/12/) | $A_2$ | $\mathbb M$ | Unknown | [[1]](paper/Bimonster.pdf) Thm. 27 |
| [11A](Eisenstein/11A/) | $A_2^{\oplus 2}$ | $2\cdot\mathbb B$ | Unknown | [[1]](paper/Bimonster.pdf) Thm. 16 |
| [11B](Eisenstein/11B/) | $D_4$ | $(3\cdot\mathrm{Fi}_{24}')\mathbin{:}2$ | Unknown | [[1]](paper/Bimonster.pdf) Thm. 33 |
| 10A | $E_6$ | $O_{10}^{-}(2)$ | Cubic threefolds [[3]](https://arxiv.org/abs/math/0608287) | [[4]](https://arxiv.org/pdf/2310.20124v3#page=82) Cor. 8.6 |
| [10B](Eisenstein/10B/) | $D_4\oplus A_2$ | $\mathrm{Fi}_{23}$ | Unknown | [[1]](paper/Bimonster.pdf) Thm. 25 |
| [10C](Eisenstein/10C/) | $A_2^{\oplus 3}$ | $2^2\cdot{}^2E_6(2)$ | Marked cubic threefolds | [[1]](paper/Bimonster.pdf) Thm. 9 |
| 9A | $E_8$ | $S_{12}$ | 12 unordered points on $\mathbb P^1$ | [[5]](https://arxiv.org/abs/2309.00148) §5, Rem. 7.3 |
| [9B](Eisenstein/9B/) | $D_4\oplus A_2^{\oplus 2}$ | $\mathrm{Fi}_{22}$ | Cubic threefolds with a marked determinantal presentation | [[1]](paper/Bimonster.pdf) Thm. 12 |
| 9C | $E_6\oplus A_2$ | $\mathrm{Sp}_8(2)$ | Genus 4 curves | [[4]](https://arxiv.org/pdf/2310.20124v3#page=83) Rem. 8.7 |
| 9D | $D_4^{\oplus 2}$ | $\mathrm{P}\Omega_8^+(3)\mathbin{:}S_3$ (?) | Unknown | — |
| 9E | $A_2^{\oplus 4}$ | $2^2\cdot 2^{1+20}\mathbin{:}U_6(2)$ (?) | Marked one-nodal cubic threefolds | — |
| 8A | $E_8\oplus A_2$ | $S_{10}$ (?) | One double point and ten simple points on $\mathbb P^1$ | — |
| 8B | $E_6\oplus D_4$ | $O_8^+(2)$ (?) | Cubic threefolds with an $A_2$ singularity | — |
| 8C | $E_6\oplus A_2^{\oplus 2}$ | $2^{1+6}\mathbin{:}\mathrm{Sp}_6(2)$ (?) | Cubic threefolds with two nodes | — |
| 8D | $D_4^{\oplus 2}\oplus A_2$ | $\Omega_7(3)$ (?) | Unknown | — |
| 8E | $D_4\oplus A_2^{\oplus 3}$ | $2\cdot U_6(2)$ (?) | Unknown | — |
| 8F | $A_2^{\oplus 5}$ | Unknown | Unknown | — |

## Gaussian tower · $k=3$

The Gaussian tower starts with the Barnes–Wall 9-ball over $\mathbb Z[i]$. Roots of Hermitian norm $2$ define reflections of order $4$. There are only two irreducible blocks, $\langle 2\rangle$ of Gaussian rank $1$ and $D_4$ of rank $2$. Imposing $m^3=1$ gives the local groups $C_3$ and $\mathrm{SL}_2(3)$, respectively. The tower branches as early as dimension $7$. A pair of roots whose reflections braid spans a $D_4$ block. Their mirrors cut out the Fano 7-ball, while orthogonal roots in distinct $D_4$ blocks give a different 7-ball. The table follows the Fano branch. A mirror in the Fano 7-ball gives Kondō’s 6-ball for plane quartics. Its hyperelliptic divisor leads to the 5-ball for eight unordered points on $\mathbb P^1$.

| ID | Normal lattice $M$ | Group | Moduli space | Proof |
| --- | --- | --- | --- | --- |
| [9](Gaussian/9/) | $0$ | $1$ | Unknown | [[2]](paper/F4.pdf) Thm. 2 |
| 8 | $\langle 2\rangle$ | $\mathbb Z/3\mathbb Z$ (?) | Unknown | — |
| [7](Gaussian/7/) | $D_4$ | $F_4(3)$ | Unknown | [[2]](paper/F4.pdf) Thm. 1 |
| 6 | $D_4\oplus\langle 2\rangle$ | $3^{14}\rtimes\mathrm{Sp}_6(3)$ (?) | Smooth plane quartics [[6]](https://doi.org/10.1515/crll.2000.069) | — |
| 5 | $D_4^{\oplus 2}$ | $\mathrm{PSp}_6(3)$ (?) | 8 unordered points on $\mathbb P^1$ (genus 3 hyperelliptic curves) [[7]](https://arxiv.org/abs/math/0504233) | — |

## References

[1] Syrinx Achatini. [The Bimonster Really Lives on Allcock’s 13-Ball](paper/Bimonster.pdf).

[2] Syrinx Achatini. [The exceptional group $F_4(3)$ as a complex hyperbolic braid quotient](paper/F4.pdf).

[3] Daniel Allcock, James A. Carlson and Domingo Toledo. [The Moduli Space of Cubic Threefolds as a Ball Quotient](https://arxiv.org/abs/math/0608287).

[4] Eduard Looijenga. [Cubic threefolds moduli and the Monster group](https://arxiv.org/abs/2310.20124v3).

[5] Daniel Allcock and Tathagata Basak. [The Deligne–Mostow 9-ball, and the monster](https://arxiv.org/abs/2309.00148).

[6] Shigeyuki Kondō. [A complex hyperbolic structure for the moduli space of curves of genus three](https://doi.org/10.1515/crll.2000.069).

[7] Shigeyuki Kondō. [The moduli space of 8 points on $\mathbb P^1$ and automorphic forms](https://arxiv.org/abs/math/0504233).
