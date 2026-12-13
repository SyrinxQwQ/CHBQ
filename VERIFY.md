# Verifying the computations

[CHBQ](README.md) · [Eisenstein computations](Eisenstein/) · [Gaussian computations](Gaussian/)

Each tower has its own inputs and dependencies. Run the commands from the repository root.

| Paper | Source | Default checks | Reconstruct all stages |
| --- | --- | --- | --- |
| [The Bimonster Really Lives on Allcock’s 13-Ball](paper/Bimonster.pdf) | [TeX](paper/Bimonster.tex) | `python run.py Bimonster` | `python run.py Bimonster --full` |
| [The exceptional group $F_4(3)$ as a complex hyperbolic braid quotient](paper/F4.pdf) | [TeX](paper/F4.tex) | `python run.py F4` | `python run.py F4 --full` |

## Getting started

Use Python 3.10 on x86-64 Linux or Ubuntu under WSL. Create a virtual environment and choose a tower.

```sh
python3 -m venv .venv
. .venv/bin/activate
```

For the Gaussian balls, start with the Smith normal form in the proof of Theorem 2.

```sh
python -m pip install -r Gaussian/requirements.txt
python run.py Gaussian/9 --only algebra
```

For the Eisenstein tower, start with the mixed tangent generators and the radical in §5.

```sh
python -m pip install -r Eisenstein/requirements.txt
python run.py Eisenstein/11A --only mixed
```

The Eisenstein computations also use GNU C++17 with OpenMP and libquadmath, and GAP with the Small Groups, Transitive Groups and Primitive Groups libraries. The full Gaussian nine-ball check uses GAP for the local cubic group. On Ubuntu the system packages can be installed with

```sh
sudo apt install g++ gap-core gap-libs gap-smallgrp gap-transgrp gap-primgrp
```

To check both towers, install `requirements.txt` and run `python run.py all`.

## Selecting a computation

| Command | Scope |
| --- | --- |
| `python run.py` | List the computations by tower in proof order. |
| `python run.py Eisenstein --list` | Preview the Eisenstein computations. |
| `python run.py Eisenstein` | Check the Eisenstein tower alone. |
| `python run.py Gaussian` | Check the Gaussian tower alone. |
| `python run.py Eisenstein/10C` | Check 10C using the supplied tables and words. |
| `python run.py 10C --only list` | List the stages available for 10C. |
| `python run.py 10C --only roots` | Reconstruct the twenty root enumerations alone. |
| `python run.py 9B --only paths --branch 17` | Certify one branch of the determinantal pencil. |
| `python run.py 10B --full -j 8` | Include the longer reconstructions for this chapter. |

Use the ID alone when it identifies a unique slice. The two paper commands select their own chapters in proof order.

Each slice reads its inputs directly from the repository and can run independently. The default run uses saved path, group and incidence data where indicated in the slice guide. A named stage runs its own reconstruction, including the longer steps in that stage. Branch indices start at zero.

## Results and resources

The runner expands inputs in a temporary directory for each slice and keeps logs and selected outputs in `results/<tower>/<ID>/<mode>/`. A successful run writes `summary.json` with step timings. A single branch has its own subdirectory. Use `--output DIR` for a separate set of results and `--keep-work` to inspect intermediate files.

Full reconstructions can take hours. Use `-j` to choose between 1 and 8 workers for independent paths, walls and the central calculation. For the full 10C computation, allow 25 GB of free scratch space and use `--scratch DIR` on a local disk. Leave Python assertions enabled. The environment variables `CXX` and `GAP_EXECUTABLE` select the compiler and GAP executable.

## Building the papers

Both sources include their TikZ figures and bibliographies. With XeLaTeX and latexmk installed, build either paper from the repository root.

```sh
latexmk -xelatex -outdir=results/papers paper/Bimonster.tex
latexmk -xelatex -outdir=results/papers paper/F4.tex
```

## Adding a slice

Use the table ID as the directory name under the tower. Put the theorem and its commands in `README.md`, the programs in `src/` and any inputs in `data/`. Define `verify(run)` and the named `STAGES` in `verify.py`. Register the ID in `TOWERS` in [run.py](run.py) and link the directory from both the classification table and the tower index. The `PAPERS` entries specify the slices used by each paper in proof order.
