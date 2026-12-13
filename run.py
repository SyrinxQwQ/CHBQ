"""Run the computations for Complex Hyperbolic Ball Quotients."""

import argparse
import os
import runpy
import sys
import tempfile
from pathlib import Path

from checks import Chapter

ROOT = Path(__file__).resolve().parent
# Each tower lists its computations in proof order. The first entry of each
# pair is the working directory used by the mathematical programs.
TOWERS = {
    "Eisenstein": {
        "10C": ("ten_c", "Cubic threefolds and the relative centre"),
        "9B": ("nine_b", "Determinantal scrolls and Fi22"),
        "11A": ("", "Four normal lines and the Baby Monster"),
        "10B": ("ten_b", "Restriction to Fi23"),
        "12": ("twelve", "Descent to the Monster"),
        "11B": ("eleven_b", "The central extension of Fi24'"),
        "13": ("thirteen", "Bimonster descent"),
    },
    "Gaussian": {
        "7": ("scripts", "Gaussian seven-ball and F4(3)"),
        "9": ("scripts", "Collapse of the Gaussian nine-ball"),
    },
}
PAPERS = {
    "BIMONSTER": ("Eisenstein", ("10C", "9B", "11A", "10B", "12", "11B", "13")),
    "F4": ("Gaussian", ("7", "9")),
}


def select(target):
    if target in PAPERS:
        tower, keys = PAPERS[target]
        return [(tower, key) for key in keys]
    matches = [(tower, target) for tower, chapters in TOWERS.items() if target in chapters]
    if len(matches) > 1:
        choices = " or ".join(f"{tower}/{key}" for tower, key in matches)
        raise ValueError(f"ambiguous slice {target}. Choose {choices}")
    if matches:
        return matches
    return [
        (tower, key)
        for tower, chapters in TOWERS.items()
        for key in chapters
        if target in ("LIST", "ALL", tower.upper(), f"{tower.upper()}/{key}")
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        nargs="?",
        default="list",
        type=lambda name: name.upper().replace("\\", "/").rstrip("/"),
        help="Eisenstein, Gaussian, all, a paper, or a slice such as 10C or Gaussian/9",
    )
    parser.add_argument("--list", action="store_true", help="list selected computations and exit")
    parser.add_argument("--full", action="store_true", help="include the longer reconstructions")
    parser.add_argument(
        "--only",
        metavar="STAGE",
        help="repeat one stage of a slice, or list its stages with --only list",
    )
    parser.add_argument("--branch", type=int, help="zero-based path or wall number")
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=4,
        choices=range(1, 9),
        help="parallel workers for centre and path computations (default 4)",
    )
    parser.add_argument("--scratch", type=Path, help="parent directory for temporary computations")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results", help="directory for logs and results"
    )
    parser.add_argument(
        "--keep-work", action="store_true", help="retain each temporary computation"
    )
    args = parser.parse_args()
    try:
        selected = select(args.target)
    except ValueError as exc:
        parser.error(str(exc))
    if not selected:
        parser.error("unknown target. Run python run.py --list to see available computations")
    if args.only and len(selected) != 1:
        parser.error("--only needs a single slice, e.g. 10C --only list")
    if args.branch is not None:
        counts = {
            ("Gaussian", "7", "paths"): 132,
            ("Eisenstein", "9B", "paths"): 383,
            ("Eisenstein", "9B", "walls"): 10,
            ("Eisenstein", "10B", "paths"): 249,
        }
        if not 0 <= args.branch < counts.get((*selected[0], args.only), 0):
            parser.error(
                "choose a path of 7 (0..131), 9B (0..382), 10B (0..248) or a wall of 9B (0..9)"
            )
    if args.list or args.target == "LIST":
        for tower, key in selected:
            print(f"{tower + '/' + key:20} {TOWERS[tower][key][1]}")
        return
    if not __debug__:
        parser.error("These computations require Python assertions. Run without -O or -OO.")
    if args.scratch:
        args.scratch = args.scratch.resolve()
        args.scratch.mkdir(parents=True, exist_ok=True)
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    os.environ.pop("PYTHONOPTIMIZE", None)
    os.environ.update(
        PYTHONINTMAXSTRDIGITS="0",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS=str(args.jobs),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
    )
    for tower, key in selected:
        chapters = TOWERS[tower]
        module = runpy.run_path(str(ROOT / tower / key / "verify.py"))
        stages = module.get("STAGES", {})
        if args.only == "list":
            print(key, *stages)
            continue
        if args.only and args.only not in stages:
            parser.error(f"choose a stage for {key} from {', '.join(stages)}")
        print(f"\n{tower}/{key}   {chapters[key][1]}", flush=True)
        settings = dict(prefix=f"chbq-{key}-", dir=args.scratch)
        if args.keep_work:
            tmp = None
            work = tempfile.mkdtemp(**settings)
            print("Working directory", work)
        else:
            tmp = tempfile.TemporaryDirectory(**settings)
            work = tmp.name
        try:
            chapter = Chapter(key, ROOT / tower, chapters, Path(work).resolve(), args)
            inputs = module.get("STAGE_INPUTS", {}).get(args.only, ())
            chapter.include(key, *inputs)
            action = stages[args.only] if args.only else module["verify"]
            action(chapter)
            chapter.finish()
        finally:
            if tmp:
                tmp.cleanup()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
