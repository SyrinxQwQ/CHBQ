#!/usr/bin/env python3
from pathlib import Path
import argparse, json, subprocess, sys

p = argparse.ArgumentParser()
p.add_argument("--gap", required=True)
args = p.parse_args()
here = Path(__file__).resolve().parent
work = here.parent.parent
for name in ["y_upper_chain", "y432_index", "y532_over_y432"]:
    out = here / (name + ".out")
    with out.open("w") as f:
        subprocess.run(
            [args.gap, "-q", "--quitonbreak", str(here / (name + ".g"))],
            cwd=work,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    text = out.read_text()
    print(text, end="")
    if "INCOMPLETE" in text or "Error" in text:
        raise RuntimeError(name + " did not finish")
tab = json.loads((here / "y432_coset_table.json").read_text())["table"]
(here / "y432_perms.g").write_text(
    "pg:=List(" + json.dumps(tab[::2], separators=(",", ":")) + ",PermList);;\n"
)
for name in ["y432_faithful", "find_standard_pair"]:
    out = here / (name + ".out")
    with out.open("w") as f:
        subprocess.run(
            [args.gap, "-q", "--quitonbreak", str(here / (name + ".g"))],
            cwd=work,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(out.read_text(), end="")
with (here / "independent_check.out").open("w") as f:
    subprocess.run(
        [sys.executable, str(here / "independent_check.py")],
        cwd=work,
        stdout=f,
        stderr=subprocess.STDOUT,
        check=True,
    )
print((here / "independent_check.out").read_text())
