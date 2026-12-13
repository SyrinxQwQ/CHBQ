"""Theorem Q7. Fano meridians, the marked chart and its fillings."""


def lattice(run):
    out = run.out
    run.python("verify_lattice_geometry", out / "lattice_geometry.json")
    run.python("verify_johnson", out / "johnson.json")
    run.python("verify_fano", out / "fano.json")
    run.python("d4_mark_orbits", out / "d4_mark_orbits.json")


def quotient(run):
    data, out = run.work / "data", run.out
    run.python("verify_membership", data, out / "membership.json")
    run.python("verify_fillings", data, out / "fillings.json")
    run.python("audit_full_q7_certificate", data)


def paths(run):
    data = run.work / "data"
    if run.branch is not None:
        run.python(
            "certify_generic_chart",
            data,
            run.out / "path.json",
            "--start",
            run.branch,
            "--end",
            run.branch + 1,
        )
        return
    for name, flags in (("roots", ["--roots"]), ("paths", []), ("degree_drop", ["--degree-drop"])):
        run.python(
            "certify_generic_chart", data, run.out / f"generic_{name}.json", *flags, name=name
        )


def fillings(run):
    data, out = run.work / "data", run.out
    run.python("certify_marking", data / "braids.json", out / "marking_paths.json")
    run.python("certify_f1_marking", data / "f1.json", out / "f1_marking.json")
    for wall in ("f1", "weierstrass", "degree_f"):
        run.python(
            "certify_fillings",
            wall.replace("_", "-"),
            data / f"{wall}.json",
            out / f"{wall}_path.json",
            name=wall,
        )
    run.python("verify_polynomial_data", data, out / "polynomial_data.json")


STAGES = dict(lattice=lattice, quotient=quotient, paths=paths, fillings=fillings)


def verify(run):
    lattice(run)
    quotient(run)
    if run.full:
        paths(run)
        fillings(run)
