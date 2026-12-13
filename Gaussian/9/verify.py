"""Theorem Q9. Two normal central elements and the scalar relation."""


def lattice(run):
    run.python("verify_q9_lattice")
    run.export(run.work / "results/q9_lattice_certificate.json")


def algebra(run):
    run.include("7", "fano_model.py")
    run.python("verify_q9_algebra")
    run.export(run.work / "results/q9_algebra_certificate.json")


def cubic(run):
    run.group("local_braid_cubic", "Center order: 2")


STAGES = dict(lattice=lattice, algebra=algebra, cubic=cubic)


def verify(run):
    lattice(run)
    algebra(run)
    if run.full:
        cubic(run)
