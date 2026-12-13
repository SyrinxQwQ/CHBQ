"""Main theorem. Descent of the Monster covering along the mirror divisor."""


def parents(run):
    run.include("11B", "group/reused")
    run.include("12", "finite")


def model(run):
    parents(run)
    if run.full:
        (run.base / "finite/finite_certificate.json").unlink()
        run.python("finite/build_finite_certificate", local=True)
    run.python("finite/verify_finite_certificate", local=True)
    run.export("finite/finite_certificate.json")


def geometry(run):
    for name in (
        "embeddings",
        "l2_normalizer",
        "ordered_line_signs",
        "local_marked_orbits",
        "completed_cech_atlas",
    ):
        run.python("geometry/verify_" + name, local=True)
    for face in ("parent", "braid", "a3", "pair", "cubic"):
        run.python("geometry/verify_access", face, local=True, name="access_" + face)
    run.export("geometry/local_marked_orbits.json")


def gluing(run):
    if run.stage:
        parents(run)
    run.python("verify_hessian_quartic", local=True)
    run.python("verify_completed_label_cases", local=True)
    run.python("finite/audit_completed_label_coherence", local=True)
    run.python("finite/verify_s4_orthogonal_model", local=True)
    run.python("finite/verify_s4_anchor", local=True)


STAGES = dict(geometry=geometry, model=model, gluing=gluing)


def verify(run):
    geometry(run)
    model(run)
    gluing(run)
