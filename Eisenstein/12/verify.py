"""The twelve-ball theorem. The two 11A parents and their common 10B source."""

from checks import read


def parents(run):
    py = run.python
    py("lattice/verify_lattice", local=True)
    py("model/verify_model", local=True)
    py("upper/verify_embeddings", local=True)
    for face in ("pair", "a3", "new", "braid"):
        py("upper/verify_access", face, local=True, name="access_" + face)


def overlap(run):
    py = run.python
    # Compare the shared invariants. The chosen 2A conjugators can vary.
    file = run.base / "finite/overlap_rigidity_certificate.json"
    expected = read(file)
    file.unlink()
    py("finite/verify_overlap", local=True)
    actual = read(file)
    for field in (
        "Y333_even_center_2A_certificates",
        "braid_pair_2A_inertia_certificates",
        "elapsed_seconds",
    ):
        expected.pop(field, None)
        actual.pop(field, None)
    assert expected == actual, "The overlap invariants differ from the 13-ball input."
    run.export("finite/overlap_rigidity_certificate.json")


def returns(run):
    py = run.python
    py("local_completion", local=True)
    py("local_flags", local=True)
    py("upper/verify_normal_returns", local=True)
    py("upper/verify_l4_returns", local=True)
    run.export("local_completion.json")
    run.export("local_flags.json")


STAGES = dict(parents=parents, overlap=overlap, returns=returns)


def verify(run):
    parents(run)
    overlap(run)
    returns(run)
