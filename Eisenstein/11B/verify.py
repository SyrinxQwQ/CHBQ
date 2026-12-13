"""Theorem 11B. From the 10B branch to the Y442 presentation."""


def parents(run):
    run.include("10C", "roots")
    run.include("9B", "lattice")
    run.include("10B", "lattice", "finite")


def transport(run):
    parents(run)
    for name in (
        "fi24_lattice_exact",
        "occupied_factor_phase",
        "cross_pair_exact_replay",
        "ordered_pair_signs",
        "two_parent_relation_transfer",
        "retained_normal_transport",
        "braid_bridge_transport",
        "braid_source_A3_access",
    ):
        run.python("lattice/" + name)
    run.python("geometry/ordinary_skeleton_certificate")
    run.python("lattice/braid_source_lattice")
    for name in ("fi23_tube_sign_certificate", "overlap_glue_eleven", "braid_source_glue"):
        run.python("geometry/" + name)


def finite(run):
    if run.stage:
        parents(run)
    for name in (
        "verify_finite_model",
        "braid_centralizer_generation",
        "verify_local_double_bridge",
        "check_arm_swap",
        "verify_A11_arm_swap",
    ):
        run.python("group/" + name)
    if run.full:
        for name in ("parent_interfaces", "K_generators_check"):
            (run.base / "group" / (name + ".json")).unlink(missing_ok=True)
        run.group("group/parent_interfaces", "A6_chain_bridge_image", "D_equals_W=true")
        run.group("group/K_generators_check", "PASS: eight ordinary roots plus f2 generate K")
        run.python("checks/finite_interfaces")
        run.export("group/parent_interfaces.json")
        run.export("group/K_generators_check.json")


STAGES = dict(transport=transport, finite=finite)


def verify(run):
    transport(run)
    finite(run)
    run.export("lattice/fi24_lattice_exact.json")
    run.export("lattice/two_parent_relation_transfer.json")
    run.export("geometry/overlap_glue_eleven.json")
