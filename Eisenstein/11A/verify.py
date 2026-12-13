"""Theorem 11A. The two restrictions over four marked normal lines."""

from filecmp import cmp


def parent_paths(run):
    if run.full:
        run.python("lattice/native_dm_two_step")
        run.python("lattice/native_dm_two_step_audit")
        for check in (
            "kondo_jacobian_explicit",
            "prym_heisenberg_cellular_dictionary",
            "prym_heisenberg_correspondence",
        ):
            run.python("geometry/" + check)
    for check in (
        "lattice_exact",
        "inherited_3L1_paths",
        "skeleton_and_glue",
        "branch_orbits",
        "e1_pair_access",
        "theta_null_centrality",
        "four_normal_frame_returns",
    ):
        run.python("lattice/" + check)
    run.python("lattice/e1_pair_access", "--a3", name="a3_access")
    if run.full:
        exe = run.compile("group/golay_source_replay")
        prefix = run.base / "group"
        values = prefix / "twelve_actual_hl_values.replayed.bin"
        run.command("parent_values", exe, prefix / "twelve_actual_hl_replay.bin", values)
        assert cmp(values, prefix / "twelve_actual_hl_values.bin", shallow=False)
    run.python("lattice/native_full_frame_selector")
    run.python("geometry/hl_twelve_linear_interface")
    run.python("geometry/hl_twelve_seed_dictionary")
    run.python("group/twelve_actual_hl_analyze")


def unitary_comparison(run):
    if run.full:
        run.python("geometry/kondo_segre_node_deformation")
    run.python("lattice/segre_thirteen_line_frame")
    run.python("geometry/segre_canonical_polydisc")
    run.python("group/parent_prym_six")
    if run.full:
        run.python("geometry/prym6_full_source")
        run.python("geometry/complete_generation_replay")
    run.python("geometry/seed18_linear")
    run.python("geometry/seed18_independent_audit")
    if run.full:
        run.python("group/parent_collineation_switch")
        run.python("group/mmgroup_cech_flags")


def descent(run):
    run.python("geometry/braid_pair_source")
    run.python("lattice/cech_primitive_flags")
    run.python("geometry/coherence_flag_checks")
    run.python("lattice/cech_tangent_words")
    if run.full:
        run.python("geometry/mixed_tangent_fan")
        run.python("group/cech_extra_tangents")
        run.python("group/cech_weighted_independent")
    run.python("group/cech_commutant27")
    run.python("group/cech_mixed_bounds")
    if run.full:
        exe = run.compile("geometry/kondo_abelian_verify")
        run.command(
            "central_character", exe, run.base / "geometry/kondo_central_character_groupoid.bin"
        )


def mixed(run):
    run.include("10C", "finite/nine_ball_subgroup_certificate.json")
    run.python("verification/mixed_tangent_generation")
    run.python("verification/four_normal_radical_witness")


STAGES = dict(parents=parent_paths, unitary=unitary_comparison, descent=descent, mixed=mixed)
STAGE_INPUTS = {
    "mixed": (
        "verification",
        "group/parent_prym_six_input.json",
        "group/parent_prym_six.json",
        "group/q222_kernel_word.json",
        "geometry/mixed_tangent_fan.json",
        "group/cech_mixed_bounds.json",
    )
}


def verify(run):
    parent_paths(run)
    unitary_comparison(run)
    descent(run)
    mixed(run)
    run.export("group/cech_commutant27.json")
    run.export("group/cech_mixed_bounds.json")
    if run.full:
        run.export("geometry/complete_generation_replay.json")
        run.export("group/parent_collineation_switch.json")
