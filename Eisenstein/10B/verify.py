"""Theorem 10B and the orthogonal eight-ball appendix."""

import os
import shutil
import subprocess
import sys

from checks import read


def lattice(run):
    for check in (
        "fi23_lattice_exact",
        "fi23_ambient_embedding",
        "fi23_pair_primitivity",
        "fi23_discriminant_scalars",
        "fi23_divisor_sign_arithmetic",
        "detq_chart_local",
        "fi23_trace_types",
        "fi23_local_completion",
        "local_phase_compensation",
        "local_phase_normalizer",
        "restored_e1_local_phase",
        "local_phase_independence",
        "fold_swap_exact",
        "normalization_switch_generators",
        "pair_line_signs",
        "three_normal_E7_symmetry",
        "mixed_ribbon_transport_exact",
        "triple_transport_exact",
        "triple_transport_primitivity",
        "d24_generic_gate",
        "eight_direct_initial_independent",
    ):
        run.python("lattice/" + check)
    run.python("geometry/ordinary_skeleton_certificate")


def lift(run):
    run.python("eight_presentation/diagonal_outer_lift")
    run.group("eight_presentation/diagonal_outer_lift", "Order-three lift verified")


def orthogonal_section(run):
    run.python("geometry/nodal_determinantal_eight_chart")
    run.python("geometry/six_a2_k3_section")
    for check in (
        "source_short_rewrite",
        "homomorphism_rigidity",
        "certify_strict_rigidity_input",
        "unitary_fischer_identification",
        "check_su6_lifts",
        "event_singularity_types",
    ):
        run.python("eight_presentation/" + check)
    lift(run)
    for check in ("e7_field_center_action", "su6_lift_orders"):
        run.group("eight_presentation/" + check)


def recalculate_paths(run):
    if run.branch is not None:
        return paths(run)
    run.python("eight_presentation/dual_projection_crt", run.base / "eight_dual_plane.json")
    file = run.base / "eight_presentation/preview_all249_short.json"
    expected = read(file)
    run.group("eight_presentation/preview_all249_short")
    assert read(file) == expected
    paths(run)
    run.python("eight_presentation/certify_strict_rigidity_input")


def paths(run):
    params = read(run.base / "branch_parameters.json")["branches"]
    assert len(params) == 249

    def branch(i, folder):
        p = params[i]
        assert p["branch"] == i
        file = run.base / f"eight_direct_transport_branch{i}.json"
        old = read(file)
        file.unlink()
        cmd = [
            sys.executable,
            run.base / "eight_direct_transport.py",
            "--branch",
            str(i),
            "--bits",
            str(p["bits"]),
            "--rho-power",
            str(p["rho_power"]),
        ]
        log = folder / f"branch_{i:03}.log"
        with log.open("w") as stream:
            subprocess.run(cmd, cwd=run.work, stdout=stream, stderr=subprocess.STDOUT, check=True)
        new = read(file)
        assert new["verified"] and new["verified_tubes"] and new["verified_braid"]
        assert all(new[k] == old[k] for k in ("id", "exponent", "adjacent_pair", "braid")), i
        shutil.copyfile(file, log.with_suffix(".json"))

    run.paths(249, branch)


def parents(run):
    run.include("10C", "roots", "root_orbits")
    run.include("9B", "lattice", "global")


def interfaces(run):
    if run.stage:
        parents(run)
    gap = os.environ.get("GAP_EXECUTABLE", "gap")
    run.python("finite/replay_local_interfaces", "--gap", gap)
    for check in (
        "double_centralizers",
        "normal_flag_symmetries",
        "orth_pair_germ_normalizers",
        "fi22_link_simple_connectivity",
    ):
        run.group("finite/" + check)
    if run.full:
        run.python("finite/replay", "--gap", gap)


def section(run):
    parents(run)
    orthogonal_section(run)


def local_lattice(run):
    parents(run)
    lattice(run)


def fan(run):
    if run.stage:
        run.include("10C", "roots")
    run.python("verification/nodal_moduli_rank")
    run.python("verification/eight_ball_fan_local_check")
    run.python("verification/eight_ball_fan_scope_check")


STAGES = dict(
    lattice=local_lattice,
    section=section,
    lift=lift,
    fan=fan,
    interfaces=interfaces,
    paths=recalculate_paths,
)


def verify(run):
    local_lattice(run)
    run.python("finite/independent_check")
    run.python("finite/overlap_glue")
    orthogonal_section(run)
    interfaces(run)
    if run.full:
        fan(run)
        recalculate_paths(run)
    run.export("finite/independent_check.json", "finite_source.json")
    run.export("eight_presentation/homomorphism_rigidity.json", "overlap_rigidity.json")
    run.export("eight_presentation/strict_rigidity_input_certificate.json")
    run.export("finite/double_centralizers.json")
    run.export("lattice/local_phase_normalizer.json")
