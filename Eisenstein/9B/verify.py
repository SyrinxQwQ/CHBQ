"""Theorem 9B. The determinantal chart, fixed-fibre braids and Fi22."""

import json
import shutil
import subprocess

from checks import read


def parent(run):
    run.include("10C", "finite", "roots", "root_orbits", "q10_eisenstein_sections.py")
    parent = run.work / "ten_c"
    run.compile(
        parent / "finite/binary_matrices",
        "-shared",
        "-fPIC",
        output=parent / "finite/binary_matrices.so",
    )


def seed_nooses(run):
    parent(run)
    for name in (
        "nine_ball_completion_interface",
        "nine_ball_fan_support",
        "nine_ball_seed_recovery",
        "geometric_input_chain_audit",
    ):
        run.python("lattice/" + name)


def chart(run):
    for name in (
        "gp_hexad_independent_check",
        "seventh_wall_preview_path_audit",
        "base_linear_walls_certificate",
        "base_nonisolated_gate",
        "chordal_old_new_local",
        "chordal_residual_factorization",
        "conormal_and_hodge_certificate",
        "determinantal_chart_certificate",
        "four_a2_marked_winding",
        "ordinary_mirror_orbit_certificate",
        "segre_hexad_component_audit",
    ):
        run.python("geometry/" + name)
    for name in (
        "base_hessians",
        "base_quartic_topology",
        "chordal_boundary",
        "chordal_complete_singular_scheme",
        "four_a2_local_group",
        "fi22_full_fit_certificate",
    ):
        run.python("global/" + name)


def presentation(run):
    folder = run.base / "presentation"
    exe = run.compile(
        "presentation/determinantal_common_base_order",
        "-lquadmath",
        output="presentation/common_base_order",
    )
    log = run.command(
        "common_base_order",
        exe,
        folder / "determinantal_braid_input.txt",
        folder / "determinantal_common_base_order.json",
    )
    shutil.copyfile(log, folder / "determinantal_common_base_order.out")
    run.python("presentation/verify_fiber_path_certificates")
    for name in (
        "determinantal_projection_rootbox_verify",
        "determinantal_braid_star_audit",
        "determinantal_polar_properness",
        "determinantal_base_line_gate",
        "determinantal_cusp_singularity_type",
        "determinantal_node_singularity_type",
        "determinantal_mu3_star_certified",
        "certify_seventh_wall_relators",
        "six_node_chart_pencil",
    ):
        run.python("presentation/" + name)
    run.python("presentation/certify_global_presentation_input", "--partial")
    source = read(folder / "determinantal_global_input_certified_partial.json")
    # Preserve the relator order of the marked Tietze reduction.
    relations = source["relators"] + [[i, i] for i in range(1, 11)]
    (run.base / "global/relation383_relations.g").write_text(
        "integerrels:=" + json.dumps(relations) + ";;\n"
    )
    for name in (
        "relation383_keep",
        "relation383_centralizer_tc",
        "relation383_centralizer_independent_tc",
    ):
        log = run.group("global/" + name)
        shutil.copyfile(log, run.base / "global" / (name + ".out"))
    run.python("global/relation383_independent_check")
    if run.full:
        run.group("global/relation383_finite_order", "index 3510")


def transport(run):
    run.python("presentation/determinantal_dual_projection_crt")
    paths(run)
    radial(run)
    walls(run)
    run.python("global/relation383_independent_check")


def paths(run):
    folder = run.base / "presentation"
    source = folder / "determinantal_braid_input.txt"
    executables = [
        run.compile("presentation/determinantal_braid_transport_" + name, "-lquadmath")
        for name in ("extended", "strict")
    ]
    table = read(folder / "determinantal_completed_braids_strict_partial.json")
    expected = {b["id"]: b for b in table["branches"]}
    assert sorted(expected) == list(range(383))

    def branch(i, out):
        file = out / f"branch_{i:03}.json"
        for exe in executables:
            file.unlink(missing_ok=True)
            with file.with_suffix(".log").open("w") as stream:
                rc = subprocess.run(
                    [exe, source, file, str(i), str(i + 1)],
                    cwd=run.work,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                ).returncode
            if rc:
                continue
            data = read(file)
            (row,) = data["branches"]
            if (
                data["verified"]
                and not data["preview_only"]
                and all(
                    row[k] == expected[i][k] for k in ("id", "exponent", "adjacent_pair", "braid")
                )
            ):
                return
        raise RuntimeError(f"Could not certify branch {i}. See {file.with_suffix('.log')}")

    run.paths(383, branch)


def radial(run):
    folder = run.base / "presentation"
    source = folder / "determinantal_braid_input.txt"
    exe = run.compile("presentation/determinantal_mu3_certified", "-lquadmath")
    run.command("radialization", exe, source, run.out / "radialization.json")
    new = read(run.out / "radialization.json")
    old = read(folder / "determinantal_mu3_radialization_certified.json")
    assert (
        new["verified_radialization"] and new["radialization_braid"] == old["radialization_braid"]
    )


def walls(run):
    folder = run.base / "presentation"
    exe = run.compile("presentation/determinantal_seventh_wall_certified", "-lquadmath")
    source = folder / "determinantal_seventh_wall_input.txt"
    old = read(folder / "determinantal_seventh_wall_transport_joined.json")["walls"]
    assert len(old) == 10

    def wall(i, out):
        file = out / f"wall_{i}.json"
        with file.with_suffix(".log").open("w") as stream:
            subprocess.run(
                [exe, source, file, str(i), str(i + 1)],
                cwd=run.work,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        new = read(file)
        assert new["verified_transport"] and new["walls"] == [old[i]], i

    run.paths(10, wall, "walls")


def chart_only(run):
    parent(run)
    chart(run)


def presentation_only(run):
    parent(run)
    presentation(run)


STAGES = dict(
    nooses=seed_nooses,
    chart=chart_only,
    presentation=presentation_only,
    paths=paths,
    radial=radial,
    walls=walls,
)


def verify(run):
    seed_nooses(run)
    chart(run)
    presentation(run)
    if run.full:
        transport(run)
    run.export("global/relation383_independent_check.json", "finite_source.json")
    run.export(
        "presentation/determinantal_global_input_chain_partial.json", "source_relations.json"
    )
    run.export("lattice/nine_ball_seed_recovery.json", "nooses.json")
