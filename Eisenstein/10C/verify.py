"""Theorem 10C. Relative monodromy, long mirrors and the central extension."""

import json
from checks import read

SEEDS = "chart/seed12_matching"
MARKS = "chart/marked_kernel/relative_full_base27050_special.bin"
WORDS = "chart/weighted_replay/complete"


def root_enumerations(run):
    """Compare the actual root coordinates and incidences of all 20 enumerations."""
    run.compile("roots/central_word_fan_enum")
    counts = []
    for shape in ("triangles", "orthopairs"):
        script = "roots/normal_center_hl_" + shape
        file = run.base / (script + ".json")
        expected = read(file)["types"]
        run.python("roots/fermat_mirrors", shape, name=shape)
        actual = read(file)["types"]
        for old, new in zip(expected, actual, strict=True):
            for a, b in zip(old["enumerations"], new["enumerations"], strict=True):
                # The first two search statistics count internal nodes and leaves.
                assert a.pop("statistics")[2] == b.pop("statistics")[2] == 6 * b["root_count"]
                assert a == b, (shape, new["type"], b["norm"])
                counts.append((shape, new["type"], b["norm"], b["root_count"]))
                (file.parent / b["vector_file"]).unlink()
            assert old == new
    assert len(counts) == 20
    (run.out / "root_counts.json").write_text(json.dumps(counts, indent=2) + "\n")


def geometry(run):
    py = run.python
    py(f"{SEEDS}/audit_full_tensor_completion")
    py(f"{SEEDS}/final_tensor_logic_audit")
    for check in (
        "ordered_tube_local_interface",
        "normal_geometry_normal_gerbe_lattice",
        "normal_geometry_all18_verify",
    ):
        py("relations/" + check)
    py("roots/ordered_tube_sign_deck")
    py("roots/ordered_tube_sign_transport")
    py("finite/y332_commutant_certificate")
    py("relations/ordered_tube_sign_extension")
    py("roots/normal_center_axis_calibration")
    py("roots/normal_geometry_common_gauge")
    py("roots/normal_center_triangle_geometry_audit", "--refined-gauge")
    py("roots/normal_center_local_power_full")
    py("roots/normal_center_family_join_audit")
    py(f"{SEEDS}/joint_central_geometry_check")
    run.export("roots/normal_center_family_join_audit.json")
    run.export("relations/normal_geometry_all18_independent_audit.json")


def linkings(run):
    run.compile("roots/central_word_fan_enum")
    run.python("relations/replay_global_linkings", "--output", run.out / "global_geometry")


def cocycles(run):
    run.python("roots/normal_center_pair_full", "--refined-gauge")
    run.python("roots/normal_center_triangle_cocycle", "--all-source", "--refined-gauge")


def presentation(run):
    run.compile("check_marked_coset_v2")
    run.python(f"{SEEDS}/check_generation_without_special")
    run.python("relations/normal_geometry_p0_independent_audit")
    run.python(f"{SEEDS}/prepare_full_geometric_cochain")
    exe = run.compile("replay_marked_geometric_central")
    d = run.base / SEEDS
    run.command(
        "marked_relations",
        exe,
        run.base / MARKS,
        d / "full_geometric_replay",
        d / "full_geometric_cochain.bin",
        run.base / WORDS,
    )
    run.python(f"{SEEDS}/check_full_geometric_replay_v4")
    run.export(f"{SEEDS}/full_geometric_replay_v4_independent_check.json")


def finite_model(run):
    run.compile("finite/binary_matrices", "-shared", "-fPIC", output="finite/binary_matrices.so")
    if run.full:
        run.python("roots/cubic_marking_index")
        run.python("relations/k33_prym_phase")
    for name in (
        "e6_finite_model",
        "search_y333",
        "certify_y333_extensions",
        "certify_k4_fourteen",
        "search_full_matrix_slice",
        "certify_full_matrix_orbits",
        "verify_nine_tuple_form",
        "extend_full_matrix_fourteen",
        "verify_saved_atlas_slps",
    ):
        run.python("finite/" + name)
    if run.full:
        for name in (
            "binary_matrix_arithmetic",
            "lift_fourteen_cover",
            "construct_1702_from_exterior",
            "analyze_cover_glue",
            "certify_nine_ball_subgroup",
            "compact_levi_central_cover",
            "compact_nine_ball_subgroup",
            "intertwine_1702_exterior",
        ):
            run.python("finite/" + name)
    run.export("finite/full_matrix_orbit_certificate.json")


def central_extension(run):
    """Evaluate the straight-line program, then all 264 relations at each marking."""
    run.python(f"{SEEDS}/prepare_exterior_cover_seeds")
    d = run.base / SEEDS
    words = run.base / WORDS
    seeds = d / "exterior_cover_seeds.bin"
    slp = d / "exterior_full_slp"
    records = slp.with_suffix(".records.bin")
    flags = ("-march=native", "-DQ10_OPTIMIZED_EXTERIOR", "-DQ10_SCALAR_APPLY")
    exe = run.compile(f"{SEEDS}/evaluate_exterior_full_slp", *flags)
    run.command(
        "evaluate_words",
        exe,
        words,
        seeds,
        d / "full_geometric_replay.event_values.bin",
        slp,
        run.base / MARKS,
    )
    slp.with_suffix(".V.bin").unlink(missing_ok=True)
    compact = slp.with_suffix(".compact")
    exe = run.compile(f"{SEEDS}/build_compact_records", "-fopenmp")
    run.command("compact_records", exe, records, seeds, compact, run.jobs)
    masked = slp.with_suffix(".masked.bin")
    index = masked.with_suffix(".bin.index")
    masked.unlink(missing_ok=True)
    index.unlink(missing_ok=True)
    exe = run.compile(f"{SEEDS}/build_masked_compact")
    selection = run.out / "selection.json"
    cache = slp.with_suffix(".compact.bin")
    offsets = slp.with_suffix(".compact.index.bin")
    run.command(
        "select_records",
        exe,
        records,
        cache,
        offsets,
        slp.with_suffix(".node_to_record.bin"),
        words.with_suffix(".weighted_edges"),
        words.with_suffix(".representatives"),
        masked,
        selection,
    )
    assert read(selection)["verified"]
    cache.unlink()
    offsets.unlink()
    run.python(
        f"{SEEDS}/run_full_tensor_central",
        "--workers",
        run.jobs,
        "--compact",
        masked,
        "--compact-index",
        index,
    )
    run.export(f"{SEEDS}/exterior_full_slp.json", "slp_evaluation.json")


def tensor(run):
    central_extension(run)
    cells_report(run)


def cells_report(run):
    cells = f"{SEEDS}/full_tensor_central_complete_certificate.json"
    c = read(run.base / cells)
    assert c["verified"] and c["total_instances_checked"] == 264 * 177144
    assert c["finite_geometric_mismatches"] == 0
    assert c["normal_code_histogram"] == [44314848, 817056, 817056, 817056]
    run.export(cells, "central_cells.json")


STAGES = dict(
    roots=root_enumerations,
    linkings=linkings,
    cocycles=cocycles,
    geometry=geometry,
    presentation=presentation,
    finite=finite_model,
    tensor=tensor,
)


STAGE_INPUTS = {
    "roots": (
        "roots",
        "root_orbits",
        "q10_eisenstein_sections.py",
        "chart/relative11_model.npz",
        "relations/marked_kernel_fermat.json",
    ),
}


def verify(run):
    if run.full:
        root_enumerations(run)
        linkings(run)
        cocycles(run)
    geometry(run)
    presentation(run)
    finite_model(run)
    if run.full:
        central_extension(run)
    cells_report(run)
