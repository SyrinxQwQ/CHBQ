#!/usr/bin/env python3
"""Exact special-node mask, with the separate integral fold lemma.

The output has the same generator-major, base-swapped state order as the
34 by 59040 input groupoid. A byte one licenses comparison order one
modulo diagonal T4; it does not declare the full physical inertia trivial.
"""

from pathlib import Path
import json, time
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    start = time.time()
    src = np.load(HERE / "kondo_relative_actions.npz")
    root = json.loads((HERE / "kondo_grid_interface.json").read_text())
    prym = np.load(HERE / "prym6_full_source.npz")
    pj = json.loads((HERE / "prym6_full_source.json").read_text())
    J = src["relative_form"].astype(np.int64)
    v = src["vectors"].astype(np.int64)
    rr = np.array(root["all_34_native_vanishing_root_columns"], dtype=np.int64)
    delta = (rr[:, :, 0] + rr[:, :, 1]) % 3
    du = delta.T @ J % 3
    vu = v @ J % 3
    assert np.all(np.any(du, axis=1))
    mask = np.array(
        [np.all(vu == r, axis=1) | np.all(vu == 2 * r % 3, axis=1) for r in du], dtype=np.uint8
    )
    assert np.all(mask.sum(axis=1) == 18)
    assert np.all((src["permutations"] == np.arange(59040)) | (~mask.astype(bool)))
    oldbase = pj["base_original_relative_index"]
    swap = np.arange(59040)
    swap[0], swap[oldbase] = swap[oldbase], swap[0]
    mask = mask[:, swap]
    # Independent exact comparison with the actual geometric cochain model.
    mats = prym["matrices6_F4"]
    actions = prym["absolute_actions"]
    ids = prym["relative_to_absolute_groupoid"]
    identity = np.eye(6, dtype=np.uint8)
    mul = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
    report = []
    for j in range(34):
        A = mats[j]
        s = A[:, 0, 0]
        is_scalar = (s != 0) & np.all(A == mul[s[:, None, None], identity], axis=(1, 2))
        special = is_scalar & (actions[j] == np.arange(6560))
        assert int(special.sum()) == 2
        assert np.array_equal(mask[j].astype(bool), special[ids])
        report.append(
            {
                "node": j,
                "special_absolute_states": np.flatnonzero(special).tolist(),
                "special_groupoid_states": np.flatnonzero(mask[j]).tolist(),
                "count_relative": int(mask[j].sum()),
            }
        )
    fn = HERE / "kondo_special_mask.bin"
    fn.write_bytes(mask.tobytes())
    out = {
        "verified": True,
        "scope": "Actual special norm-three L3+2L1 section folds; comparison identity modulo diagonal T4. The full local physical value is a product of two selected normal inertias, not one.",
        "matrix_shape": list(mask.shape),
        "format": "uint8, generator-major, exactly the base-swapped 59040-state groupoid order",
        "special_edges": int(mask.sum()),
        "special_states_per_node": 18,
        "criterion": "(delta mod theta) and u have the same nonzero line in (K/theta K)/rad; equivalently delta^t J is plus or minus u^t J",
        "independent_actual_Prym_scalar_and_fixed_mask_agrees": True,
        "records": report,
        "seconds": time.time() - start,
    }
    (HERE / "kondo_special_mask.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS 612 actual special comparison edges: 18 full-relative states for each of 34 nodes.")
    print("PASS exactly the fixed scalar arrows of the independent full actual Prym6 table.")
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
