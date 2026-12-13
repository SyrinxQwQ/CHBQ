#!/usr/bin/env python3
"""Exact common F3 marking from twelve actual HL seeds and node00.

No individual seed is assigned an independently chosen state or conjugator.
The intertwiner is solved simultaneously on the complete ten-dimensional
relative module, inside the actual origin-fixed old eleven-module.
"""

from pathlib import Path
import itertools, json, sys, time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "dm12"))
from hurwitz_trigonal_29524 import nullspace_mod3

started = time.time()


def inverse(A):
    n = len(A)
    T = np.concatenate([A % 3, np.eye(n, dtype=np.int16)], axis=1)
    for j in range(n):
        rows = np.flatnonzero(T[j:, j])
        assert len(rows)
        k = j + int(rows[0])
        T[[j, k]] = T[[k, j]]
        T[j] = T[j] * T[j, j] % 3
        c = T[:, j].copy()
        c[j] = 0
        T = (T - c[:, None] * T[j][None, :]) % 3
    assert np.array_equal(T[:, :n], np.eye(n, dtype=np.int16))
    return T[:, n:]


def left_inverse(A):
    # A has independent columns; choose independent rows by elimination.
    T = A.T.copy() % 3
    k = 0
    piv = []
    for j in range(T.shape[1]):
        rows = np.flatnonzero(T[k:, j])
        if not len(rows):
            continue
        u = k + int(rows[0])
        T[[k, u]] = T[[u, k]]
        T[k] = T[k] * T[k, j] % 3
        c = T[:, j].copy()
        c[k] = 0
        T = (T - c[:, None] * T[k][None, :]) % 3
        piv.append(j)
        k += 1
        if k == T.shape[0]:
            break
    assert k == A.shape[1]
    L = np.zeros((k, A.shape[0]), dtype=np.int16)
    L[:, piv] = inverse(A[piv, :])
    assert np.array_equal(L @ A % 3, np.eye(k, dtype=np.int16))
    return L


def evaluate(nodes, G):
    I = np.eye(11, dtype=np.int16)
    positive = G @ G % 3
    M = np.empty((len(nodes), 11, 11), dtype=np.int16)
    Mi = M.copy()
    M[0] = Mi[0] = I
    M[1:17] = positive
    Mi[1:17] = G
    for i, row in enumerate(nodes[17:], 17):
        A = I.copy()
        B = I.copy()
        for k in row["factors"]:
            a = (M if k >= 0 else Mi)[abs(k)]
            b = (Mi if k >= 0 else M)[abs(k)]
            A = a @ A % 3
            B = B @ b % 3
        M[i] = A
        Mi[i] = B
    return M


src = np.load(HERE / "hl_first_old_relative.npz")
G = src["generators"] % 3
Jold = src["form"] % 3
states = src["states"]
first = json.loads((HERE / "hl_first_marked_interface.json").read_text())
T = np.array(first["origin_positive_raw_matrix"], dtype=np.int16)
B = np.array(first["origin_fixed_hyperplane_basis_rows"], dtype=np.int16).T
L = left_inverse(B)
Jfixed = B.T @ Jold @ B % 3
seed = json.loads((HERE / "hl_twelve_seed_dictionary.json").read_text())
native = json.loads((HERE / "kondo_relative_actions.json").read_text())
Jnative = np.array(native["relative_alternating_form"], dtype=np.int16)
M = evaluate(seed["SLP_nodes"], G)
ids = [r["pencil_node_index"] for r in seed["seed_generators"]] + [0]
old = [M[r["HL_SLP_root"]] for r in seed["seed_generators"]] + [
    np.array(first["node00_positive_raw_matrix"], dtype=np.int16)
]
nat = [
    np.array(native["node_actions"][i]["relative_mod_theta_matrix"], dtype=np.int16) for i in ids
]
restricted = []
for A in old:
    assert np.array_equal(A @ T % 3, T @ A % 3)
    Ar = L @ A @ B % 3
    assert np.array_equal(B @ Ar % 3, A @ B % 3)
    restricted.append(Ar)
I = np.eye(10, dtype=np.int16)
equations = np.concatenate([(np.kron(A, I) - np.kron(I, N.T)) % 3 for A, N in zip(restricted, nat)])
space, rank = nullspace_mod3(equations)
seedspace, seedrank = nullspace_mod3(equations[:1200])
print("DIRECT intertwiner dimensions seeds", len(seedspace), "plusnode00", len(space), flush=True)
report = {
    "verified_linear_algebra": True,
    "actual_source_seed_indices": ids,
    "old_origin_fixed_hyperplane_basis_columns": B.tolist(),
    "old_restricted_form": Jfixed.tolist(),
    "native_form": Jnative.tolist(),
    "seed_only_intertwiner_dimension": len(seedspace),
    "seed_plus_node00_intertwiner_dimension": len(space),
    "direct_intertwiner_basis_10x10": space.reshape((-1, 10, 10)).tolist(),
    "source_scope": "All old matrices come from actual HL source words; native matrices come from the actual twelve-point pencil transport. "
    "An intertwiner certified on these13 arrows is not, by linear algebra alone, a proof of equality on all34 arrows.",
    "physical_ruling_scope": "The radical maps are supplied in the stored computational bases. They are not silently renamed as the two geometric ruling classes.",
}

if len(space) <= 8:
    choices = []
    native_orbit = np.load(HERE / "kondo_relative_actions.npz")
    ordinary = np.load(HERE / "hl_first_marked_interface.npz")["old_raw_ordinary_indices"]
    all_state_maps = []
    for coeff in itertools.product(range(3), repeat=len(space)):
        if not any(coeff):
            continue
        Y = np.einsum("i,ijk->jk", np.array(coeff, dtype=np.int16), space.reshape((-1, 10, 10))) % 3
        if nullspace_mod3(Y)[1] != 10:
            continue
        X = B @ Y % 3
        pull = X.T @ Jold @ X % 3
        scales = [a for a in [1, 2] if np.array_equal(pull, a * Jnative % 3)]
        if not scales:
            continue
        assert all(np.array_equal(A @ X % 3, X @ N % 3) for A, N in zip(old, nat))
        eta = np.array(
            json.loads((HERE / "kondo_spherical_relation.json").read_text())[
                "chosen_nonradical_eta"
            ],
            dtype=np.int16,
        )
        nrad = np.array(native["radical_basis"], dtype=np.int16)
        orad = np.array(first["ambient_radical_basis"], dtype=np.int16)
        radmap = left_inverse(orad.T) @ X @ nrad.T % 3
        assert np.array_equal(orad.T @ radmap % 3, X @ nrad.T % 3)
        powers = 3 ** np.arange(11, dtype=np.int64)
        lookup = {int(v @ powers): i for i, v in enumerate(states)}
        lifts = []
        for a, b in itertools.product(range(3), repeat=2):
            v = (eta + a * nrad[0] + b * nrad[1]) % 3
            w = X @ v % 3
            lifts.append(
                {
                    "relative_radical_coefficients": [a, b],
                    "old_raw_mark": int(lookup[int(w @ powers)]),
                    "old_vector": w.tolist(),
                }
            )
        choices.append(
            {
                "solution_coefficients": list(coeff),
                "form_scale": scales[0],
                "native_to_old_11x10_matrix": X.tolist(),
                "native_radical_to_old_radical_coordinates": radmap.tolist(),
                "native_eta_old_raw_mark": lifts[0]["old_raw_mark"],
                "all_nine_relative_lifts": lifts,
            }
        )
        mapped = native_orbit["vectors"] @ X.T % 3
        lookup_array = np.full(3**11, -1, dtype=np.int32)
        lookup_array[states @ powers] = np.arange(len(states), dtype=np.int32)
        state_map = lookup_array[mapped @ powers]
        assert np.array_equal(np.sort(state_map), ordinary)
        for node, A in zip(ids, old):
            lhs = lookup_array[(mapped @ A.T % 3) @ powers]
            assert np.array_equal(lhs, state_map[native_orbit["permutations"][node]])
        all_state_maps.append(state_map)
        choices[-1]["full_59040_state_bijection_verified"] = True
        choices[-1]["full_state_bijection_equivariant_on_actual_13_arrows"] = True
    report["invertible_form_similitude_choices"] = choices
    print(
        "INVERTIBLE FORM CHOICES",
        len(choices),
        [(c["form_scale"], c["native_eta_old_raw_mark"]) for c in choices],
        flush=True,
    )
else:
    report["invertible_choices_not_enumerated"] = True

if report.get("invertible_form_similitude_choices"):
    radglobal, rankglobal = nullspace_mod3(Jold)
    assert len(radglobal) == 1
    ambient = radglobal[0]
    D = (T - np.eye(11, dtype=np.int16)) % 3
    delta = next(D[:, j].copy() for j in range(11) if np.any(D[:, j]))
    delta = delta * delta[np.flatnonzero(delta)[0]] % 3
    physical = np.stack([ambient, delta], axis=1)
    assert nullspace_mod3(physical)[1] == 2
    native_rad = np.array(native["radical_basis"], dtype=np.int16)
    GH = np.array(native["native_Gram"], dtype=np.int64)
    isotropic = []
    for a, b in [(1, 0), (0, 1), (1, 1), (1, 2)]:
        r = (a * native_rad[0] + b * native_rad[1]) % 3
        norm = np.einsum("i,ijk,j->k", r, GH, r)
        assert norm[1] == 0 and norm[0] % 3 == 0
        if int(norm[0] // 3) % 3 == 0:
            isotropic.append([a, b])
    assert len(isotropic) == 2
    report["old_ambient_radical_generator"] = ambient.tolist()
    report["old_origin_vanishing_radical_generator"] = delta.tolist()
    report["native_discriminant_isotropic_radical_lines"] = isotropic
    for choice in report["invertible_form_similitude_choices"]:
        X = np.array(choice["native_to_old_11x10_matrix"], dtype=np.int16)
        coordinates = left_inverse(physical) @ X @ native_rad.T % 3
        choice["native_radical_coordinates_in_ambient_origin_basis"] = coordinates.tolist()
        choice["native_isotropic_lines_in_ambient_origin_basis"] = [
            (coordinates @ np.array(v, dtype=np.int16) % 3).tolist() for v in isotropic
        ]

if not report.get("invertible_form_similitude_choices"):
    alt = np.concatenate(
        [(np.kron(A, I) - np.kron(I, (N @ N % 3).T)) % 3 for A, N in zip(restricted, nat)]
    )
    ss, rr = nullspace_mod3(alt)
    report["inverse_native_diagnostic_intertwiner_dimension"] = len(ss)
    report["inverse_native_diagnostic_basis"] = ss.reshape((-1, 10, 10)).tolist()
    print("INVERSE NATIVE diagnostic dimension", len(ss), flush=True)

report["seconds"] = time.time() - started
(HERE / "hl_twelve_linear_interface.json").write_text(json.dumps(report, indent=2) + "\n")
np.savez_compressed(
    HERE / "hl_twelve_linear_interface.npz",
    seed_indices=np.array(ids, dtype=np.int16),
    old_matrices=np.array(old),
    old_restricted_matrices=np.array(restricted),
    native_matrices=np.array(nat),
    direct_intertwiner_basis=space.reshape((-1, 10, 10)),
    native_state_to_old_raw=np.array(all_state_maps, dtype=np.int32),
)
print("PASS exact simultaneous interface audit", report["seconds"], flush=True)
