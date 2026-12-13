#!/usr/bin/env python3
"""Final literal matching of the 20 geometric wall relators used by GAP."""

from pathlib import Path
import json

P = Path(__file__).resolve().parent
L = json.loads((P / "determinantal_seventh_wall_local.json").read_text())
T = json.loads((P / "determinantal_seventh_wall_transport_joined.json").read_text())
W = json.loads((P / "determinantal_seventh_wall_preview.json").read_text())
S = json.loads((P / "determinantal_mu3_semidirect_candidate.json").read_text())
E = json.loads((P / "determinantal_seventh_wall_relators_candidate.json").read_text())
assert L["verified"] and not L["partial"] and L["all_20_candidate_relations_confirmed"]
assert (
    T["verified_transport"] and T["primary_full_stream_closed"] and T["accepted_segments"] == 2580
)
assert S["verified_mu3_geometry"] and not S["rho_is_killed"]


def red(*ps):
    a = []
    for p in ps:
        for x in p:
            if abs(x) <= 10:
                x = abs(x)
                if a and a[-1] == x:
                    a.pop()
                else:
                    a.append(x)
            else:
                assert abs(x) == 11
                if a and abs(a[-1]) == 11:
                    n = ((1 if a.pop() > 0 else -1) + (1 if x > 0 else -1)) % 3
                    if n:
                        a.append(11 if n == 1 else -11)
                else:
                    a.append(x)
    return tuple(a)


old = S["old_30_generators_in_new_11"]
extra = []
rows = []
for local, preview in zip(L["ten_walls"], W["wall_records"]):
    assert local["wall"] == preview["wall"]
    assert set(map(tuple, local["three_local_meridians"])) == set(
        map(tuple, preview["three_local_meridians"])
    )
    ms = [red(*(old[j - 1] for j in w)) for w in preview["three_local_meridians"]]
    rs = [red(ms[0], ms[1]), red(ms[1], ms[2])]
    extra.extend(map(list, rs))
    rows.append(
        {
            "wall": local["wall"],
            "three_meridians_in_11": list(map(list, ms)),
            "two_identification_relators_in_11": list(map(list, rs)),
            "old_30_meridian_lengths": list(map(len, preview["three_local_meridians"])),
            "new_11_relator_lengths": list(map(len, rs)),
        }
    )
assert extra == E["extra_relators_11"] and len(extra) == 20
out = {
    "verified": True,
    "rho_is_killed": False,
    "number_walls": 10,
    "number_extra_relators": 20,
    "all_candidate_relators_literally_equal_proved_relators": True,
    "wall_records": rows,
    "extra_relators_11": extra,
    "accepted_Q_transport_segments": 2580,
    "scope": "Only the 20 additional wall relators and the C3 basis change are asserted here; the 387 fiber relators have their own strict transport join.",
}
(P / "determinantal_seventh_wall_relators_certified.json").write_text(
    json.dumps(out, indent=2) + "\n"
)
print("PASS ALL20 GEOMETRIC RELATORS LITERALLY MATCH THE GAP INPUT", flush=True)
