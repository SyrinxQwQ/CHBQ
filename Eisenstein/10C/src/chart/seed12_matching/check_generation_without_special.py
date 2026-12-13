#!/usr/bin/env python3
"""Replay the original coset proof after omitting all special-loop fillings.

The supplied proof happens never to apply a length-one relation.  Reusing
its original fresh definitions and relator applications therefore gives
an independent stronger generation certificate.  No new enumeration is
performed and no input file is modified.
"""

from pathlib import Path
import json, os, struct, subprocess, tempfile, time
from collections import Counter

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parents[1]
INPUT = ROOT.parent / "marked_kernel/relative_full_base27050_special.bin"
CERT = Path(str(INPUT) + ".tc_certificate")
started = time.monotonic()
data = CERT.read_bytes()
offset = 12
records = 0
lengths = Counter()
while offset < len(data):
    (kind,) = struct.unpack_from("<i", data, offset)
    offset += 4
    records += 1
    if kind == 0:
        offset += 12
    elif kind == 1:
        source, length = struct.unpack_from("<2i", data, offset)
        offset += 8
        lengths[length] += 1
        offset += 4 * length
    elif kind == 2:
        offset += 8
        break
    else:
        raise AssertionError(kind)
assert offset == len(data) and lengths[1] == 0
print(
    "Independent certificate parse:",
    records,
    "records; relation-length histogram",
    dict(sorted(lengths.items())),
    flush=True,
)
with tempfile.TemporaryDirectory(prefix="nospecial-replay-", dir=ROOT) as folder:
    alias = Path(folder) / "input.bin"
    os.link(INPUT, alias)
    os.link(CERT, Path(str(alias) + ".tc_certificate"))
    assert not Path(str(alias) + ".special").exists()
    run = subprocess.run(
        [str(RESEARCH / "check_marked_coset_v2"), str(alias)],
        check=True,
        text=True,
        capture_output=True,
    )
    print(run.stdout, end="", flush=True)
    checked = json.loads(run.stdout)
assert checked["verified"] and checked["index"] == 1
result = dict(
    passed=True,
    special_sidecar_omitted=True,
    order_one_relator_applications=0,
    original_relation_length_histogram=dict(sorted(lengths.items())),
    independent_checker=checked,
    seconds=time.monotonic() - started,
    scope="Generation of the full marked-chart isotropy group by the12 fixed seeds, before killing special loops. This does not remove additional all-trace long mirrors.",
)
(ROOT / "generation_without_special.json").write_text(json.dumps(result, indent=2) + "\n")
print("PASS without any special-loop filling; seconds", result["seconds"], flush=True)
