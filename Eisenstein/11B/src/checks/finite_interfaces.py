from pathlib import Path
import json

root = Path(__file__).resolve().parents[2]
x = json.loads((root / "eleven_b/group/parent_interfaces.json").read_text())
assert x["normalizer"]["index"] == 28160
assert x["normalizer"]["normalizer_equals_Ku"] is True
assert len(x["cases"]) == 8
assert all(r["double_centralizer_equals_normals"] is True for r in x["cases"])
y = json.loads((root / "eleven_b/group/K_generators_check.json").read_text())
assert y["equality"] is True and y["generated_order"] == 9170703360
print("PASS all independently recomputed GAP parent interfaces and mixed-source generators")
