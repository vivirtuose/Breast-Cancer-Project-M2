"""Patient-level intervals for the off-centre probe. Usage: python step7_probe_intervals.py <MLB directory>.

Reads probe_all_methods.json (step4_forests.py) and writes probe_intervals.json. Same rules as
docs/PROTOCOLE.md: 2 000 patient draws with replacement, seed 0, paired differences.
"""
import csv, json, sys
from pathlib import Path

import numpy as np

full = Path(sys.argv[1]) / "full_run"
out = full / "analyse/resultats"
probe = json.loads((out / "probe_all_methods.json").read_text(encoding="utf-8"))
with (full / "imagettes/index.csv").open(encoding="utf-8-sig") as handle:
    patient_of = {r["patch_id"]: r["patient_id"] for r in csv.DictReader(handle)}

ids = sorted(probe["0.0"])
assert all(sorted(values) == ids for values in probe.values())
patients = sorted({patient_of[i] for i in ids})
position = np.array([patients.index(patient_of[i]) for i in ids])
draws = np.random.default_rng(0).integers(0, len(patients), (2000, len(patients)))
drawn = np.bincount(position, minlength=len(patients))[draws].sum(axis=1)


def interval(values):
    replicates = np.bincount(position, weights=values, minlength=len(patients))[draws].sum(axis=1) / drawn
    low, high = np.percentile(replicates, [2.5, 97.5])
    return {"estimate": round(float(values.mean()), 4), "ci_low": round(float(low), 4), "ci_high": round(float(high), 4)}


def dice(shift, method):
    return np.array([probe[shift][i][method] for i in ids])


METHODS = ("unet", "forest_b", "disc", "forest_a")
PAIRS = (("unet", "forest_b"), ("unet", "disc"), ("unet", "forest_a"), ("forest_b", "forest_a"))
result = {
    "n_lesions": len(ids), "n_patients": len(patients), "n_boot": 2000, "seed": 0,
    "lesions_less_than_99_percent_visible_at_0.2": sum(v["kept"] < 0.99 for v in probe["0.2"].values()),
    "change_from_0_to_0.2": {m: interval(dice("0.2", m) - dice("0.0", m)) for m in METHODS},
    "differences": {s: {f"{a} - {b}": interval(dice(s, a) - dice(s, b)) for a, b in PAIRS} for s in probe},
}
(out / "probe_intervals.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result))
