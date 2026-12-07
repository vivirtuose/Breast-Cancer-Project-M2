"""Forests versus disc and U-Net on the full run: sub-groups, off-centre probe, overlays.

Usage: python step4_forests.py <MLB directory>. Only train and validation patches are read.
The saved final forests are checked against the saved scores before they are used.
"""
import csv, json, sys
from pathlib import Path

import cv2
import joblib
import numpy as np

mlb = Path(sys.argv[1])
sys.path.insert(0, str(mlb))
import classical_baselines  # noqa: F401  (must come first: locates the repository)
from cbis_ddsm.data.manifest import read_manifest_csv
from cbis_ddsm.data.patches import PatchWindow, extract
from cbis_ddsm.data.targets import fuse_masks, group_images, select_masses
from cbis_ddsm.evaluation.metrics import dice_score
from classical_baselines.bootstrap import compare, read_metrics
from classical_baselines.common import load_image, load_mask, load_partitions
from classical_baselines.disc import disc_mask
from classical_baselines.features import pixel_features
from classical_baselines.forest import predict_probability

full = mlb / "full_run"
patches, results, analysis = full / "imagettes", full / "resultats", full / "analyse"
NAMES = ("disc", "forest_a", "forest_b", "unet")
metrics = {n: read_metrics(results / n / "predictions/val_metrics.csv") for n in NAMES}
train, val = load_partitions(patches)
by_id = {r.patch_id: r for r in val}
configs = {n: json.loads((results / n / "config.json").read_text(encoding="utf-8")) for n in NAMES[:3]}


def table(title, ids, pairs):
    subset = {n: {i: metrics[n][i] for i in ids} for n in NAMES}
    scores, differences = compare(subset)
    cells = [f"{s['method']}={s['estimate']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}]"
             for s in scores if s["metric"] == "mean_dice_lesion"]
    print(f"{title} (n={len(ids)})\n   " + "  ".join(cells))
    for row in differences:
        if row["metric"] == "mean_dice_lesion" and row["difference"] in pairs:
            print(f"   {row['difference']}: {row['estimate']:+.3f} [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]")


print("== lesion Dice by area quartile (descriptive)")
lesions = [r for r in val if r.kind == "lesion"]
fraction = {r.patch_id: r.lesion_pixels / r.out_size ** 2 for r in lesions}
edges = np.quantile(list(fraction.values()), [0, .25, .5, .75, 1])
PAIRS = ("unet - forest_b", "forest_b - disc", "forest_b - forest_a")
for q in range(4):
    ids = [i for i, f in fraction.items() if edges[q] <= f and (f < edges[q + 1] or q == 3)]
    table(f"area Q{q + 1} ({edges[q]:.3f}-{edges[q + 1]:.3f})", ids, PAIRS)

print("\n== lesion Dice by pathology (descriptive)")
manifest = read_manifest_csv(mlb / "Breast Cancer/data/interim/manifest.csv", mlb / "Breast Cancer/data/raw")
masses = select_masses(manifest)
pathology = {(m.patient_id, m.laterality, m.view, m.abnormality_id): m.pathology for m in masses}
for label in ("MALIGNANT", "BENIGN"):
    ids = []
    for r in lesions:
        laterality, view = r.patch_id[len(r.patient_id) + 1:].split("_")[:2]
        if pathology[(r.patient_id, laterality, view, r.abnormality_id)].startswith(label):
            ids.append(r.patch_id)
    table(label, ids, PAIRS)

print("\n== distributions")
for n in NAMES:
    dice = np.array([float(metrics[n][r.patch_id]["dice"]) for r in lesions])
    area = np.array([int(m["predicted_pixels"]) for m in metrics[n].values() if m["kind"] == "background"]) / 512 ** 2
    print(f"{n:9s} lesion: median={np.median(dice):.3f} zero={(dice == 0).sum()} <0.5={(dice < .5).sum()} >=0.8={(dice >= .8).sum()}"
          f" | background: any={np.mean(area > 0):.3f} >1%={np.mean(area > .01):.3f} >5%={np.mean(area > .05):.3f}"
          f" median area={np.median(area):.2%} mean area={np.mean(area):.2%}")
u = np.array([float(metrics["unet"][r.patch_id]["dice"]) for r in lesions])
for n in NAMES[:3]:
    other = np.array([float(metrics[n][r.patch_id]["dice"]) for r in lesions])
    print(f"U-Net better than {n} on {(u > other).sum()}/{len(u)} lesions")

print("\n== load the final forests saved by run_forest_resumable.py", flush=True)
assert configs["forest_a"]["forest"] == configs["forest_b"]["forest"]
caches = list((analysis / "cache_forets").iterdir())
assert len(caches) == 1, f"expected one cache directory, found {caches}"
forests = {n: joblib.load(caches[0] / f"final_{n}.joblib") for n in ("forest_a", "forest_b")}
radius = configs["disc"]["radius"]


def predict(image):
    features = pixel_features(image)
    out = {"disc": disc_mask(image.shape, radius)}
    for n, forest in forests.items():
        out[n] = predict_probability(forest, features, n, image.shape) >= configs[n]["threshold"]
    return out


order = sorted(lesions, key=lambda r: (float(metrics["unet"][r.patch_id]["dice"]), r.patch_id))
quantile_ids = [order[round(q * (len(order) - 1))].patch_id for q in (0.02, 0.10, 0.25, 0.50, 0.75, 0.90)]
failure_ids = [r.patch_id for r in order[:3]]
background = sorted((m for m in metrics["unet"].values() if m["kind"] == "background" and int(m["predicted_pixels"]) > 0),
                    key=lambda m: -int(m["predicted_pixels"]))
background_ids = [background[round(q * (len(background) - 1))]["patch_id"] for q in (0, 0.25, 0.50)]
with np.load(analysis / "resultats/pred_best.npz", allow_pickle=False) as packed:
    unet_masks = {str(i): np.unpackbits(m)[:512 * 512].reshape(512, 512).astype(bool) for i, m in zip(packed["ids"], packed["masks"])}

shown = {}
mismatch = 0
for pid in quantile_ids + failure_ids + background_ids:
    record = by_id[pid]
    shown[pid] = predict(load_image(patches, record)) | {"unet": unet_masks[pid]}
    for n, prediction in shown[pid].items():
        dice = dice_score(prediction, load_mask(patches, record))
        saved = metrics[n][pid]
        mismatch += f"{dice:.6f}" != saved["dice"] or int(prediction.sum()) != int(saved["predicted_pixels"])
print(f"mismatches with the saved scores: {mismatch} over {4 * len(shown)} masks", flush=True)
assert mismatch == 0, "the saved forests do not reproduce the saved results"

print("\n== overlays")


def row(pid):
    record = by_id[pid]
    image, mask = load_image(patches, record), load_mask(patches, record)
    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    tiles = [gray]
    for n in NAMES:
        tile = gray.copy()
        for m, color in ((mask, (0, 220, 0)), (shown[pid][n], (0, 0, 255))):
            contours = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(tile, contours, -1, color, 2)
        tiles.append(tile)
    labels = [pid] + [
        f"{n} dice={float(metrics[n][pid]['dice']):.3f}" if record.kind == "lesion"
        else f"{n} area={int(metrics[n][pid]['predicted_pixels']) / 512 ** 2:.1%}" for n in NAMES]
    out = []
    for tile, label in zip(tiles, labels):
        band = np.zeros((26, 320, 3), np.uint8)
        cv2.putText(band, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(np.vstack([band, cv2.resize(tile, (320, 320), interpolation=cv2.INTER_AREA)]))
    return np.hstack(out)


for name, ids in (("4_comparaison_lesions.png", quantile_ids), ("5_comparaison_echecs_et_fonds.png", failure_ids + background_ids)):
    ok, encoded = cv2.imencode(".png", np.vstack([row(pid) for pid in ids]))
    (analysis / name).write_bytes(encoded.tobytes())
    print("wrote", name, flush=True)

print("\n== off-centre probe (same windows and directions as the U-Net)", flush=True)
unet_probe = {float(k): {v[0]: v for v in rows} for k, rows in json.loads((analysis / "resultats/probe.json").read_text(encoding="utf-8")).items()}
rng = np.random.default_rng(0)
angles = {r.patch_id: rng.uniform(0, 2 * np.pi) for r in sorted(lesions, key=lambda r: r.patch_id)}
sources = {s.image_key: s for s in group_images(masses)[0]}
probe = {0.0: {pid: {n: float(metrics[n][pid]["dice"]) for n in NAMES} | {"kept": 1.0} for pid in fraction}, 0.1: {}, 0.2: {}}
current = None
for position, record in enumerate(sorted(lesions, key=lambda r: r.image_key)):
    if current is None or current[0] != record.image_key:
        s = sources[record.image_key]
        current = (record.image_key, cv2.imread(str(s.full_image_path), cv2.IMREAD_GRAYSCALE), fuse_masks(s.mask_paths))
    for shift in (0.1, 0.2):
        dx, dy = (int(round(shift * record.side * t(angles[record.patch_id]))) for t in (np.cos, np.sin))
        patch, mask = extract(current[1], current[2], PatchWindow(record.x0 + dx, record.y0 + dy, record.side), 512)
        truth = mask > 0
        saved = unet_probe[shift][record.patch_id]
        scores = {n: dice_score(p, truth) for n, p in predict(patch.astype(np.float32) / 255.0).items()}
        # The disc is deterministic: it proves that both probes use the same windows.
        assert abs(scores["disc"] - saved[3]) < 1e-9, record.patch_id
        probe[shift][record.patch_id] = scores | {"unet": saved[2], "kept": saved[4]}
    if (position + 1) % 50 == 0:
        print(f"  {position + 1}/{len(lesions)} lesions", flush=True)
(analysis / "resultats/probe_all_methods.json").write_text(json.dumps({str(k): v for k, v in probe.items()}), encoding="utf-8")
for shift, values in probe.items():
    for label, keep in (("all", 0.0), (">=99% visible", 0.99)):
        kept = [v for v in values.values() if v["kept"] >= keep]
        print(f"shift={shift:.1f} {label:13s} n={len(kept)}: " + "  ".join(f"{n}={np.mean([v[n] for v in kept]):.3f}" for n in NAMES))
