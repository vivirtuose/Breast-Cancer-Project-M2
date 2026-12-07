"""Images for the slides. Usage: python step6_slide_images.py <MLB directory>. Run after step4_forests.py.

The example is chosen by rule, not by eye: the validation lesion whose four Dice scores are closest
(Euclidean distance) to the four method means. Every mask is checked against the saved score.
"""
import json, sys
from pathlib import Path

import cv2
import joblib
import numpy as np

mlb = Path(sys.argv[1])
sys.path.insert(0, str(mlb))
import classical_baselines  # noqa: F401  (must come first: locates the repository)
from cbis_ddsm.evaluation.metrics import dice_score
from classical_baselines.bootstrap import read_metrics
from classical_baselines.common import load_image, load_mask, load_partitions
from classical_baselines.disc import disc_mask
from classical_baselines.features import pixel_features
from classical_baselines.forest import predict_probability

full = mlb / "full_run"
patches, results, analysis = full / "imagettes", full / "resultats", full / "analyse"
out = analysis / "images_diapos"
out.mkdir(exist_ok=True)
NAMES = ("disc", "forest_a", "forest_b", "unet")
metrics = {n: read_metrics(results / n / "predictions/val_metrics.csv") for n in NAMES}
configs = {n: json.loads((results / n / "config.json").read_text(encoding="utf-8")) for n in NAMES[:3]}
train, val = load_partitions(patches)


def save(name, image):
    ok, encoded = cv2.imencode(".png", image)
    (out / name).write_bytes(encoded.tobytes())


# Where training lesions are, with the disc fitted on the same patches.
lesions = [r for r in train if r.kind == "lesion"]
heat = np.mean([load_mask(patches, r) for r in lesions], axis=0)
print(f"{len(lesions)} training lesions; share covering the centre: {heat[255:257, 255:257].mean():.1%}; max {heat.max():.1%}")
low, high = np.array([236, 242, 244.0]), np.array([38, 50, 150.0])  # BGR, light to dark
color = (low + heat[..., None] / heat.max() * (high - low)).astype(np.uint8)
cv2.circle(color, (256, 256), configs["disc"]["radius"], (34, 34, 24), 3, cv2.LINE_AA)
save("carte_positions_disque.png", color)

val_lesions = [r for r in val if r.kind == "lesion"]
scores = np.array([[float(metrics[n][r.patch_id]["dice"]) for n in NAMES] for r in val_lesions])
chosen = val_lesions[int(np.argmin(np.linalg.norm(scores - scores.mean(axis=0), axis=1)))]
image, mask = load_image(patches, chosen), load_mask(patches, chosen)
features = pixel_features(image)
cache = next((analysis / "cache_forets").iterdir())
predictions = {"disc": disc_mask(image.shape, configs["disc"]["radius"])}
for n in ("forest_a", "forest_b"):
    forest = joblib.load(cache / f"final_{n}.joblib")
    predictions[n] = predict_probability(forest, features, n, image.shape) >= configs[n]["threshold"]
with np.load(analysis / "resultats/pred_best.npz", allow_pickle=False) as packed:
    row = list(packed["ids"]).index(chosen.patch_id)
    predictions["unet"] = np.unpackbits(packed["masks"][row])[:512 * 512].reshape(512, 512).astype(bool)

gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def draw(*layers):
    tile = gray.copy()
    for m, contour in layers:
        found = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(tile, found, -1, contour, 3)
    return tile


save("exemple_annotation.png", draw((mask, (0, 220, 0))))
summary = {"patch_id": chosen.patch_id, "means": dict(zip(NAMES, scores.mean(axis=0).round(4).tolist())), "dice": {}}
for n in NAMES:
    dice = dice_score(predictions[n], mask)
    assert f"{dice:.6f}" == metrics[n][chosen.patch_id]["dice"], n
    summary["dice"][n] = round(dice, 4)
    save(f"exemple_{n}.png", draw((mask, (0, 220, 0)), (predictions[n], (0, 0, 255))))
(out / "exemple.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
