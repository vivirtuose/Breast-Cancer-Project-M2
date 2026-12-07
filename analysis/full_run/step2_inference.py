"""Validation-only inference with the best and last checkpoints, plus an off-centre probe."""
import csv, json, sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

scratch, mlb = Path(sys.argv[1]), Path(sys.argv[2])
repo = mlb / "Breast Cancer"
sys.path.insert(0, str(repo / "src"))
from cbis_ddsm.data.dataset import PatchDataset
from cbis_ddsm.data.manifest import read_manifest_csv
from cbis_ddsm.data.patches import PatchWindow, extract
from cbis_ddsm.data.targets import fuse_masks, group_images, select_masses
from cbis_ddsm.evaluation.metrics import dice_score
from cbis_ddsm.models.factory import build_model

run = scratch / "extracted/tar/baseline/experiments/unet_baseline_20261130-130822"
out = scratch / "results"
device = "cuda"


def load(name):
    # weights_only: the archive was downloaded, so no arbitrary pickle code may run.
    state = torch.load(run / name, map_location="cpu", weights_only=True)
    cfg = state["config"]
    model = build_model(cfg["architecture"], cfg["encoder"], encoder_weights=None, in_channels=1)
    model.load_state_dict(state["model"])
    print(name, "epoch index", state["epoch"])
    return model.to(device).eval()


@torch.no_grad()
def infer(model, images):  # images: list of HxW float32 in [0, 1] -> list of logits
    logits = []
    for i in range(0, len(images), 2):
        batch = torch.from_numpy(np.stack(images[i:i + 2])).unsqueeze(1).to(device)
        logits += list(model(batch)[:, 0].float().cpu())
    return logits


val = PatchDataset(scratch / "patches", "val")
assert all(r.partition == "val" for r in val.records)
kaggle = {r["patch_id"]: r for r in csv.DictReader((run / "predictions/val_metrics.csv").open(encoding="utf-8-sig"))}

models = {"best": load("checkpoint_best.pt"), "last": load("checkpoint_last.pt")}
results = {}
for name, model in models.items():
    rows, masks_packed = [], []
    for start in range(0, len(val), 16):
        idx = range(start, min(start + 16, len(val)))
        items = [val[i] for i in idx]
        for i, logit, (_, mask) in zip(idx, infer(model, [im[0].numpy() for im, _ in items]), items):
            record, target = val.records[i], mask[0]
            prob = torch.sigmoid(logit)
            pred = (prob >= 0.5).numpy()
            truth = target.numpy() >= 0.5
            psum = float(prob.sum())
            soft = float((2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1))
            border = np.ones_like(pred)
            border[8:-8, 8:-8] = False
            rows.append(dict(patch_id=record.patch_id, kind=record.kind, dice=dice_score(pred, truth),
                             pixels=int(pred.sum()), border=int((pred & border).sum()), prob_sum=psum,
                             bce=float(F.binary_cross_entropy_with_logits(logit, target)), dice_term=1 - soft))
            masks_packed.append(np.packbits(pred))
    results[name] = rows
    np.savez_compressed(out / f"pred_{name}.npz", masks=np.stack(masks_packed), ids=[r["patch_id"] for r in rows])
(out / "inference.json").write_text(json.dumps(results), encoding="utf-8")

diff = [abs(r["dice"] - float(kaggle[r["patch_id"]]["dice"])) for r in results["best"]]
les = [r for r in results["best"] if r["kind"] == "lesion"]
print(f"\n== local vs Kaggle (best): mean dice {np.mean([r['dice'] for r in les]):.4f}; "
      f"max |diff| {max(diff):.4f}, patches with |diff|>0.01: {sum(d > 0.01 for d in diff)}")

print("\n== loss decomposition on val")
for name, rows in results.items():
    for kind in ("lesion", "background"):
        sub = [r for r in rows if r["kind"] == kind]
        f = lambda key: np.array([r[key] for r in sub])
        print(f"{name:4s} {kind:10s} n={len(sub)} bce={f('bce').mean():.4f} dice_term={f('dice_term').mean():.4f} "
              f"loss={(0.5 * f('bce') + 0.5 * f('dice_term')).mean():.4f} dice={f('dice').mean():.4f} "
              f"pred>0={np.mean(f('pixels') > 0):.3f} median prob_sum={np.median(f('prob_sum')):.3g}")
    print(f"{name:4s} all loss={np.mean([0.5 * r['bce'] + 0.5 * r['dice_term'] for r in rows]):.4f}")

print("\n== off-centre probe (validation lesions, window shifted by a fraction of its side)")
masses = select_masses(read_manifest_csv(repo / "data/interim/manifest.csv", repo / "data/raw"))
sources = {s.image_key: s for s in group_images(masses)[0]}
lesions = sorted((r for r in val.records if r.kind == "lesion"), key=lambda r: r.image_key)
rng = np.random.default_rng(0)
angles = {r.patch_id: rng.uniform(0, 2 * np.pi) for r in sorted(lesions, key=lambda r: r.patch_id)}
radius = json.loads((out / "disc/config.json").read_text(encoding="utf-8"))["radius"]
yy, xx = np.mgrid[0:512, 0:512] - 255.5
disc = np.hypot(yy, xx) <= radius
probe, cached = {}, (None, None, None)
for record in lesions:
    if cached[0] != record.image_key:
        s = sources[record.image_key]
        cached = (record.image_key, cv2.imread(str(s.full_image_path), cv2.IMREAD_GRAYSCALE), fuse_masks(s.mask_paths))
    _, image, full_mask = cached
    total = None
    for shift in (0.0, 0.1, 0.2):
        dx, dy = (int(round(shift * record.side * t(angles[record.patch_id]))) for t in (np.cos, np.sin))
        patch, mask = extract(image, full_mask, PatchWindow(record.x0 + dx, record.y0 + dy, record.side), 512)
        truth = mask > 0
        total = truth.sum() if total is None else total
        logit = infer(models["best"], [patch.astype(np.float32) / 255.0])[0]
        pred = (torch.sigmoid(logit) >= 0.5).numpy()
        probe.setdefault(shift, []).append((record.patch_id, record.patient_id, dice_score(pred, truth),
                                            dice_score(disc, truth), truth.sum() / total))
(out / "probe.json").write_text(json.dumps({str(k): [[a, b, c, d, float(e)] for a, b, c, d, e in v]
                                            for k, v in probe.items()}), encoding="utf-8")
for shift, values in probe.items():
    u, d, kept = (np.array([v[i] for v in values]) for i in (2, 3, 4))
    full = kept >= 0.99
    print(f"shift={shift:.1f} all n={len(u)}: unet={u.mean():.3f} disc={d.mean():.3f} | "
          f"lesion >=99% kept n={full.sum()}: unet={u[full].mean():.3f} disc={d[full].mean():.3f}")
