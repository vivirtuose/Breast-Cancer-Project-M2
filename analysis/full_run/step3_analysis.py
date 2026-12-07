"""Validation sub-groups, epoch trade-offs, and representative overlays."""
import csv, json, shutil, sys
from pathlib import Path

import cv2
import numpy as np

scratch, mlb = Path(sys.argv[1]), Path(sys.argv[2])
base = scratch / "extracted/tar/baseline"
run = base / "experiments/unet_baseline_20261130-130822"
out, figs = scratch / "results", mlb / "full_run" / "analyse"
figs.mkdir(parents=True, exist_ok=True)

index = {r["patch_id"]: r for r in csv.DictReader((base / "processed/patches_v1/index.csv").open(encoding="utf-8-sig"))}
unet = list(csv.DictReader((run / "predictions/val_metrics.csv").open(encoding="utf-8-sig")))
disc = {r["patch_id"]: r for r in csv.DictReader((out / "disc/predictions/val_metrics.csv").open(encoding="utf-8-sig"))}
man = {}
for r in csv.DictReader((base / "interim/manifest.csv").open(encoding="utf-8-sig")):
    if r["lesion_type"] == "mass":
        man[(r["patient_id"], r["laterality"], r["view"], r["abnormality_id"])] = r
lesions = []
for r in unet:
    if r["kind"] != "lesion":
        continue
    i = index[r["patch_id"]]
    lat, view = i["patch_id"][len(i["patient_id"]) + 1:].split("_")[:2]
    m = man[(i["patient_id"], lat, view, i["abnormality_id"])]
    lesions.append(dict(id=r["patch_id"], patient=r["patient_id"], u=float(r["dice"]), d=float(disc[r["patch_id"]]["dice"]),
                        path="malignant" if m["pathology"] == "MALIGNANT" else "benign", view=view, density=m["density"],
                        down=int(i["side"]) > 512, frac=int(i["lesion_pixels"]) / 512 ** 2))
u = np.array([x["u"] for x in lesions])
d = np.array([x["d"] for x in lesions])
print("lesion dice quantiles min/10/25/50/75/90/max:", np.round(np.quantile(u, [0, .1, .25, .5, .75, .9, 1]), 3))
print(f"dice=0: {(u == 0).sum()}  <0.5: {(u < .5).sum()}  <0.7: {(u < .7).sum()}  >=0.8: {(u >= .8).sum()} / {len(u)}")
print(f"U-Net below disc: {(u < d).sum()}/{len(u)}; median gain {np.median(u - d):.3f}")


def ci(items):
    pats = sorted({x["patient"] for x in items})
    pos = {p: k for k, p in enumerate(pats)}
    su, sd, n = np.zeros(len(pats)), np.zeros(len(pats)), np.zeros(len(pats))
    for x in items:
        k = pos[x["patient"]]
        su[k] += x["u"]; sd[k] += x["d"]; n[k] += 1
    draw = np.random.default_rng(0).integers(0, len(pats), (2000, len(pats)))
    c = n[draw].sum(1)
    bu, bg = su[draw].sum(1) / c, (su - sd)[draw].sum(1) / c
    q = lambda b: "[%.3f, %.3f]" % tuple(np.percentile(b, [2.5, 97.5]))
    print(f"n={len(items):3d} patients={len(pats):3d} unet={su.sum()/n.sum():.3f} {q(bu)} disc={sd.sum()/n.sum():.3f} gain={(su-sd).sum()/n.sum():+.3f} {q(bg)}")


print("\n== sub-groups (validation, descriptive)")
for key in ("path", "view", "down", "density"):
    for value in sorted({x[key] for x in lesions}, key=str):
        print(f"{key}={value!s:10s}", end=" ")
        ci([x for x in lesions if x[key] == value])
edges = np.quantile([x["frac"] for x in lesions], [0, .25, .5, .75, 1])
for q in range(4):
    sub = [x for x in lesions if edges[q] <= x["frac"] and (x["frac"] < edges[q + 1] or q == 3)]
    print(f"area Q{q + 1} ({edges[q]:.3f}-{edges[q + 1]:.3f} of patch)", end=" ")
    ci(sub)

bg = [r for r in unet if r["kind"] == "background"]
area = np.array([int(r["predicted_pixels"]) for r in bg]) / 512 ** 2
pos = area[area > 0]
print(f"\n== background: {len(pos)}/{len(bg)} with any pixel; area among them median={np.median(pos):.3%} p90={np.quantile(pos, .9):.2%} "
      f"max={pos.max():.2%}; >0.1%: {(area > .001).sum()}, >1%: {(area > .01).sum()}, >5%: {(area > .05).sum()}")
inf = json.loads((out / "inference.json").read_text(encoding="utf-8"))
for kind in ("lesion", "background"):
    rows = [r for r in inf["best"] if r["kind"] == kind and r["pixels"] > 0]
    tot, bor = sum(r["pixels"] for r in rows), sum(r["border"] for r in rows)
    print(f"border band (8 px, 6.2% of the patch) share of predicted pixels, {kind}: {bor / tot:.2%}")

print("\n== epochs: background FP rate recovered from val_dice (n=270 lesion, 255 background)")
hist = [json.loads(l) for l in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
fp = lambda r: 1 - (525 * r["val_dice"] - 270 * r["val_dice_lesion"]) / 255
for e in (3, 13, 19, 23, 26, 27, 28, 33, 35):
    r = hist[e]
    print(f"epoch {e:2d}: dice_lesion={r['val_dice_lesion']:.4f} FP={fp(r):.3f} val_loss={r['val_loss']:.4f}")
late = np.array([r["val_dice_lesion"] for r in hist[10:29]])
print(f"epochs 10-28: dice_lesion mean={late.mean():.4f} sd={late.std(ddof=1):.4f}; top-5 overall:",
      sorted(((round(r['val_dice_lesion'], 4), r['epoch']) for r in hist), reverse=True)[:5])

# Overlays: same panel as predict.py, plus one tile with both contours.
packed = np.load(out / "pred_best.npz", allow_pickle=False)
preds = {pid: np.unpackbits(row)[:512 * 512].reshape(512, 512).astype(np.uint8) for pid, row in zip(packed["ids"], packed["masks"])}
read = lambda name: cv2.imread(str(scratch / "patches" / name), cv2.IMREAD_GRAYSCALE)


def tile(pid, text, size=384):
    img, mask = read(index[pid]["image_file"]), (read(index[pid]["mask_file"]) >= 128).astype(np.uint8)
    raw = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    both = raw.copy()
    for m, color in ((mask, (0, 220, 0)), (preds[pid], (0, 0, 255))):
        cv2.drawContours(both, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, color, 2)
    pair = cv2.resize(np.hstack([raw, both]), (2 * size, size), interpolation=cv2.INTER_AREA)
    band = np.zeros((30, pair.shape[1], 3), np.uint8)
    cv2.putText(band, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([band, pair])


def sheet(name, tiles, cols=2):
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    ok = cv2.imencode(".png", np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]))
    (figs / name).write_bytes(ok[1].tobytes())


order = sorted(lesions, key=lambda x: (x["u"], x["id"]))
picks = [(q, order[round(q * (len(order) - 1))]) for q in (0.02, 0.10, 0.25, 0.50, 0.75, 0.90)]
sheet("1_lesions_par_quantile.png", [tile(x["id"], f"q{int(q * 100)}  dice={x['u']:.3f}  disc={x['d']:.3f}  {x['path']}  {x['id']}") for q, x in picks])
sheet("2_lesions_pires.png", [tile(x["id"], f"dice={x['u']:.3f}  disc={x['d']:.3f}  {x['path']}  {x['id']}") for x in order[:6]])
worst = sorted(bg, key=lambda r: -int(r["predicted_pixels"]))
fp_rows = [r for r in worst if int(r["predicted_pixels"]) > 0]
fp_pick = [fp_rows[round(q * (len(fp_rows) - 1))] for q in (0, 0.10, 0.25, 0.50, 0.75, 1)]
sheet("3_fonds_faux_positifs.png", [tile(r["patch_id"], f"background  predicted={int(r['predicted_pixels']) / 512 ** 2:.2%}  {r['patch_id']}") for r in fp_pick])
kaggle_dir = figs / "figures_kaggle"
kaggle_dir.mkdir(exist_ok=True)
for path in sorted((run / "figures").glob("*.png")):
    shutil.copy2(path, kaggle_dir / path.name)
eight = [(p.stem, next(x["u"] for x in lesions if x["id"] == p.stem), next(x["d"] for x in lesions if x["id"] == p.stem)) for p in sorted(kaggle_dir.glob("*.png"))]
print("\nKaggle figures (unet, disc):", [(a, round(b, 3), round(c, 3)) for a, b, c in eight])
panels = [cv2.imdecode(np.fromfile(str(p), np.uint8), 1) for p in sorted(kaggle_dir.glob("*.png"))]
sheet("0_figures_kaggle_planche.png", [cv2.resize(p, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for p in panels])
print("written:", sorted(p.name for p in figs.iterdir()))
