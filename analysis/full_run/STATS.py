"""Statistics, reproducibility checks and figures for the Random Forest / disc / U-Net slides.

Usage (from the MLB folder, with the project environment):

    & ".\\Breast Cancer\\.venv\\Scripts\\python.exe" diapos_canva\\STATS.py

Options:
    --refit         run the reproducibility checks again (refits both forests, about 10 minutes)
    --figures-only  only redraw the figures from stats/ (needs numpy and matplotlib)

The project environment is locked and has no matplotlib, so figures are drawn by another Python
that has it. Set STATS_PLOT_PYTHON to choose which one. Nothing is written in the Git repository.

Rules, as in docs/PROTOCOLE.md: validation patients only (the reserved test set is never read),
2,000 patient-level bootstrap draws, seed 0, paired differences. Every comparison is recomputed and
must match full_run/resultats, otherwise the script stops.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MLB = HERE.parent
FULL = MLB / "full_run"
PATCHES, RESULTS, ANALYSIS = FULL / "imagettes", FULL / "resultats", FULL / "analyse"
STATS, FIGS = HERE / "stats", HERE / "figures"
METHODS = ("disc", "forest_a", "forest_b", "unet")  # order used by the original comparison
N_BOOT, SEED = 2000, 0
SHIFTS = ("0.0", "0.1", "0.2")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def patient_interval(values, patients) -> dict[str, float]:
    """Mean of `values` with a 95 % interval from resampling patients, not images."""
    values, names = np.asarray(values, dtype=float), sorted(set(patients))
    position = np.searchsorted(names, patients)
    totals = np.bincount(position, weights=values, minlength=len(names))
    counts = np.bincount(position, minlength=len(names))
    draws = np.random.default_rng(SEED).integers(0, len(names), (N_BOOT, len(names)))
    replicates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(replicates, [2.5, 97.5])
    return {"estimate": float(values.mean()), "ci_low": float(low), "ci_high": float(high)}


# ---------------------------------------------------------------- statistics (project environment)


def compute(refit: bool) -> None:
    sys.path.insert(0, str(MLB))
    import classical_baselines  # noqa: F401  (must come first: locates the repository)
    import cv2
    import joblib
    from cbis_ddsm.data.manifest import read_manifest_csv
    from cbis_ddsm.data.patches import PatchWindow, extract
    from cbis_ddsm.data.targets import fuse_masks, group_images, select_masses
    from cbis_ddsm.evaluation.metrics import dice_score
    from classical_baselines.bootstrap import compare, read_metrics
    from classical_baselines.common import evaluate, load_image, load_mask, load_partitions
    from classical_baselines.disc import disc_mask, fit_radius
    from classical_baselines.features import ALL_FEATURES, VARIANTS, pixel_features
    from classical_baselines.forest import ForestConfig, fit_forest, predict_probability, sample_pixels

    metrics = {n: read_metrics(RESULTS / n / "predictions/val_metrics.csv") for n in METHODS}
    configs = {n: load_json(RESULTS / n / "config.json") for n in METHODS[:3]}
    train, val = load_partitions(PATCHES)
    by_id = {r.patch_id: r for r in val}
    lesions = [r for r in val if r.kind == "lesion"]
    background = [r for r in val if r.kind == "background"]
    dice = {n: np.array([float(metrics[n][r.patch_id]["dice"]) for r in lesions]) for n in METHODS}

    # 1. Main comparison: recomputed, then checked against the saved one.
    scores, differences = compare(metrics, N_BOOT, SEED)
    saved = load_json(RESULTS / "comparaison/comparison.json")
    if scores != saved["scores"] or differences != saved["differences"]:
        raise SystemExit("the recomputed comparison differs from full_run/resultats/comparaison")
    write_csv(STATS / "scores.csv", scores)
    write_csv(STATS / "differences_appariees.csv", differences)

    # 2. False-positive area on background patches.
    bg_patients = [r.patient_id for r in background]
    bg_area = {
        n: patient_interval([100 * int(metrics[n][r.patch_id]["predicted_pixels"]) / r.out_size**2 for r in background],
                            bg_patients)
        for n in METHODS
    }
    write_csv(STATS / "fond_surface_predite_pourcent.csv", [{"method": n, **v} for n, v in bg_area.items()])

    # 3. Descriptive size groups (quartiles of the lesion area).
    fraction = np.array([r.lesion_pixels / r.out_size**2 for r in lesions])
    edges = np.quantile(fraction, [0, 0.25, 0.5, 0.75, 1])
    group = np.clip(np.searchsorted(edges, fraction, side="right") - 1, 0, 3)
    lesion_patients = np.array([r.patient_id for r in lesions])
    sizes = []
    for q in range(4):
        keep = group == q
        for n in METHODS:
            sizes.append({"group": q + 1, "area_min": edges[q], "area_max": edges[q + 1], "n": int(keep.sum()),
                          "method": n, **patient_interval(dice[n][keep], lesion_patients[keep])})
    write_csv(STATS / "dice_par_taille.csv", sizes)

    # 4. Off-centre test (exploratory): intervals, checked against the saved ones.
    probe = load_json(ANALYSIS / "resultats/probe_all_methods.json")
    ids = sorted(probe["0.0"])
    patients = [by_id[i].patient_id for i in ids]
    value = lambda s, n: np.array([probe[s][i][n] for i in ids])  # noqa: E731
    shifts = [{"shift": float(s), "method": n, **patient_interval(value(s, n), patients)}
              for s in SHIFTS for n in METHODS]
    write_csv(STATS / "dice_par_decalage.csv", shifts)
    shift_differences = {
        s: {f"{a} - {b}": patient_interval(value(s, a) - value(s, b), patients)
            for a, b in (("unet", "forest_b"), ("unet", "disc"), ("forest_b", "disc"))} for s in SHIFTS
    }
    for s, pairs in load_json(ANALYSIS / "resultats/probe_intervals.json")["differences"].items():
        for pair in ("unet - forest_b", "unet - disc"):
            if any(abs(shift_differences[s][pair][k] - pairs[pair][k]) > 1e-4 for k in pairs[pair]):
                raise SystemExit(f"off-centre interval differs from the saved one: {s} {pair}")

    save_json(STATS / "resume.json", {
        "n_patients": len({r.patient_id for r in val}), "n_lesions": len(lesions), "n_background": len(background),
        "n_train_patches": len(train), "n_train_lesions": sum(r.kind == "lesion" for r in train),
        "n_boot": N_BOOT, "seed": SEED, "comparison_matches_saved": True,
        "scores": scores, "differences": differences, "background_area_percent": bg_area,
        "size_edges": edges.tolist(), "sizes": sizes, "shifts": shifts, "shift_differences": shift_differences,
        "median_dice": {n: float(np.median(v)) for n, v in dice.items()},
        "below_0.5": {n: int((v < 0.5).sum()) for n, v in dice.items()},
        "unet_wins": {n: int((dice["unet"] > dice[n]).sum()) for n in METHODS[:3]},
        "disc": {k: configs["disc"][k] for k in ("radius", "train_mean_dice_lesion", "train_mean_dice_by_radius")},
        "forests": {n: {k: configs[n][k] for k in (
            "threshold", "train_oof_mean_dice_lesion_by_threshold", "feature_importances", "forest",
            "n_train_pixels", "train_lesion_pixel_fraction")} for n in ("forest_a", "forest_b")},
        "forests_at_0.5": {n: load_json(RESULTS / n / "predictions_tau_050/val_summary.json")["mean_dice_lesion"]
                           for n in ("forest_a", "forest_b")},
    })

    # 5. Image data for the figures.
    caches = list((ANALYSIS / "cache_forets").iterdir())
    if len(caches) != 1:
        raise SystemExit(f"expected one forest cache, found {caches}")
    cache = caches[0]
    forests = {n: joblib.load(cache / f"final_{n}.joblib") for n in ("forest_a", "forest_b")}
    radius = configs["disc"]["radius"]
    example = load_json(ANALYSIS / "images_diapos/exemple.json")["patch_id"]
    image, mask = load_image(PATCHES, by_id[example]), load_mask(PATCHES, by_id[example])
    features = pixel_features(image)
    arrays = {"image": image, "mask": mask, "disc": disc_mask(image.shape, radius)}
    for n, forest in forests.items():
        arrays[f"prob_{n}"] = predict_probability(forest, features, n, image.shape)
        arrays[f"pred_{n}"] = arrays[f"prob_{n}"] >= configs[n]["threshold"]
    for k in range(3):
        tree_probability = forests["forest_b"].estimators_[k].predict_proba(features[:, :VARIANTS["forest_b"]])[:, 1]
        arrays[f"tree_{k}"] = tree_probability.reshape(image.shape)
    for name in ("intensity", "gaussian_s4", "gradient_s16", "hessian_min_s16", "local_std_s16", "center_distance"):
        arrays[f"feature_{name}"] = features[:, ALL_FEATURES.index(name)].reshape(image.shape)
    for n in METHODS[:3]:
        got = dice_score(arrays["disc"] if n == "disc" else arrays[f"pred_{n}"], mask)
        if f"{got:.6f}" != metrics[n][example]["dice"]:
            raise SystemExit(f"{n} does not reproduce the saved score of {example}")
    arrays["train_heatmap"] = np.mean([load_mask(PATCHES, r) for r in train if r.kind == "lesion"], axis=0)

    # First three levels of a real tree of forest B (tree 0, fixed in advance).
    tree = forests["forest_b"].estimators_[0].tree_
    lesion_column = list(forests["forest_b"].classes_).index(True)
    nodes, queue = [], [(0, "r", 0)]
    while queue:
        node, path, depth = queue.pop(0)
        counts = tree.value[node][0]
        is_split = tree.children_left[node] != -1
        nodes.append({"path": path, "depth": depth, "share": float(counts[lesion_column] / counts.sum()),
                      "feature": ALL_FEATURES[tree.feature[node]] if is_split else None,
                      "threshold": float(tree.threshold[node]) if is_split else None})
        if is_split and depth < 2:
            queue += [(int(tree.children_left[node]), path + "L", depth + 1),
                      (int(tree.children_right[node]), path + "R", depth + 1)]
    leaves = [int(t.get_n_leaves()) for t in forests["forest_b"].estimators_]

    # One lesion per size range, the closest to the median area of that range (never by its score).
    size_examples = []
    for label, keep in (("petite", group == 0), ("moyenne", (group == 1) | (group == 2)), ("grande", group == 3)):
        candidates = np.flatnonzero(keep)
        target = np.median(fraction[candidates])
        best = min(candidates, key=lambda i: (abs(fraction[i] - target), lesions[i].patch_id))
        record = lesions[best]
        arrays[f"size_image_{label}"], arrays[f"size_mask_{label}"] = load_image(PATCHES, record), load_mask(PATCHES, record)
        size_examples.append({"label": label, "patch_id": record.patch_id, "area": float(fraction[best]),
                              "dice": float(dice["disc"][best])})

    # The example again, with the shifts of the saved off-centre test.
    rng = np.random.default_rng(0)
    angles = {r.patch_id: rng.uniform(0, 2 * np.pi) for r in sorted(lesions, key=lambda r: r.patch_id)}
    repo = classical_baselines.REPO_ROOT
    masses = select_masses(read_manifest_csv(repo / "data/interim/manifest.csv", repo / "data/raw"))
    source = {s.image_key: s for s in group_images(masses)[0]}[by_id[example].image_key]
    full_image, full_mask = cv2.imread(str(source.full_image_path), cv2.IMREAD_GRAYSCALE), fuse_masks(source.mask_paths)
    shift_example = []
    for s in SHIFTS:
        r = by_id[example]
        dx, dy = (int(round(float(s) * r.side * t(angles[example]))) for t in (np.cos, np.sin))
        patch, patch_mask = extract(full_image, full_mask, PatchWindow(r.x0 + dx, r.y0 + dy, r.side), 512)
        arrays[f"shift_image_{s}"], arrays[f"shift_mask_{s}"] = patch.astype(np.float32) / 255, patch_mask > 0
        got = dice_score(arrays["disc"], patch_mask > 0)
        if abs(got - probe[s][example]["disc"]) > 1e-6:
            raise SystemExit(f"shift {s} does not reproduce the saved off-centre score of {example}")
        shift_example.append({"shift": float(s), "disc_dice": got})
    np.savez_compressed(STATS / "figure_data.npz", **arrays, **{f"dice_{n}": v for n, v in dice.items()})
    save_json(STATS / "figure_info.json", {
        "example": example, "example_dice": {n: float(metrics[n][example]["dice"]) for n in METHODS},
        "tree_nodes": nodes, "mean_leaves_forest_b": float(np.mean(leaves)), "half_width_px": image.shape[1] / 2,
        "size_examples": size_examples, "shift_example": shift_example, "radius": radius,
    })
    print("statistics and figure data written", flush=True)

    # 6. Reproducibility checks, cached because refitting the forests is slow.
    report_path = STATS / "reproductibilite.json"
    if report_path.exists() and not refit:
        print("reproducibility checks: reusing stats/reproductibilite.json (use --refit to run them again)")
        return
    new_radius, curve = fit_radius(PATCHES, train)
    stored_curve = np.array(configs["disc"]["train_mean_dice_by_radius"])
    rescored = evaluate(PATCHES, val, lambda im: {"disc": disc_mask(im.shape, new_radius)}, {})["disc"].rows
    same = lambda row, n: (row["dice"], str(row["predicted_pixels"])) == (  # noqa: E731
        metrics[n][row["patch_id"]]["dice"], metrics[n][row["patch_id"]]["predicted_pixels"])
    report = {"disc": {
        "radius_saved": radius, "radius_refit": new_radius,
        "max_curve_difference": float(np.abs(np.round(curve, 6) - stored_curve).max()),
        "identical_patch_scores": int(sum(same(row, "disc") for row in rescored)), "n_patches": len(rescored),
    }}
    print("disc refitted", flush=True)

    local = {r["patch_id"]: r for r in load_json(ANALYSIS / "resultats/inference.json")["best"]}
    unet_ids = list(metrics["unet"])
    kaggle = np.array([float(metrics["unet"][i]["dice"]) for i in unet_ids])
    pc = np.array([local[i]["dice"] for i in unet_ids])
    report["unet"] = {"n_patches": len(unet_ids), "max_dice_difference": float(np.abs(kaggle - pc).max()),
                      "full_training_repeated": False}

    cfg = ForestConfig(**{**configs["forest_b"]["forest"], "n_jobs": 4})  # n_jobs: speed only
    sample = joblib.load(cache / "sample.joblib")
    again = sample_pixels(PATCHES, train[:25], cfg)
    count = again.labels.size
    report["sampling"] = {"n_pixels_checked": int(count), "identical": bool(
        np.array_equal(again.features, sample.features[:count]) and np.array_equal(again.labels, sample.labels[:count]))}
    picks = [lesions[i] for i in np.linspace(0, len(lesions) - 1, 6).astype(int)]
    picks += [background[i] for i in np.linspace(0, len(background) - 1, 6).astype(int)]
    checked = [(r, pixel_features(load_image(PATCHES, r)), load_mask(PATCHES, r)) for r in picks]
    report["forests"], points = {}, {}
    for n in ("forest_a", "forest_b"):
        new = fit_forest(sample.features, sample.labels, n, cfg)
        old_maps, new_maps, identical = [], [], 0
        for record, patch_features, truth in checked:
            old_maps.append(predict_probability(forests[n], patch_features, n, truth.shape))
            new_maps.append(predict_probability(new, patch_features, n, truth.shape))
            prediction = new_maps[-1] >= configs[n]["threshold"]
            identical += same({"patch_id": record.patch_id, "dice": f"{dice_score(prediction, truth):.6f}",
                               "predicted_pixels": int(prediction.sum())}, n)
        old_all, new_all = np.stack(old_maps).ravel(), np.stack(new_maps).ravel()
        threshold = configs[n]["threshold"]
        report["forests"][n] = {
            "n_patches": len(checked), "n_pixels": int(old_all.size),
            "max_probability_difference": float(np.abs(old_all - new_all).max()),
            "different_mask_pixels": int(((old_all >= threshold) != (new_all >= threshold)).sum()),
            "patches_matching_saved_scores": int(identical),
        }
        chosen = np.random.default_rng(0).choice(old_all.size, 3000, replace=False)
        points[f"{n}_saved"], points[f"{n}_refit"] = old_all[chosen], new_all[chosen]
        del new
        print(f"{n} refitted: {report['forests'][n]}", flush=True)
    np.savez_compressed(STATS / "reproductibilite_points.npz", unet_kaggle=kaggle, unet_pc=pc,
                        disc_saved=stored_curve, disc_refit=curve, **points)
    save_json(report_path, report)
    print("reproducibility report written")


# ------------------------------------------------------------------------- figures (matplotlib)

UNET, FOREST, DISC = "#C4533A", "#007C99", "#5B3CC4"
INK, MUTED, GRID, TRUTH = "#18222F", "#4A5563", "#D9DEE3", "#19B84A"
COLOR = {"unet": UNET, "forest_b": FOREST, "forest_a": FOREST, "disc": DISC}
LABEL = {"unet": "U-Net", "forest_b": "Forêt B (avec position)", "forest_a": "Forêt A (sans position)",
         "disc": "Disque centré"}
FEATURE = {"center_distance": "Distance au centre", "intensity": "Intensité", "gaussian": "Flou gaussien",
           "gradient": "Bords (gradient)", "hessian_min": "Hessienne (min)", "hessian_max": "Hessienne (max)",
           "local_std": "Texture (écart-type)"}


def fr(value: float, digits: int = 3, sign: bool = False) -> str:
    return (f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}").replace(".", ",").replace("-", "−")


def feature_label(name: str) -> str:
    base, _, sigma = name.rpartition("_s")
    return f"{FEATURE[base]}, σ = {sigma}" if base in FEATURE and sigma.isdigit() else FEATURE[name]


def draw() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 15, "axes.titlesize": 16, "axes.titleweight": "bold",
        "axes.labelsize": 15, "text.color": INK, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "legend.frameon": False,
    })
    info, summary = load_json(STATS / "figure_info.json"), load_json(STATS / "resume.json")
    repro = load_json(STATS / "reproductibilite.json")
    data = np.load(STATS / "figure_data.npz", allow_pickle=False)
    points = np.load(STATS / "reproductibilite_points.npz", allow_pickle=False)
    comma = lambda digits: FuncFormatter(lambda v, _: fr(v, digits))  # noqa: E731
    score = {(r["metric"], r["method"]): r for r in summary["scores"]}
    diff = {(r["metric"], r["difference"]): r for r in summary["differences"]}

    def save(fig, name: str) -> None:
        fig.savefig(FIGS / f"{name}.png", dpi=220, transparent=True)
        plt.close(fig)

    def outline(ax, region, color, width=2.4, style="-") -> None:
        if region.any() and not region.all():
            ax.contour(region.astype(float), [0.5], colors="white", linewidths=width + 2, alpha=0.85)
            ax.contour(region.astype(float), [0.5], colors=color, linewidths=width, linestyles=style)

    def picture(ax, image, title="", regions=(), **options) -> None:
        options = {"cmap": "gray", "vmin": 0, "vmax": max(float(image.max()), 1e-6), **options}
        ax.imshow(image, **options)
        for region, color in regions:
            outline(ax, region, color)
        ax.set_title(title, pad=8)
        ax.set_axis_off()

    def whisker(ax, row, y, color, filled=True) -> None:
        ax.plot([row["ci_low"], row["ci_high"]], [y, y], color=color, lw=4, solid_capstyle="round", zorder=2)
        ax.plot(row["estimate"], y, "o", ms=13, mfc=color if filled else "white", mec=color, mew=2.5, zorder=3)

    image, mask = data["image"], data["mask"]

    # 01 - a real tree
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100), ax.set_ylim(0, 100), ax.set_axis_off()
    nodes = {n["path"]: n for n in info["tree_nodes"]}
    where = {"r": (50, 84), "rL": (26, 50), "rR": (74, 50), "rLL": (13, 15), "rLR": (38, 15), "rRL": (62, 15), "rRR": (87, 15)}
    for path in nodes:
        if path != "r":
            (x0, y0), (x1, y1) = where[path[:-1]], where[path]
            ax.annotate("", (x1, y1 + 10), (x0, y0 - 10), arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 2})
            ax.text((x0 + x1) / 2 + (-3 if path[-1] == "L" else 3), (y0 + y1) / 2 + 1, "oui" if path[-1] == "L" else "non",
                    ha="right" if path[-1] == "L" else "left", va="center", color=MUTED, fontsize=14)
    for path, node in nodes.items():
        x, y = where[path]
        split = node["depth"] < 2 and node["feature"]
        width, height = (42, 20) if split else (22, 20)
        ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0,rounding_size=2.5",
                                    fc="#E6F3F6" if split else FOREST, ec=FOREST, lw=1.8))
        if split:
            limit = node["threshold"]
            text = (f"{fr(limit * info['half_width_px'], 0)} px" if node["feature"] == "center_distance" else fr(limit))
            ax.text(x, y + 2.8, feature_label(node["feature"]), ha="center", va="center", fontsize=13.5, weight="bold")
            ax.text(x, y - 5.2, f"≤ {text} ?", ha="center", va="center", fontsize=14)
        else:
            ax.text(x, y + 4, f"{100 * node['share']:.0f} %", ha="center", va="center", fontsize=19, weight="bold", color="white")
            ax.text(x, y - 5, "de masse", ha="center", va="center", fontsize=13, color="white")
    save(fig, "01_arbre_reel")

    # 02 - trees and their mean
    fig, axes = plt.subplots(1, 5, figsize=(12.1, 2.95))
    fig.subplots_adjust(0.004, 0.01, 0.996, 0.87, wspace=0.05)
    picture(axes[0], image, "Image et annotation", [(mask, TRUTH)])
    for k in range(3):
        picture(axes[k + 1], data[f"tree_{k}"], f"Arbre {k + 1}", [(mask, TRUTH)], cmap="Blues", vmax=1)
    picture(axes[4], data["prob_forest_b"], "Moyenne des 100", [(mask, TRUTH)], cmap="Blues", vmax=1)
    save(fig, "02_arbres_et_moyenne")

    # 03 - features
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.35))
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.935, wspace=0.05, hspace=0.17)
    titles = (("intensity", "Intensité"), ("gaussian_s4", "Flou gaussien"), ("gradient_s16", "Bords (gradient)"),
              ("hessian_min_s16", "Taches et lignes"), ("local_std_s16", "Texture"), ("center_distance", "Distance au centre"))
    for ax, (name, title) in zip(axes.flat, titles):
        values = data[f"feature_{name}"]
        low, high = np.percentile(values, [1, 99])
        picture(ax, values, title, vmin=low, vmax=high, cmap="Blues_r" if name == "center_distance" else "gray")
    save(fig, "03_variables")

    # 04 - thresholds chosen on training patients
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    fig.subplots_adjust(0.12, 0.15, 0.97, 0.96)
    for n, style in (("forest_b", "-"), ("forest_a", "--")):
        forest = summary["forests"][n]
        curve = {float(k): v for k, v in forest["train_oof_mean_dice_lesion_by_threshold"].items()}
        xs = sorted(curve)
        ax.plot(xs, [curve[x] for x in xs], style, color=FOREST, lw=3)
        best = forest["threshold"]
        ax.plot(best, curve[best], "o", ms=13, mfc=FOREST if n == "forest_b" else "white", mec=FOREST, mew=2.5)
        ax.text(0.08 if n == "forest_b" else 0.17, curve[best] + 0.05, f"{LABEL[n].split(' (')[0]} : seuil {fr(best, 2)}",
                fontsize=15, weight="bold")
    ax.axvline(0.5, color=MUTED, lw=1.5, ls=":")
    ax.text(0.515, 0.87, "seuil de 0,5", color=MUTED, fontsize=14)
    ax.set(xlim=(0, 1), ylim=(0, 0.95), xlabel="Seuil appliqué à la probabilité", ylabel="Dice moyen (entraînement)")
    ax.xaxis.set_major_formatter(comma(1)), ax.yaxis.set_major_formatter(comma(1)), ax.grid(axis="y")
    save(fig, "04_choix_du_seuil")

    # 05 - forest results on the example
    fig, axes = plt.subplots(1, 5, figsize=(12.1, 2.95))
    fig.subplots_adjust(0.004, 0.01, 0.996, 0.87, wspace=0.05)
    picture(axes[0], image, "Annotation", [(mask, TRUTH)])
    for k, n in enumerate(("forest_a", "forest_b")):
        name = LABEL[n].split(" (")[0]
        picture(axes[1 + 2 * k], data[f"prob_{n}"], f"{name} : probabilité", [(mask, TRUTH)], cmap="Blues", vmax=1)
        picture(axes[2 + 2 * k], image, f"{name} : Dice {fr(info['example_dice'][n])}",
                [(mask, TRUTH), (data[f"pred_{n}"], FOREST)])
    save(fig, "05_foret_a_et_b")

    # 06 - importances
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    fig.subplots_adjust(0.37, 0.04, 0.9, 0.98)
    top = list(summary["forests"]["forest_b"]["feature_importances"].items())[:8][::-1]
    bars = ax.barh([feature_label(k) for k, _ in top], [100 * v for _, v in top], height=0.56,
                   color=[FOREST if k == "center_distance" else "#9CCBD6" for k, _ in top])
    for bar, (_, v) in zip(bars, top):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"{fr(100 * v, 1)} %", va="center", weight="bold")
    ax.set_xticks([]), ax.spines["bottom"].set_visible(False), ax.tick_params(axis="y", length=0, labelcolor=INK)
    save(fig, "06_importance_variables")

    # 07 - what the Dice compares
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.imshow(image, cmap="gray", vmin=0, vmax=float(image.max()))
    overlay = np.zeros((*mask.shape, 4))
    for region, color in ((mask & data["disc"], "#5B3CC4"), (data["disc"] & ~mask, "#F0B323"), (mask & ~data["disc"], "#19B84A")):
        overlay[region] = (*matplotlib.colors.to_rgb(color), 0.62)
    ax.imshow(overlay)
    outline(ax, mask, TRUTH), outline(ax, data["disc"], DISC)
    ax.set_axis_off()
    save(fig, "07_dice_du_disque")

    # 08 - radius chosen on training lesions
    radius = summary["disc"]["radius"]
    curve = np.array(summary["disc"]["train_mean_dice_by_radius"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.1, 4.35), width_ratios=[1, 1.9])
    fig.subplots_adjust(0.005, 0.16, 0.985, 0.91, wspace=0.36)
    shown = left.imshow(data["train_heatmap"], cmap="Purples", vmin=0, vmax=1)
    left.add_patch(plt.Circle((255.5, 255.5), radius, fill=False, color=INK, lw=3))
    left.set_title("Où sont les masses ?"), left.set_axis_off()
    bar = fig.colorbar(shown, ax=left, fraction=0.045, pad=0.03, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0 %", "50 %", "100 %"]), bar.outline.set_visible(False)
    right.plot(np.arange(1, curve.size + 1), curve, color=DISC, lw=3.5)
    right.plot(radius, curve[radius - 1], "o", ms=14, color=DISC, mec="white", mew=2)
    right.annotate(f"r = {radius} px\nDice {fr(curve[radius - 1])}", (radius, curve[radius - 1]), (radius + 75, curve[radius - 1] - 0.01),
                   fontsize=17, weight="bold", va="center")
    right.text(100, 0.12, "trop petit", color=MUTED, ha="center"), right.text(310, 0.2, "trop grand", color=MUTED, ha="center")
    right.set(xlim=(0, 362), ylim=(0, 0.9), xlabel="Rayon du disque (px)", ylabel="Dice moyen")
    right.set_title("Quel rayon choisir ?")
    right.yaxis.set_major_formatter(comma(1)), right.grid(axis="y")
    save(fig, "08_choix_du_rayon")

    # 09 - disc results by lesion size
    fig = plt.figure(figsize=(12.1, 4.2))
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.75], left=0.004, right=0.99, bottom=0.2, top=0.87, wspace=0.09)
    for k, item in enumerate(info["size_examples"]):
        ax = fig.add_subplot(grid[k])
        label = item["label"]
        picture(ax, data[f"size_image_{label}"], f"{label.capitalize()} : Dice {fr(item['dice'])}",
                [(data[f"size_mask_{label}"], TRUTH), (data["disc"], DISC)])
    ax = fig.add_subplot(grid[3])
    box = ax.get_position()
    ax.set_position([box.x0 + 0.055, box.y0, box.width - 0.055, box.height])
    rows = [r for r in summary["sizes"] if r["method"] == "disc"]
    bars = ax.bar(range(4), [r["estimate"] for r in rows], width=0.6, color=DISC,
                  yerr=[[r["estimate"] - r["ci_low"] for r in rows], [r["ci_high"] - r["estimate"] for r in rows]],
                  error_kw={"ecolor": INK, "elinewidth": 2, "capsize": 5})
    for bar, r in zip(bars, rows):
        ax.text(bar.get_x() + bar.get_width() / 2, 0.05, fr(r["estimate"], 2), ha="center", color="white", weight="bold")
    edges = summary["size_edges"]
    ax.set_xticks(range(4), [f"{100 * a:.0f}–{100 * b:.0f} %" for a, b in zip(edges, edges[1:])], fontsize=13)
    ax.set(ylim=(0, 1), xlabel="Surface de la masse dans l’imagette"), ax.set_title("Dice moyen du disque")
    ax.yaxis.set_major_formatter(comma(1)), ax.grid(axis="y"), ax.set_axisbelow(True)
    save(fig, "09_disque_par_taille")

    # 10 - disc and off-centre windows
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.95))
    fig.subplots_adjust(0.004, 0.01, 0.996, 0.87, wspace=0.05)
    for ax, s, item in zip(axes, SHIFTS, info["shift_example"]):
        picture(ax, data[f"shift_image_{s}"], f"{100 * item['shift']:.0f} % : Dice {fr(item['disc_dice'])}",
                [(data[f"shift_mask_{s}"], TRUTH), (data["disc"], DISC)])
    save(fig, "10_disque_decale")

    # 11 - main comparison
    order = ("unet", "forest_b", "disc", "forest_a")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.1, 4.5), width_ratios=[1.25, 1], sharey=True)
    fig.subplots_adjust(0.205, 0.15, 0.985, 0.91, wspace=0.14)
    for y, n in enumerate(order[::-1]):
        row = score["mean_dice_lesion", n]
        whisker(left, row, y, COLOR[n], filled=n != "forest_a")
        left.text(row["estimate"], y + 0.23, fr(row["estimate"]), ha="center", weight="bold", fontsize=17)
    left.set_yticks(range(4), [LABEL[n] for n in order[::-1]])
    left.tick_params(axis="y", length=0, labelcolor=INK)
    left.set(xlim=(0.45, 0.9), ylim=(-0.5, 3.6), xlabel="Dice moyen, intervalle à 95 %"), left.set_title("Moyenne")
    boxes = right.boxplot([data[f"dice_{n}"] for n in order[::-1]], positions=range(4), vert=False, widths=0.5,
                          patch_artist=True, showfliers=True, manage_ticks=False,
                          flierprops={"marker": "o", "ms": 4, "mfc": MUTED, "mec": "none", "alpha": 0.5},
                          medianprops={"color": INK, "lw": 2.5}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    for patch, n in zip(boxes["boxes"], order[::-1]):
        patch.set(facecolor="white" if n == "forest_a" else COLOR[n], edgecolor=COLOR[n], linewidth=2, alpha=0.85)
    right.set(xlim=(-0.02, 1.02), xlabel="Dice de chaque masse (n = 270)"), right.set_title("Répartition")
    right.tick_params(axis="y", length=0)
    for ax in (left, right):
        ax.xaxis.set_major_formatter(comma(1)), ax.grid(axis="x"), ax.set_axisbelow(True), ax.spines["left"].set_visible(False)
    save(fig, "11_performance_dice")

    # 12 - paired differences and background errors
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.1, 4.3), width_ratios=[1.15, 1])
    fig.subplots_adjust(0.175, 0.16, 0.95, 0.9, wspace=0.62)
    pairs = (("unet - disc", "U-Net − disque", UNET), ("unet - forest_b", "U-Net − forêt B", UNET),
             ("forest_b - disc", "Forêt B − disque", FOREST))
    for y, (key, _, color) in enumerate(pairs[::-1]):
        row = diff["mean_dice_lesion", key]
        whisker(left, row, y, color)
        left.text(row["estimate"], y + 0.2, fr(row["estimate"], 3, True), ha="center", weight="bold", fontsize=17)
    left.axvline(0, color=INK, lw=2)
    left.set_yticks(range(3), [p[1] for p in pairs[::-1]]), left.tick_params(axis="y", length=0, labelcolor=INK)
    left.set(xlim=(-0.02, 0.13), ylim=(-0.5, 2.6), xlabel="Écart de Dice, intervalle à 95 %")
    left.set_title("Écarts sur les mêmes masses")
    left.set_xticks([0, 0.05, 0.1])
    left.xaxis.set_major_formatter(comma(2)), left.grid(axis="x"), left.spines["left"].set_visible(False)
    area =summary["background_area_percent"]
    for y, n in enumerate(order[::-1]):
        row = area[n]
        right.barh(y, row["estimate"], height=0.5, color="white" if n == "forest_a" else COLOR[n], edgecolor=COLOR[n], lw=2)
        if row["ci_high"] - row["ci_low"] > 1e-9:
            right.plot([row["ci_low"], row["ci_high"]], [y, y], color=INK, lw=2)
        right.text(row["ci_high"] + 0.6, y, f"{fr(row['estimate'], 1)} %", va="center", weight="bold")
    right.set_yticks(range(4), [LABEL[n].split(" (")[0] for n in order[::-1]])
    right.tick_params(axis="y", length=0, labelcolor=INK)
    right.set(xlim=(0, 28), xlabel="Part de la surface (%)"), right.set_title("Fond colorié à tort")
    right.grid(axis="x"), right.set_axisbelow(True)
    save(fig, "12_ecarts_et_fond")

    # 13 - size and off-centre windows
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.1, 4.5), sharey=True)
    fig.subplots_adjust(0.065, 0.28, 0.99, 0.91, wspace=0.07)
    offsets = {"unet": -0.12, "forest_b": -0.04, "disc": 0.04, "forest_a": 0.12}
    for n in order:
        for ax, rows, scale in ((left, [r for r in summary["sizes"] if r["method"] == n], 1.0),
                                (right, [r for r in summary["shifts"] if r["method"] == n], 0.6)):
            xs = np.arange(len(rows)) + scale * offsets[n]
            ax.errorbar(xs, [r["estimate"] for r in rows],
                        yerr=[[r["estimate"] - r["ci_low"] for r in rows], [r["ci_high"] - r["estimate"] for r in rows]],
                        color=COLOR[n], lw=3, elinewidth=2, ms=10, marker={"unet": "o", "forest_b": "s", "disc": "D", "forest_a": "s"}[n],
                        mfc="white" if n == "forest_a" else COLOR[n], mew=2, ls="--" if n == "forest_a" else "-", label=LABEL[n])
    left.set_xticks(range(4), [f"{100 * a:.0f}–{100 * b:.0f} %" for a, b in zip(edges, edges[1:])])
    left.set(xlabel="Surface de la masse dans l’imagette", ylabel="Dice moyen", ylim=(0.35, 0.95)), left.set_title("Selon la taille")
    right.set_xticks(range(3), ["0 %", "10 %", "20 %"])
    right.set(xlabel="Décalage de la fenêtre"), right.set_title("Selon le décalage (exploratoire)")
    for ax in (left, right):
        ax.yaxis.set_major_formatter(comma(1)), ax.grid(axis="y"), ax.set_axisbelow(True)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, columnspacing=1.6)
    save(fig, "13_taille_et_decalage")

    # 15 - reproducibility checks
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 4.1))
    fig.subplots_adjust(0.065, 0.19, 0.985, 0.89, wspace=0.3)
    axes[0].plot([0, 1], [0, 1], color=GRID, lw=2, zorder=1)
    axes[0].scatter(points["unet_kaggle"], points["unet_pc"], s=26, color=UNET, alpha=0.5, edgecolors="none", zorder=2)
    axes[0].set(xlabel="Dice sur Kaggle", ylabel="Dice sur notre PC"), axes[0].set_title("U-Net : inférence refaite")
    axes[1].plot([0, 1], [0, 1], color=GRID, lw=2, zorder=1)
    for n, marker in (("forest_b", "o"), ("forest_a", "s")):
        axes[1].scatter(points[f"{n}_saved"], points[f"{n}_refit"], s=22, marker=marker, alpha=0.5, zorder=2, linewidths=1,
                        facecolors=FOREST if n == "forest_b" else "none", edgecolors="none" if n == "forest_b" else FOREST,
                        label=LABEL[n].split(" (")[0])
    axes[1].legend(loc="lower right", handletextpad=0.2, fontsize=14)
    axes[1].set(xlabel="Probabilité enregistrée", ylabel="Après réentraînement"), axes[1].set_title("Forêts : réentraînées")
    radii = np.arange(1, points["disc_saved"].size + 1)
    axes[2].plot(radii, points["disc_saved"], color="#BDB0EA", lw=9, label="enregistrée")
    axes[2].plot(radii, points["disc_refit"], color=DISC, lw=2.5, ls="--", label="recalculée")
    axes[2].axvline(repro["disc"]["radius_refit"], color=MUTED, lw=1.5, ls=":")
    axes[2].text(repro["disc"]["radius_refit"] + 8, 0.06, f"{repro['disc']['radius_refit']} px", color=MUTED)
    axes[2].legend(loc="upper right", fontsize=13, borderaxespad=0)
    axes[2].set(xlabel="Rayon (px)", ylabel="Dice (entraînement)", ylim=(0, 1.05)), axes[2].set_title("Disque : rayon recalculé")
    for ax in axes[:2]:
        ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03)), ax.xaxis.set_major_formatter(comma(1))
    for ax in axes:
        ax.yaxis.set_major_formatter(comma(1))
    save(fig, "15_controles_reproductibilite")
    print("figures written:", *sorted(p.name for p in FIGS.glob("*.png")), sep="\n  ")


def has_matplotlib(python: str) -> bool:
    command = [python, "-I", "-c", "import matplotlib, numpy"]
    return subprocess.run(command, capture_output=True, check=False).returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    STATS.mkdir(exist_ok=True), FIGS.mkdir(exist_ok=True)
    if args.figures_only:
        draw()
        return
    compute(args.refit)
    candidates = [os.environ.get("STATS_PLOT_PYTHON"), sys.executable, shutil.which("python"), shutil.which("python3"),
                  *map(str, Path(os.environ.get("LOCALAPPDATA", ".")).glob("Python/pythoncore-*/python.exe"))]
    for python in filter(None, candidates):
        if Path(python).is_file() and has_matplotlib(python):
            subprocess.run([python, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--figures-only"], check=True)
            return
    raise SystemExit("no Python with numpy and matplotlib found: set STATS_PLOT_PYTHON, then use --figures-only")


if __name__ == "__main__":
    main()
