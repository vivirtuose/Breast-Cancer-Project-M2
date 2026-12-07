"""Pixel-wise random forests, trained on sampled pixels and applied to whole patches.

Forests A and B share everything (patches, sampled pixels, folds, hyperparameters, seed) except
the distance to the patch centre, which only B can read.

Pixels are drawn uniformly inside each patch, so the training set keeps the natural proportion of
lesion pixels. Because that proportion is low, a 0.5 cut-off can hide a useful forest. Each
variant therefore gets the threshold with the best lesion Dice on out-of-fold training patients.
Validation patients never take part in that choice.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from cbis_ddsm.data.patches import PatchRecord
from cbis_ddsm.evaluation.metrics import dice_score, threshold_probabilities

from .common import load_image, load_mask
from .features import ALL_FEATURES, VARIANTS, pixel_features

# Finer below 0.05: lesion pixels are rare, so a weak forest has its best threshold near zero.
THRESHOLDS = (0.01, 0.02, 0.03, 0.04) + tuple(round(0.05 * step, 2) for step in range(1, 20))


@dataclass(frozen=True)
class ForestConfig:
    pixels_per_patch: int = 1000
    n_estimators: int = 100
    max_depth: int = 20
    min_samples_leaf: int = 20
    max_samples: float = 0.25
    n_folds: int = 3
    tuning_patches: int = 90
    seed: int = 0
    n_jobs: int = -1


@dataclass(frozen=True)
class PixelSample:
    features: np.ndarray  # (n_pixels, len(ALL_FEATURES)), float32
    labels: np.ndarray  # (n_pixels,), bool
    patients: np.ndarray  # (n_pixels,), patient id of each pixel


def sample_pixels(patch_root: Path | str, records: Sequence[PatchRecord], cfg: ForestConfig) -> PixelSample:
    """Draw up to `cfg.pixels_per_patch` pixels, uniformly and without replacement, per patch.

    Each patch has its own generator, seeded from `(seed, patch_id)`, so its pixels do not depend
    on which other patches are loaded.
    """
    features, labels, patients = [], [], []
    for position, record in enumerate(records):
        patch_features = pixel_features(load_image(patch_root, record))
        patch_labels = load_mask(patch_root, record).ravel()
        rng = np.random.default_rng([cfg.seed, zlib.crc32(record.patch_id.encode("utf-8"))])
        count = min(cfg.pixels_per_patch, patch_labels.size)
        chosen = rng.choice(patch_labels.size, size=count, replace=False)
        features.append(patch_features[chosen])
        labels.append(patch_labels[chosen])
        patients.append(np.full(count, record.patient_id))
        if (position + 1) % 250 == 0:
            print(f"  sampled {position + 1}/{len(records)} training patches", flush=True)
    return PixelSample(np.concatenate(features), np.concatenate(labels), np.concatenate(patients))


def fit_forest(features: np.ndarray, labels: np.ndarray, variant: str, cfg: ForestConfig) -> RandomForestClassifier:
    """Fit one variant on the columns it is allowed to read.

    Raises:
        ValueError: If the pixels are all lesion or all background.
    """
    if labels.all() or not labels.any():
        raise ValueError("random forest training needs both lesion and background pixels")
    forest = RandomForestClassifier(
        n_estimators=cfg.n_estimators, max_depth=cfg.max_depth, min_samples_leaf=cfg.min_samples_leaf,
        max_features="sqrt", max_samples=cfg.max_samples, random_state=cfg.seed, n_jobs=cfg.n_jobs,
    )
    return forest.fit(features[:, : VARIANTS[variant]], labels)


def predict_probability(
    forest: RandomForestClassifier, features: np.ndarray, variant: str, shape: tuple[int, int],
) -> np.ndarray:
    """Lesion probability map of one patch.

    Trees are summed in thread order, which changes the last bits from run to run; rounding keeps
    the thresholded mask reproducible.
    """
    probability = forest.predict_proba(features[:, : VARIANTS[variant]])[:, 1]
    return np.round(probability, 6).reshape(shape)


def select_tuning_records(records: Sequence[PatchRecord], cfg: ForestConfig) -> list[PatchRecord]:
    """Random subset of training lesion patches used to choose the thresholds."""
    lesions = [record for record in records if record.kind == "lesion"]
    if not lesions:
        raise ValueError("no training lesion patch to choose a threshold on")
    rng = np.random.default_rng(cfg.seed)
    chosen = rng.choice(len(lesions), size=min(cfg.tuning_patches, len(lesions)), replace=False)
    return [lesions[index] for index in sorted(chosen)]


def tune_thresholds(
    patch_root: Path | str, records: Sequence[PatchRecord], sample: PixelSample, cfg: ForestConfig,
) -> dict[str, np.ndarray]:
    """Out-of-fold mean lesion Dice of each variant at each value of `THRESHOLDS`.

    Folds group patients, so a tuning patch is always scored by forests that never saw its
    patient. Dice is computed on whole patches, as in the final evaluation.
    """
    tuning = select_tuning_records(records, cfg)
    scores: dict[str, list[list[float]]] = {variant: [] for variant in VARIANTS}
    folds = GroupKFold(n_splits=cfg.n_folds).split(sample.features, sample.labels, sample.patients)
    for fold, (fit_index, held_out_index) in enumerate(folds):
        held_out = set(sample.patients[held_out_index])
        fold_records = [record for record in tuning if record.patient_id in held_out]
        if not fold_records:
            continue
        fit_features, fit_labels = sample.features[fit_index], sample.labels[fit_index]
        forests = {variant: fit_forest(fit_features, fit_labels, variant, cfg) for variant in VARIANTS}
        for record in fold_records:
            mask = load_mask(patch_root, record)
            features = pixel_features(load_image(patch_root, record))
            for variant, forest in forests.items():
                probability = predict_probability(forest, features, variant, mask.shape)
                scores[variant].append(
                    [dice_score(threshold_probabilities(probability, t), mask) for t in THRESHOLDS]
                )
        print(f"  threshold fold {fold + 1}/{cfg.n_folds}: {len(fold_records)} patches scored", flush=True)
    return {variant: np.mean(values, axis=0) for variant, values in scores.items()}


def best_threshold(mean_dice: np.ndarray) -> float:
    """Threshold with the highest mean Dice (the lowest one on a tie)."""
    return THRESHOLDS[int(np.argmax(mean_dice))]


def feature_importances(forest: RandomForestClassifier, variant: str) -> dict[str, float]:
    """Impurity importances, highest first. Correlated features share them: not causal evidence."""
    names = ALL_FEATURES[: VARIANTS[variant]]
    pairs = sorted(zip(names, forest.feature_importances_), key=lambda pair: -pair[1])
    return {name: round(float(value), 6) for name, value in pairs}
