"""Patient-level bootstrap for scores computed on the same validation patches.

Implements docs/PROTOCOLE.md, "Comparaison de réglages": patients are resampled with replacement,
means are recomputed over all their patches, and two methods are compared on the same draws.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping

import numpy as np

METRICS = ("mean_dice_lesion", "mean_iou_lesion", "background_false_positive_rate")


def read_metrics(path: Path | str) -> dict[str, dict[str, str]]:
    """Read a `val_metrics.csv` file, keyed by patch id."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    by_patch = {row["patch_id"]: row for row in rows}
    if not rows or len(by_patch) != len(rows):
        raise ValueError(f"{path}: empty file or duplicated patch_id")
    return by_patch


def check_same_patches(methods: Mapping[str, Mapping[str, Mapping[str, str]]]) -> None:
    """Refuse to pair methods that were not scored on exactly the same patches and masks."""
    def identity(rows: Mapping[str, Mapping[str, str]]) -> dict[str, tuple[str, ...]]:
        return {key: (r["patient_id"], r["kind"], r["lesion_pixels"]) for key, r in rows.items()}

    names = list(methods)
    reference = identity(methods[names[0]])
    for name in names[1:]:
        if identity(methods[name]) != reference:
            raise ValueError(f"{name} and {names[0]} were not scored on the same patches")


def _patch_value(row: Mapping[str, str], metric: str) -> float | None:
    """Contribution of one patch to `metric`, or None when the metric ignores this kind of patch."""
    if metric == "background_false_positive_rate":
        return float(int(row["predicted_pixels"]) > 0) if row["kind"] == "background" else None
    if row["kind"] != "lesion":
        return None
    return float(row["dice" if metric == "mean_dice_lesion" else "iou"])


def _interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def compare(
    methods: Mapping[str, Mapping[str, Mapping[str, str]]], n_boot: int = 2000, seed: int = 0,
) -> tuple[list[dict], list[dict]]:
    """Return (per-method rows, paired-difference rows), each with a 95 % percentile interval.

    Differences are "later minus earlier" in the order of `methods`. A metric that no patch
    contributes to is left out.
    """
    check_same_patches(methods)
    names = list(methods)
    first = methods[names[0]]
    patients = sorted({row["patient_id"] for row in first.values()})
    patient_index = {patient: index for index, patient in enumerate(patients)}
    draws = np.random.default_rng(seed).integers(0, len(patients), size=(n_boot, len(patients)))

    scores, differences = [], []
    for metric in METRICS:
        estimates: dict[str, float] = {}
        replicates: dict[str, np.ndarray] = {}
        n_patches = 0
        for name in names:
            totals, counts = np.zeros(len(patients)), np.zeros(len(patients))
            # Iterate in one shared order so identical scores give exactly identical sums.
            for patch_id in first:
                value = _patch_value(methods[name][patch_id], metric)
                if value is not None:
                    index = patient_index[first[patch_id]["patient_id"]]
                    totals[index] += value
                    counts[index] += 1
            n_patches = int(counts.sum())
            if n_patches == 0:
                break
            estimates[name] = float(totals.sum() / n_patches)
            drawn = counts[draws].sum(axis=1)
            replicates[name] = np.divide(
                totals[draws].sum(axis=1), drawn, out=np.full(n_boot, np.nan), where=drawn > 0,
            )
        if n_patches == 0:
            continue

        for name in names:
            low, high = _interval(replicates[name])
            scores.append({
                "metric": metric, "method": name, "n_patches": n_patches, "estimate": estimates[name],
                "ci_low": low, "ci_high": high,
            })
        for earlier_index, earlier in enumerate(names):
            for later in names[earlier_index + 1:]:
                low, high = _interval(replicates[later] - replicates[earlier])
                differences.append({
                    "metric": metric, "difference": f"{later} - {earlier}",
                    "estimate": estimates[later] - estimates[earlier], "ci_low": low, "ci_high": high,
                    "ci_excludes_zero": bool(low > 0 or high < 0),
                })
    return scores, differences
