"""Centred disc: the same disc on every patch, whatever the image shows.

Lesion patches are centred on the true lesion, so this position-only prediction already scores
above zero. Its Dice measures how much of a model's Dice the patch geometry gives away.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from cbis_ddsm.data.patches import PatchRecord

from .common import center_distance, load_mask


def disc_mask(shape: tuple[int, int], radius: int) -> np.ndarray:
    """Pixels whose centre is at most `radius` pixels from the patch centre."""
    return center_distance(shape) <= radius


def dice_by_radius(mask: np.ndarray) -> np.ndarray:
    """Dice of the centred disc for every integer radius, from 1 to the patch corner.

    Entry `i` is the Dice at radius `i + 1`. Each pixel enters the disc at radius
    `ceil(distance)`, so cumulative counts give every radius in a single pass.

    Raises:
        ValueError: If `mask` is empty, for which no radius is better than another.
    """
    if not mask.any():
        raise ValueError("dice_by_radius requires a non-empty mask")
    entry_radius = np.ceil(center_distance(mask.shape)).astype(np.int64)
    n_bins = int(entry_radius.max()) + 1
    disc_area = np.cumsum(np.bincount(entry_radius.ravel(), minlength=n_bins))
    overlap = np.cumsum(np.bincount(entry_radius[mask], minlength=n_bins))
    return (2 * overlap / (disc_area + mask.sum()))[1:]


def fit_radius(patch_root: Path | str, records: Sequence[PatchRecord]) -> tuple[int, np.ndarray]:
    """Radius with the highest mean Dice over the lesion patches of `records` (training only).

    Returns the radius (the smallest one on a tie) and the mean Dice at each radius from 1 up.

    Raises:
        ValueError: If there is no usable lesion patch, or if patch sizes differ.
    """
    curves = []
    for record in records:
        if record.kind != "lesion":
            continue
        curves.append(dice_by_radius(load_mask(patch_root, record)))
    if not curves:
        raise ValueError("no lesion patch to fit the disc radius on")
    if len({curve.size for curve in curves}) > 1:
        raise ValueError("all patches must have the same size to share one radius")
    mean_dice = np.mean(curves, axis=0)
    return int(np.argmax(mean_dice)) + 1, mean_dice
