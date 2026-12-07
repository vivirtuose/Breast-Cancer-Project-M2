"""Patch loading and scoring shared by every baseline.

The metrics CSV and summary JSON follow `cbis_ddsm.inference.predict.evaluate_patches` exactly, so
a baseline and a U-Net run can be compared file to file. That module is not imported because it
pulls in torch and segmentation-models-pytorch, which a CPU-only baseline does not need; a test
checks that both schemas stay identical.

Only the `train` and `val` partitions can be loaded: the reserved test set stays sealed.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import cv2
import numpy as np

from cbis_ddsm.data.patches import PatchRecord, read_patch_index
from cbis_ddsm.evaluation.metrics import dice_score, iou_score
from cbis_ddsm.evaluation.overlays import make_overlay

from . import REPO_ROOT

METRICS_FIELDS = ("patch_id", "patient_id", "kind", "lesion_pixels", "dice", "iou", "predicted_pixels")


def load_partitions(patch_root: Path | str) -> tuple[tuple[PatchRecord, ...], tuple[PatchRecord, ...]]:
    """Return the (train, val) records of a patch index.

    Raises:
        ValueError: If either partition is empty, or if a patient appears in both.
    """
    records = read_patch_index(Path(patch_root) / "index.csv")
    train = tuple(record for record in records if record.partition == "train")
    val = tuple(record for record in records if record.partition == "val")
    if not train or not val:
        raise ValueError(f"{patch_root}: need train and val patches, found {len(train)} and {len(val)}")
    shared = {record.patient_id for record in train} & {record.patient_id for record in val}
    if shared:
        raise ValueError(f"{len(shared)} patient(s) are in both train and val, e.g. {min(shared)}")
    return train, val


def load_image(patch_root: Path | str, record: PatchRecord) -> np.ndarray:
    """Read a patch as float32 in [0, 1], like `PatchDataset`."""
    image = cv2.imread(str(Path(patch_root) / record.image_file), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"unreadable patch image: {record.image_file}")
    return image.astype(np.float32) / 255.0


def load_mask(patch_root: Path | str, record: PatchRecord) -> np.ndarray:
    """Read a patch mask as booleans, with the same `>= 128` rule as `PatchDataset`."""
    mask = cv2.imread(str(Path(patch_root) / record.mask_file), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"unreadable patch mask: {record.mask_file}")
    return mask >= 128


def center_distance(shape: tuple[int, int]) -> np.ndarray:
    """Distance in pixels from each pixel centre to the patch centre."""
    height, width = shape
    ys = np.arange(height, dtype=np.float64) - (height - 1) / 2
    xs = np.arange(width, dtype=np.float64) - (width - 1) / 2
    return np.hypot(ys[:, None], xs[None, :])


def sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def require_outside_repo(path: Path | str) -> Path:
    """Return `path`, refusing any location inside the project repository."""
    if Path(path).resolve().is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(f"{path} is inside the repository {REPO_ROOT}; write somewhere else")
    return Path(path)


def make_method_dir(output_dir: Path | str, name: str) -> Path:
    """Create `output_dir/name`, refusing to mix new results with those of an earlier run."""
    path = require_outside_repo(output_dir) / name
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"{path} already holds results; choose another --output-dir")
    path.mkdir(parents=True, exist_ok=True)
    return path


class PatchScorer:
    """Accumulates per-patch scores, then writes them with the U-Net's output schema."""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []
        self._dice: list[float] = []
        self._iou: list[float] = []
        self._background_hits: list[bool] = []

    def add(self, record: PatchRecord, mask: np.ndarray, prediction: np.ndarray) -> float:
        """Score one binary prediction and return its Dice."""
        dice, iou = dice_score(prediction, mask), iou_score(prediction, mask)
        predicted_pixels = int(prediction.sum())
        self.rows.append({
            "patch_id": record.patch_id,
            "patient_id": record.patient_id,
            "kind": record.kind,
            "lesion_pixels": record.lesion_pixels,
            "dice": f"{dice:.6f}",
            "iou": f"{iou:.6f}",
            "predicted_pixels": predicted_pixels,
        })
        if record.kind == "lesion":
            self._dice.append(dice)
            self._iou.append(iou)
        elif record.kind == "background":
            self._background_hits.append(predicted_pixels > 0)
        return dice

    def summary(self) -> dict[str, object]:
        return {
            "n_patches": len(self.rows),
            "mean_dice_lesion": float(np.mean(self._dice)) if self._dice else None,
            "mean_iou_lesion": float(np.mean(self._iou)) if self._iou else None,
            "background_false_positive_rate": (
                float(np.mean(self._background_hits)) if self._background_hits else None
            ),
        }

    def write(self, predictions_dir: Path) -> dict[str, object]:
        """Write `val_metrics.csv` and `val_summary.json`; return the summary."""
        predictions_dir.mkdir(parents=True, exist_ok=True)
        with (predictions_dir / "val_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRICS_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        summary = self.summary()
        write_json(predictions_dir / "val_summary.json", summary)
        return summary


def evaluate(
    patch_root: Path | str,
    records: Sequence[PatchRecord],
    predict: Callable[[np.ndarray], Mapping[str, np.ndarray]],
    figure_dirs: Mapping[str, Path],
    n_figures: int = 8,
) -> dict[str, PatchScorer]:
    """Score one or several binary predictions per patch.

    `predict` maps an image to `{output name: boolean mask}`, so one expensive pass can feed
    several methods or thresholds. Outputs named in `figure_dirs` also get overlays of the first
    `n_figures` lesion patches, the same patches as the U-Net figures.
    """
    scorers: dict[str, PatchScorer] = {}
    n_lesions = 0
    for record in records:
        image, mask = load_image(patch_root, record), load_mask(patch_root, record)
        draw = record.kind == "lesion" and n_lesions < n_figures
        n_lesions += record.kind == "lesion"
        for name, prediction in predict(image).items():
            dice = scorers.setdefault(name, PatchScorer()).add(record, mask, prediction)
            if draw and name in figure_dirs:
                figure_dirs[name].mkdir(parents=True, exist_ok=True)
                panel = make_overlay(image, mask, prediction, f"{record.patch_id} dice={dice:.3f}")
                cv2.imwrite(str(figure_dirs[name] / f"{record.patch_id}.png"), panel)
    return scorers
