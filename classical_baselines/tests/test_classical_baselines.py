"""Synthetic, CPU-only checks of the classical baselines."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from cbis_ddsm.data.dataset import make_fake_patch_dir
from cbis_ddsm.data.patches import read_patch_index, write_patch_index
from cbis_ddsm.evaluation.metrics import dice_score
from classical_baselines import common, forest as forest_module
from classical_baselines.bootstrap import compare
from classical_baselines.disc import dice_by_radius, disc_mask, fit_radius
from classical_baselines.features import ALL_FEATURES, APPEARANCE_FEATURES, VARIANTS, pixel_features
from classical_baselines.forest import (
    ForestConfig, fit_forest, predict_probability, sample_pixels, select_tuning_records, tune_thresholds,
)

PACKAGE_DIR = Path(__file__).resolve().parents[1]
SMALL = ForestConfig(
    pixels_per_patch=200, n_estimators=10, max_depth=8, min_samples_leaf=5, max_samples=0.5,
    n_folds=2, tuning_patches=4, n_jobs=1,
)


@pytest.fixture
def patch_root(tmp_path: Path) -> Path:
    # Coprime cycle lengths: every partition gets both lesion and background patches.
    return make_fake_patch_dir(
        tmp_path / "patches", n=24, size=64,
        partitions=("train", "val"), kinds=("lesion", "lesion", "background"),
    )


def _rewrite_index(root: Path, change) -> None:
    records = read_patch_index(root / "index.csv")
    write_patch_index([change(i, record) for i, record in enumerate(records)], root / "index.csv")


# --- shared loading and scoring -------------------------------------------------------------

def test_metrics_schema_matches_unet_predictions():
    from cbis_ddsm.inference.predict import METRICS_FIELDS

    assert common.METRICS_FIELDS == METRICS_FIELDS


def test_load_partitions_never_returns_test_patches(tmp_path):
    root = make_fake_patch_dir(tmp_path / "p", n=9, size=32, partitions=("train", "val", "test"))
    train, val = common.load_partitions(root)
    assert {r.partition for r in train} == {"train"}
    assert {r.partition for r in val} == {"val"}


def test_load_partitions_rejects_shared_patient(patch_root):
    _rewrite_index(patch_root, lambda i, r: replace(r, patient_id="SAME") if i < 2 else r)
    with pytest.raises(ValueError, match="both train and val"):
        common.load_partitions(patch_root)


def test_make_method_dir_refuses_existing_results(tmp_path):
    path = common.make_method_dir(tmp_path, "disc")
    common.make_method_dir(tmp_path, "disc")  # still empty: a failed run can be retried
    (path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="already holds results"):
        common.make_method_dir(tmp_path, "disc")


def test_outputs_inside_the_repository_are_refused():
    from classical_baselines import REPO_ROOT

    target = REPO_ROOT / "experiments" / "must_not_exist"
    with pytest.raises(ValueError, match="inside the repository"):
        common.make_method_dir(target, "disc")
    assert not target.exists()


def test_rebuild_refuses_test_patches(tmp_path):
    from classical_baselines.rebuild_patches import rebuild

    root = make_fake_patch_dir(tmp_path / "p", n=3, size=32, partitions=("train", "val", "test"))
    with pytest.raises(ValueError, match="sealed"):
        rebuild(root / "index.csv", tmp_path, tmp_path / "unused.csv", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_evaluate_matches_unet_evaluation(patch_root, tmp_path, monkeypatch):
    """The same predictions must give the same files through both evaluation paths."""
    from cbis_ddsm.inference import predict as unet

    def fake_predictions(model, dataset, device, batch_size=8):
        for index, record in enumerate(dataset.records):
            image, mask = dataset[index]
            yield record, image[0].numpy(), mask[0].numpy() >= 0.5, (image[0].numpy() >= 0.5).astype(np.float32)

    monkeypatch.setattr(unet, "load_checkpoint", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(unet, "predict_dataset", fake_predictions)
    unet.evaluate_patches(tmp_path / "unet", patch_root, "val", device="cpu")

    _, val = common.load_partitions(patch_root)
    figures = tmp_path / "ours" / "figures"
    scorer = common.evaluate(patch_root, val, lambda image: {"x": image >= 0.5}, {"x": figures})["x"]
    scorer.write(tmp_path / "ours" / "predictions")

    for name in ("val_metrics.csv", "val_summary.json"):
        ours = (tmp_path / "ours" / "predictions" / name).read_bytes()
        assert ours == (tmp_path / "unet" / "predictions" / name).read_bytes()
    assert {p.name for p in figures.iterdir()} == {
        p.name for p in (tmp_path / "unet" / "figures").iterdir()
    }


# --- centred disc ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [32, 33])
def test_dice_by_radius_matches_direct_computation(size):
    mask = np.zeros((size, size), dtype=bool)
    mask[5:20, 8:25] = True
    curve = dice_by_radius(mask)
    direct = [dice_score(disc_mask(mask.shape, r), mask) for r in range(1, curve.size + 1)]
    np.testing.assert_allclose(curve, direct)
    assert disc_mask(mask.shape, curve.size).all()


def test_dice_by_radius_rejects_empty_mask():
    with pytest.raises(ValueError, match="non-empty"):
        dice_by_radius(np.zeros((8, 8), dtype=bool))


def test_fit_radius_recovers_a_centred_disc(patch_root):
    train, _ = common.load_partitions(patch_root)
    for record in train:
        if record.kind == "lesion":
            mask = disc_mask((64, 64), 13).astype(np.uint8) * 255
            cv2.imwrite(str(patch_root / record.mask_file), mask)
    radius, curve = fit_radius(patch_root, train)
    assert radius == 13
    assert curve[radius - 1] == pytest.approx(1.0)


# --- features -------------------------------------------------------------------------------

def test_only_the_last_feature_is_positional():
    assert VARIANTS == {"forest_a": len(APPEARANCE_FEATURES), "forest_b": len(ALL_FEATURES)}
    assert ALL_FEATURES[:-1] == APPEARANCE_FEATURES
    features = pixel_features(np.full((32, 32), 0.4, dtype=np.float32))
    assert features.shape == (32 * 32, len(ALL_FEATURES))
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    # On a uniform image nothing but position can tell two pixels apart.
    assert np.ptp(features[:, :-1], axis=0).max() < 1e-2
    assert np.ptp(features[:, -1]) > 1


def test_appearance_features_follow_the_content():
    """Moving the content moves appearance features with it, away from the borders."""
    rng = np.random.default_rng(0)
    blob = cv2.GaussianBlur(rng.random((40, 40)).astype(np.float32), (0, 0), 1)
    images = []
    for offset in (130, 150):
        image = np.zeros((320, 320), dtype=np.float32)
        image[offset:offset + 40, offset:offset + 40] = blob
        images.append(pixel_features(image).reshape(320, 320, -1))
    first, second = images[0][130:170, 130:170], images[1][150:190, 150:190]
    np.testing.assert_allclose(first[..., :-1], second[..., :-1], atol=1e-4)
    assert not np.allclose(first[..., -1], second[..., -1])


# --- random forests -------------------------------------------------------------------------

def test_sampling_is_reproducible_and_independent_of_other_patches(patch_root):
    train, _ = common.load_partitions(patch_root)
    full = sample_pixels(patch_root, train, SMALL)
    last = sample_pixels(patch_root, train[-1:], SMALL)
    n = SMALL.pixels_per_patch
    assert full.labels.size == n * len(train)
    np.testing.assert_array_equal(full.features[-n:], last.features)
    np.testing.assert_array_equal(full.labels[-n:], last.labels)
    assert set(full.patients) == {record.patient_id for record in train}


def test_forest_a_ignores_position_and_b_uses_it():
    rng = np.random.default_rng(0)
    features = rng.random((2000, len(ALL_FEATURES))).astype(np.float32)
    labels = features[:, -1] < 0.5  # the label depends on the distance only
    moved = features.copy()
    moved[:, -1] = 1 - moved[:, -1]
    probability = {}
    for variant in VARIANTS:
        model = fit_forest(features, labels, variant, SMALL)
        probability[variant] = [
            predict_probability(model, x, variant, (40, 50)) for x in (features, moved)
        ]
    np.testing.assert_array_equal(*probability["forest_a"])
    assert not np.allclose(*probability["forest_b"])


def test_fit_forest_rejects_a_single_class():
    features = np.zeros((10, len(ALL_FEATURES)), dtype=np.float32)
    with pytest.raises(ValueError, match="both lesion and background"):
        fit_forest(features, np.zeros(10, dtype=bool), "forest_a", SMALL)


def test_threshold_tuning_never_fits_on_the_scored_patients(patch_root, monkeypatch):
    train, _ = common.load_partitions(patch_root)
    # Give each patient two patches, so a split by pixel or by patch would leak.
    train = tuple(replace(r, patient_id=f"P{i // 2}") for i, r in enumerate(train))
    sample = sample_pixels(patch_root, train, SMALL)
    cfg = replace(SMALL, tuning_patches=100)
    patient_of = {row.tobytes(): patient for row, patient in zip(sample.features, sample.patients)}
    record_of_file = {record.image_file: record for record in train}
    fitted, scored = {}, []

    real_fit, real_load = forest_module.fit_forest, forest_module.load_image

    def spy_fit(features, labels, variant, config):
        fitted["patients"] = {patient_of[row.tobytes()] for row in features}
        return real_fit(features, labels, variant, config)

    def spy_load(root, record):
        scored.append(record.patch_id)
        assert record_of_file[record.image_file].patient_id not in fitted["patients"]
        return real_load(root, record)

    monkeypatch.setattr(forest_module, "fit_forest", spy_fit)
    monkeypatch.setattr(forest_module, "load_image", spy_load)
    curves = tune_thresholds(patch_root, train, sample, cfg)

    assert sorted(scored) == sorted(r.patch_id for r in select_tuning_records(train, cfg))
    assert set(curves) == set(VARIANTS)
    assert all(curve.shape == (len(forest_module.THRESHOLDS),) for curve in curves.values())


# --- bootstrap ------------------------------------------------------------------------------

def _rows(dice_by_patch, background_pixels=0):
    rows = {
        f"l{i}": {"patient_id": f"P{i // 2}", "kind": "lesion", "lesion_pixels": "10",
                  "dice": str(value), "iou": str(value), "predicted_pixels": "5"}
        for i, value in enumerate(dice_by_patch)
    }
    rows["b0"] = {"patient_id": "P0", "kind": "background", "lesion_pixels": "0",
                  "dice": "0", "iou": "0", "predicted_pixels": str(background_pixels)}
    return rows


def test_compare_pairs_methods_on_the_same_draws():
    base = np.random.default_rng(1).random(40) * 0.5
    scores, differences = compare({"low": _rows(base), "high": _rows(base + 0.1, 3)}, n_boot=1000)
    dice = {row["method"]: row for row in scores if row["metric"] == "mean_dice_lesion"}
    assert dice["low"]["estimate"] == pytest.approx(base.mean())
    assert dice["low"]["ci_low"] < dice["low"]["estimate"] < dice["low"]["ci_high"]

    # A constant gap has no paired uncertainty, although each score is uncertain on its own.
    gap = next(row for row in differences if row["metric"] == "mean_dice_lesion")
    assert gap["difference"] == "high - low"
    assert gap["ci_low"] == pytest.approx(0.1) and gap["ci_high"] == pytest.approx(0.1)
    assert gap["ci_excludes_zero"]

    rates = {r["method"]: r["estimate"] for r in scores if r["metric"] == "background_false_positive_rate"}
    assert rates == {"low": 0.0, "high": 1.0}


def test_compare_identical_methods_gives_zero():
    rows = _rows(np.linspace(0.1, 0.9, 20))
    _, differences = compare({"x": rows, "y": rows}, n_boot=1000)
    assert all(row["estimate"] == row["ci_low"] == row["ci_high"] == 0 for row in differences)
    assert not any(row["ci_excludes_zero"] for row in differences)


def test_bootstrap_resamples_patients_not_patches():
    """Copying every patch of each patient adds no information, so intervals must not shrink."""
    values = np.random.default_rng(2).random(30)
    single = {f"p{i}": {"patient_id": f"P{i}", "kind": "lesion", "lesion_pixels": "1", "dice": str(v),
                        "iou": str(v), "predicted_pixels": "1"} for i, v in enumerate(values)}
    copied = {f"{key}_{copy}": row for key, row in single.items() for copy in range(5)}
    a = compare({"x": single, "y": single}, n_boot=1000)[0][0]
    b = compare({"x": copied, "y": copied}, n_boot=1000)[0][0]
    assert (a["ci_low"], a["ci_high"]) == pytest.approx((b["ci_low"], b["ci_high"]))


def test_compare_rejects_different_patches():
    other = _rows([0.5, 0.5])
    other["l0"] = {**other["l0"], "lesion_pixels": "99"}
    with pytest.raises(ValueError, match="same patches"):
        compare({"x": _rows([0.5, 0.5]), "y": other})


# --- command lines --------------------------------------------------------------------------

def _run(script: str, *args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PACKAGE_DIR / script), *map(str, args)], capture_output=True, text=True,
    )


def test_command_lines_end_to_end(patch_root, tmp_path):
    forest_options = []
    for name in ("pixels_per_patch", "n_estimators", "max_depth", "min_samples_leaf", "max_samples",
                 "n_folds", "tuning_patches", "n_jobs"):
        forest_options += [f"--{name.replace('_', '-')}", getattr(SMALL, name)]

    outputs = [tmp_path / "first", tmp_path / "second"]
    for out in outputs:
        for script, options in (("run_disc.py", []), ("run_forest.py", forest_options)):
            result = _run(script, "--patch-root", patch_root, "--output-dir", out, *options)
            assert result.returncode == 0, result.stderr

    _, val = common.load_partitions(patch_root)
    for predictions in (
        "disc/predictions", "forest_a/predictions", "forest_b/predictions",
        "forest_a/predictions_tau_050", "forest_b/predictions_tau_050",
    ):
        first, second = ((out / predictions / "val_metrics.csv").read_bytes() for out in outputs)
        assert first == second, f"{predictions} is not reproducible"
        with (outputs[0] / predictions / "val_metrics.csv").open(newline="") as handle:
            assert [row["patch_id"] for row in csv.DictReader(handle)] == [r.patch_id for r in val]
    disc = json.loads((outputs[0] / "disc/predictions/val_summary.json").read_text())
    assert disc["background_false_positive_rate"] == 1.0  # by construction

    config_a = json.loads((outputs[0] / "forest_a/config.json").read_text())
    config_b = json.loads((outputs[0] / "forest_b/config.json").read_text())
    assert config_a["forest"] == config_b["forest"]
    assert set(config_b["features"]) - set(config_a["features"]) == {"center_distance"}

    methods = []
    for name in ("disc", "forest_a", "forest_b"):
        methods += ["--method", f"{name}={outputs[0] / name / 'predictions' / 'val_metrics.csv'}"]
    result = _run("compare.py", "--output-dir", tmp_path / "cmp", "--n-boot", 1000, *methods)
    assert result.returncode == 0, result.stderr
    assert "forest_b - forest_a" in (tmp_path / "cmp" / "differences.csv").read_text()

    again = _run("run_disc.py", "--patch-root", patch_root, "--output-dir", outputs[0])
    assert again.returncode != 0 and "already holds results" in again.stderr
