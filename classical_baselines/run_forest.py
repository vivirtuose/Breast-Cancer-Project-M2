"""Train random forests A (appearance) and B (appearance + centre distance); score them on validation.

Each variant is written twice: `predictions/` uses the threshold chosen on training patients (main
result), `predictions_tau_050/` uses the fixed 0.5 threshold of the U-Net (sensitivity check).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import classical_baselines  # noqa: E402,F401  (must come first: locates the repository)

import sklearn  # noqa: E402

from cbis_ddsm.evaluation.metrics import threshold_probabilities  # noqa: E402
from classical_baselines.common import (  # noqa: E402
    evaluate, load_partitions, make_method_dir, sha256_file, write_json,
)
from classical_baselines.features import ALL_FEATURES, VARIANTS, pixel_features  # noqa: E402
from classical_baselines.forest import (  # noqa: E402
    THRESHOLDS, ForestConfig, best_threshold, feature_importances, fit_forest, predict_probability,
    sample_pixels, tune_thresholds,
)

FIXED_THRESHOLD = 0.5


def run(patch_root: Path, output_dir: Path, cfg: ForestConfig, n_figures: int = 8) -> dict[str, dict]:
    """Run both variants and return their main summaries."""
    train, val = load_partitions(patch_root)
    method_dirs = {variant: make_method_dir(output_dir, variant) for variant in VARIANTS}
    timings: dict[str, float] = {}
    started = time.monotonic()

    def lap(name: str) -> None:
        nonlocal started
        timings[name] = round(time.monotonic() - started, 1)
        print(f"{name}: {timings[name]} s", flush=True)
        started = time.monotonic()

    sample = sample_pixels(patch_root, train, cfg)
    lap("sampling")
    curves = tune_thresholds(patch_root, train, sample, cfg)
    thresholds = {variant: best_threshold(curve) for variant, curve in curves.items()}
    lap("threshold_tuning")
    forests = {variant: fit_forest(sample.features, sample.labels, variant, cfg) for variant in VARIANTS}
    lap("final_fit")

    def predict(image):
        features = pixel_features(image)
        outputs = {}
        for variant, forest in forests.items():
            probability = predict_probability(forest, features, variant, image.shape)
            outputs[variant] = threshold_probabilities(probability, thresholds[variant])
            outputs[f"{variant}_fixed"] = threshold_probabilities(probability, FIXED_THRESHOLD)
        return outputs

    figure_dirs = {variant: path / "figures" for variant, path in method_dirs.items()}
    scorers = evaluate(patch_root, val, predict, figure_dirs, n_figures)
    lap("validation")

    summaries = {}
    for variant, method_dir in method_dirs.items():
        write_json(method_dir / "config.json", {
            "method": variant,
            "patch_index_sha256": sha256_file(patch_root / "index.csv"),
            "forest": asdict(cfg),
            "sklearn_version": sklearn.__version__,
            "features": list(ALL_FEATURES[: VARIANTS[variant]]),
            "n_train_patches": len(train),
            "n_train_pixels": int(sample.labels.size),
            "train_lesion_pixel_fraction": float(sample.labels.mean()),
            "threshold": thresholds[variant],
            "train_oof_mean_dice_lesion_by_threshold": {
                str(t): round(float(value), 6) for t, value in zip(THRESHOLDS, curves[variant])
            },
            "feature_importances": feature_importances(forests[variant], variant),
            "seconds": timings,
        })
        summaries[variant] = scorers[variant].write(method_dir / "predictions")
        scorers[f"{variant}_fixed"].write(method_dir / "predictions_tau_050")
        print(
            f"{variant}: threshold={thresholds[variant]}, "
            f"val mean_dice_lesion={summaries[variant]['mean_dice_lesion']}", flush=True,
        )
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--patch-root", type=Path, required=True, help="directory holding index.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-figures", type=int, default=8)
    for field in fields(ForestConfig):
        parser.add_argument(
            f"--{field.name.replace('_', '-')}", type=type(field.default), default=field.default,
            help=f"default: {field.default}",
        )
    args = parser.parse_args()
    cfg = ForestConfig(**{field.name: getattr(args, field.name) for field in fields(ForestConfig)})

    try:
        run(args.patch_root, args.output_dir, cfg, args.n_figures)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
