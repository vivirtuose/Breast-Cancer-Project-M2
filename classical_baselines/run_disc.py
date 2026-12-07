"""Fit the centred-disc radius on the training patches and score it on the validation patches."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import classical_baselines  # noqa: E402,F401  (must come first: locates the repository)

from classical_baselines.common import (  # noqa: E402
    evaluate, load_partitions, make_method_dir, sha256_file, write_json,
)
from classical_baselines.disc import disc_mask, fit_radius  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-root", type=Path, required=True, help="directory holding index.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-figures", type=int, default=8)
    args = parser.parse_args()

    try:
        train, val = load_partitions(args.patch_root)
        method_dir = make_method_dir(args.output_dir, "disc")
        radius, curve = fit_radius(args.patch_root, train)
        write_json(method_dir / "config.json", {
            "method": "disc",
            "patch_index_sha256": sha256_file(args.patch_root / "index.csv"),
            "radius": radius,
            "train_mean_dice_lesion": float(curve[radius - 1]),
            "train_mean_dice_by_radius": [round(float(value), 6) for value in curve],
        })
        scorer = evaluate(
            args.patch_root, val, lambda image: {"disc": disc_mask(image.shape, radius)},
            {"disc": method_dir / "figures"}, args.n_figures,
        )["disc"]
        summary = scorer.write(method_dir / "predictions")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"disc: radius={radius} px, val mean_dice_lesion={summary['mean_dice_lesion']}")
    print(f"wrote {method_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
