"""Compare methods scored on the same validation patches, with a patient-level bootstrap.

Example:
    python classical_baselines/compare.py --output-dir out/comparison \
        --method disc=out/disc/predictions/val_metrics.csv \
        --method forest_a=out/forest_a/predictions/val_metrics.csv \
        --method forest_b=out/forest_b/predictions/val_metrics.csv \
        --method unet=experiments/unet_baseline_x/predictions/val_metrics.csv

Differences are "later minus earlier" in the order of the --method options.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import classical_baselines  # noqa: E402,F401  (must come first: locates the repository)

from classical_baselines.bootstrap import compare, read_metrics  # noqa: E402
from classical_baselines.common import require_outside_repo, sha256_file, write_json  # noqa: E402


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--method", action="append", required=True, metavar="NAME=CSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.n_boot < 1000:
        parser.error("the protocol requires at least 1000 bootstrap draws")

    paths: dict[str, Path] = {}
    for item in args.method:
        name, separator, path = item.partition("=")
        if not (name and separator and path) or name in paths:
            parser.error(f"expected a unique NAME=CSV, got {item!r}")
        paths[name] = Path(path)
    if len(paths) < 2:
        parser.error("give at least two --method options")

    try:
        methods = {name: read_metrics(path) for name, path in paths.items()}
        scores, differences = compare(methods, args.n_boot, args.seed)
        require_outside_repo(args.output_dir).mkdir(parents=True, exist_ok=True)
        _write_csv(args.output_dir / "scores.csv", scores)
        _write_csv(args.output_dir / "differences.csv", differences)
        write_json(args.output_dir / "comparison.json", {
            "n_boot": args.n_boot,
            "seed": args.seed,
            "inputs": {
                name: {"path": str(path), "sha256": sha256_file(path)} for name, path in paths.items()
            },
            "scores": scores,
            "differences": differences,
        })
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    for row in scores:
        print(f"{row['metric']:32s} {row['method']:24s} {row['estimate']:.3f} "
              f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]")
    print()
    for row in differences:
        print(f"{row['metric']:32s} {row['difference']:24s} {row['estimate']:+.3f} "
              f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
