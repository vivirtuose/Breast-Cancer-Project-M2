"""Rebuild a run's patches from local raw data, using the windows stored in its `index.csv`.

`smoke_run.zip` holds the patch index but not the PNG files. The index stores the exact window of
every patch, so no audit, split or random draw is replayed. Every rebuilt mask must have the
lesion pixel count recorded by the run. Image pixels may differ slightly if the two machines
decode JPEG files differently. The repository and the raw data are only read.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from classical_baselines import REPO_ROOT  # noqa: E402  (must come first: locates the repository)

import cv2  # noqa: E402

from cbis_ddsm.data.manifest import read_manifest_csv  # noqa: E402
from cbis_ddsm.data.patches import PatchRecord, PatchWindow, extract, read_patch_index  # noqa: E402
from cbis_ddsm.data.targets import fuse_masks, group_images, select_masses  # noqa: E402
from classical_baselines.common import require_outside_repo  # noqa: E402


def rebuild(index: Path, raw_dir: Path, manifest: Path, output_dir: Path) -> tuple[int, int]:
    """Write the patches and a copy of the index; return (number of patches, number of images).

    Raises:
        ValueError: If the index holds test patches, or if a rebuilt patch does not match it.
    """
    require_outside_repo(output_dir)
    if (output_dir / "index.csv").exists():
        raise ValueError(f"{output_dir} already holds patches; choose another --output-dir")
    records = read_patch_index(index)
    if any(record.partition not in ("train", "val") for record in records):
        raise ValueError(f"{index} holds patches outside train/val; the test set stays sealed")
    by_image: dict[str, list[PatchRecord]] = {}
    for record in records:
        by_image.setdefault(record.image_key, []).append(record)

    masses = select_masses(read_manifest_csv(manifest, raw_dir))
    sources = {source.image_key: source for source in group_images(masses)[0]}
    unknown = by_image.keys() - sources.keys()
    if unknown:
        raise ValueError(f"{len(unknown)} image(s) are missing from {manifest}, e.g. {min(unknown)}")

    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "masks").mkdir(exist_ok=True)
    for position, (key, image_records) in enumerate(by_image.items()):
        source = sources[key]
        image = cv2.imread(str(source.full_image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"unreadable image file: {source.full_image_path}")
        mask = fuse_masks(source.mask_paths)
        for record in image_records:
            if image.shape != (record.source_height, record.source_width):
                raise ValueError(f"{record.patch_id}: the source image size differs from the index")
            window = PatchWindow(record.x0, record.y0, record.side)
            patch, patch_mask = extract(image, mask, window, record.out_size)
            lesion_pixels = int((patch_mask == 255).sum())
            if lesion_pixels != record.lesion_pixels:
                raise ValueError(
                    f"{record.patch_id}: {lesion_pixels} lesion pixels, index says {record.lesion_pixels}"
                )
            for name, pixels in ((record.image_file, patch), (record.mask_file, patch_mask)):
                if not cv2.imwrite(str(output_dir / name), pixels):
                    raise OSError(f"could not write {output_dir / name}")
        if (position + 1) % 100 == 0:
            print(f"  {position + 1}/{len(by_image)} images", flush=True)
    # Copied last and byte for byte: its presence marks a complete rebuild and keeps its SHA-256.
    shutil.copyfile(index, output_dir / "index.csv")
    return len(records), len(by_image)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--index", type=Path, required=True, help="index.csv of the run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "interim" / "manifest.csv")
    args = parser.parse_args()
    try:
        n_patches, n_images = rebuild(args.index, args.raw_dir, args.manifest, args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"rebuilt {n_patches} patches from {n_images} images in {args.output_dir}; all masks match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
