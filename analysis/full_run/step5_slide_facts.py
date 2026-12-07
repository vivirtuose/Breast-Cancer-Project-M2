"""Recompute every data and model figure quoted on the slides. Usage: python step5_slide_facts.py <MLB directory>."""
import csv, json, sys, tarfile
from collections import Counter
from pathlib import Path

mlb = Path(sys.argv[1])
sys.path.insert(0, str(mlb / "Breast Cancer/src"))
from cbis_ddsm.models.factory import build_model

with tarfile.open(mlb / "full_run/sauvegarde_14h06UTC_36epoques.tar") as tar:
    read = lambda name: tar.extractfile(name).read().decode("utf-8-sig").splitlines()
    manifest = list(csv.DictReader(read("baseline/interim/manifest.csv")))
    excluded = {r["lesion_identity"] for r in csv.DictReader(read("baseline/interim/exclusions.csv"))}
    split = json.loads("\n".join(read("baseline/splits/split_v1.json")))
index = list(csv.DictReader((mlb / "full_run/imagettes/index.csv").open(encoding="utf-8-sig")))

image = lambda r: (r["patient_id"], r["laterality"], r["view"])
identity = lambda r: "|".join((r["patient_id"], r["laterality"], r["view"], r["abnormality_id"], r["lesion_type"]))
mass = [r for r in manifest if r["lesion_type"] == "mass"]
kept = [r for r in mass if identity(r) not in excluded]
print("all: patients", len({r["patient_id"] for r in manifest}), "lesions", len(manifest), Counter(r["lesion_type"] for r in manifest))
print("mass: lesions", len(mass), "patients", len({r["patient_id"] for r in mass}), "images", len({image(r) for r in mass}),
      Counter(r["view"] for r in mass), Counter(r["pathology"] for r in mass))
malignant = lambda rows: sum(r["pathology"] == "MALIGNANT" for r in rows)
out = [r for r in mass if identity(r) in excluded]
print("kept", len(kept), "malignant", malignant(kept), f"{malignant(kept) / len(kept):.1%}",
      "| excluded", len(out), "malignant", malignant(out), f"{malignant(out) / len(out):.1%}")
print("patients left without any mass:", len({r["patient_id"] for r in mass} - {r["patient_id"] for r in kept}))
bad_images = {image(r) for r in out}
usable = [r for r in kept if image(r) not in bad_images]
print("kept rows on an image that is dropped:", len(kept) - len(usable))
for part, patients in split["partitions"].items():
    rows = [r for r in usable if r["patient_id"] in set(patients)]
    print(f"{part}: patients={len(patients)} images={len({image(r) for r in rows})} masses={len(rows)}")
train = [r for r in index if r["partition"] == "train"]
lesion = [r for r in train if r["kind"] == "lesion"]
share = lambda rows: sum(int(r["lesion_pixels"]) for r in rows) / (len(rows) * 512 ** 2)
print(f"train lesion pixels: all patches {share(train):.1%}, lesion patches {share(lesion):.1%}")

model = build_model("unet", "resnet34", encoder_weights=None, in_channels=1)
total = sum(p.numel() for p in model.parameters())
encoder = sum(p.numel() for p in model.encoder.parameters())
print(f"U-Net parameters: {total:,}; encoder {encoder:,} ({encoder / total:.1%})")
print("decoder blocks:", len(model.decoder.blocks), "| encoder output channels:", model.encoder.out_channels)
