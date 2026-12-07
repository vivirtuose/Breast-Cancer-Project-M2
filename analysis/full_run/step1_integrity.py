"""Integrity and provenance checks. Does not print any score."""
import csv, hashlib, json, sys, tarfile, zipfile
from collections import Counter
from pathlib import Path

src, out, mlb = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
tar_path, zip_path = src / "sauvegarde_14h06UTC_36epoques.tar", src / "smoke_run.zip"


def sha(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


for path in (tar_path, zip_path):
    print(path.name, path.stat().st_size, "sha256", sha(path))

tar_dir, zip_dir = out / "tar", out / "zip"
for d in (tar_dir, zip_dir):
    d.mkdir(parents=True, exist_ok=False)
with tarfile.open(tar_path) as tar:
    tar.extractall(tar_dir, filter="data")
with zipfile.ZipFile(zip_path) as archive:
    print("zip CRC first bad file:", archive.testzip())
    for info in archive.infolist():
        target = (zip_dir / info.filename).resolve()
        assert target.is_relative_to(zip_dir.resolve()), info.filename
    archive.extractall(zip_dir)

base = tar_dir / "baseline"
run = next((base / "experiments").iterdir())
zrun = zip_dir / run.name
print("run dir:", run.name)
print("\n== tar vs zip, file by file")
tar_files = {p.relative_to(run).as_posix(): p for p in run.rglob("*") if p.is_file()}
zip_files = {p.relative_to(zrun).as_posix(): p for p in zrun.rglob("*") if p.is_file()}
print("only in tar:", sorted(set(tar_files) - set(zip_files)), "| only in zip:", sorted(set(zip_files) - set(tar_files)))
print("different content:", [k for k in set(tar_files) & set(zip_files) if sha(tar_files[k]) != sha(zip_files[k])])
for rel in ("splits/split_v1.json", "processed/patches_v1/index.csv", "env.yaml"):
    print(rel, "identical in both archives:", sha(base / rel) == sha(zip_dir / rel))
for name, path in sorted(tar_files.items()):
    print(f"  {path.stat().st_size:>11} {name}")
print("other:", sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file() and run not in p.parents))

print("\n== run.json")
print((run / "run.json").read_text(encoding="utf-8"))
print("== config.yaml")
print((run / "config.yaml").read_text(encoding="utf-8"))
report = json.loads((base / "smoke_report.json").read_text(encoding="utf-8"))
print("== stages", [(s["name"], s["status"], s["seconds"]) for s in report["stages"]])
print("started", report["started_at_utc"], "finished", report["finished_at_utc"])
print("zip skipped files:", json.loads((zip_dir / "smoke_report.json").read_text(encoding="utf-8"))["zip"])

print("\n== split vs smoke run")
new = json.loads((base / "splits/split_v1.json").read_text(encoding="utf-8"))
old = json.loads((mlb / "smoke_run/splits/split_v1.json").read_text(encoding="utf-8"))
print("manifest sha new/old:", new["manifest_sha256"][:16], old["manifest_sha256"][:16])
print("same manifest sha:", new["manifest_sha256"] == old["manifest_sha256"], "| whole split identical:", new == old)
print("partitions identical:", new["partitions"] == old["partitions"])
sets = {k: set(v) for k, v in new["partitions"].items()}
print("overlaps:", len(sets["train"] & sets["val"]), len(sets["train"] & sets["test"]), len(sets["val"] & sets["test"]))
print("manifest file sha matches split:", sha(base / "interim/manifest.csv") == new["manifest_sha256"])

index = list(csv.DictReader((base / "processed/patches_v1/index.csv").open(encoding="utf-8-sig")))
print("\n== index", len(index), Counter((r["partition"], r["kind"]) for r in index))
print("partition errors:", sum(r["patient_id"] not in sets[r["partition"]] for r in index),
      "| test patches:", sum(r["partition"] == "test" for r in index),
      "| duplicate ids:", len(index) - len({r["patch_id"] for r in index}))
print("background with lesion pixels:", sum(r["kind"] == "background" and int(r["lesion_pixels"]) > 0 for r in index),
      "| lesion patch with empty mask:", sum(r["kind"] == "lesion" and int(r["lesion_pixels"]) == 0 for r in index))
for part in ("train", "val"):
    print(part, "patients with patches:", len({r["patient_id"] for r in index if r["partition"] == part}))
for part in ("train", "val"):
    for kind in ("lesion", "background"):
        sub = [r for r in index if r["partition"] == part and r["kind"] == kind]
        down = sum(int(r["side"]) != int(r["out_size"]) for r in sub)
        pad = sum(int(r["x0"]) < 0 or int(r["y0"]) < 0 or int(r["x0"]) + int(r["side"]) > int(r["source_width"])
                  or int(r["y0"]) + int(r["side"]) > int(r["source_height"]) for r in sub)
        print(f"  {part}/{kind}: n={len(sub)} downsampled={down} zero-padded={pad}")

print("\n== exclusions")
man = list(csv.DictReader((base / "interim/manifest.csv").open(encoding="utf-8-sig")))
exc = list(csv.DictReader((base / "interim/exclusions.csv").open(encoding="utf-8-sig")))
print("n", len(exc), "reasons", Counter(r["reason_code"] for r in exc))
print("example:", exc[0])
mass = {(r["patient_id"], r["laterality"], r["view"], r["abnormality_id"]): r for r in man if r["lesion_type"] == "mass"}


def find(row):
    parts = row["lesion_identity"].split("|")
    hits = [k for k in mass if k[0] == row["patient_id"] and all(v in parts for v in k[1:])]
    return hits


matched, ambiguous = [], 0
for row in exc:
    hits = find(row)
    if len(hits) == 1:
        matched.append((row, mass[hits[0]]))
    else:
        ambiguous += 1
print("matched", len(matched), "ambiguous/unmatched", ambiguous)
print("by reason/split/pathology:")
for key, n in sorted(Counter((r["reason_code"], m["split"], m["pathology"]) for r, m in matched).items()):
    print("  ", key, n)
print("acquisition exclusions:", (base / "interim/acquisition_exclusions.csv").read_text(encoding="utf-8-sig").strip()[:500])
print("\n== extract log tail\n", (base / "logs/extract_patches.log").read_text(encoding="utf-8")[-500:])
