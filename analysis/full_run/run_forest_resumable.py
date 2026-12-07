"""Run classical_baselines/run_forest.py unchanged, caching each expensive step so it can resume.

Usage: python run_forest_resumable.py <MLB directory> <n_jobs>

Only the functions looked up by `run_forest` itself are wrapped. `tune_thresholds` keeps using its
own `fit_forest`, so the cached forests are exactly the two final ones. The cache name covers the
patch index and the forest settings, so results from another setup can never be reused.
"""
import hashlib, json, os, sys
from dataclasses import asdict
from pathlib import Path

import joblib

mlb, n_jobs = Path(sys.argv[1]), int(sys.argv[2])
sys.path.insert(0, str(mlb))
from classical_baselines import run_forest as rf

patches, results = mlb / "full_run/imagettes", mlb / "full_run/resultats"
cfg = rf.ForestConfig(n_jobs=n_jobs)
settings = {k: v for k, v in asdict(cfg).items() if k != "n_jobs"}  # n_jobs does not change results
key = hashlib.sha256((rf.sha256_file(patches / "index.csv") + json.dumps(settings, sort_keys=True)).encode()).hexdigest()[:12]
cache = mlb / "full_run/analyse/cache_forets" / key
cache.mkdir(parents=True, exist_ok=True)


def cached(name, compute):
    path = cache / f"{name}.joblib"
    if path.is_file():
        print(f"cache: reusing {name}", flush=True)
        return joblib.load(path)
    value = compute()
    temporary = path.with_suffix(".tmp")
    joblib.dump(value, temporary)
    os.replace(temporary, path)  # an interrupted write can never look complete
    print(f"cache: saved {name}", flush=True)
    return value


sample_pixels, tune_thresholds, fit_forest = rf.sample_pixels, rf.tune_thresholds, rf.fit_forest
rf.sample_pixels = lambda root, records, c: cached("sample", lambda: sample_pixels(root, records, c))
rf.tune_thresholds = lambda root, records, s, c: cached("threshold_curves", lambda: tune_thresholds(root, records, s, c))
rf.fit_forest = lambda x, y, variant, c: cached(f"final_{variant}", lambda: fit_forest(x, y, variant, c))

if __name__ == "__main__":
    print("cache directory:", cache, flush=True)
    rf.run(patches, results, cfg)
    print("finished", flush=True)
