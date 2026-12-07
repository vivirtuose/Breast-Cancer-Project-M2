# Segmentation des masses mammaires sur CBIS-DDSM

Projet M2 · module MLB · Rennes 2026–2027 — Emily, Baptiste, Vivian.

**Question :** peut-on prédire si chaque pixel d'une mammographie appartient à une masse (1) ou au
fond (0), et un modèle d'apprentissage (U-Net, Random Forest) segmente-t-il efficacement les masses ?

**Rendu final :** [notebooks/rendu_final.ipynb](notebooks/rendu_final.ipynb). Il présente le projet,
la curation des données, les trois techniques et leurs commandes de lancement, les statistiques
comparatives, la conclusion et les pistes pour aller plus loin.

## Résultats en bref

Run de référence `unet_baseline_20261130-130822` (Kaggle, GPU T4, commit `2639270`), noté sur la
**validation** : 132 patientes, 270 imagettes de lésion et 255 de fond. Le test reste scellé.

| Méthode | Ce qu'elle voit | Dice lésion [IC 95 %] | Fausses alarmes (fonds) |
|---|---|---|---|
| **U-Net** (encodeur ResNet-34) | l'imagette entière | **0,838** [0,821 ; 0,853] | 27,5 % |
| Forêt aléatoire B | 26 variables par pixel + distance au centre | 0,793 [0,774 ; 0,812] | 97,6 % |
| Disque centré | rien : le même disque partout | 0,748 [0,729 ; 0,768] | 100 % |
| Forêt aléatoire A | 26 variables par pixel | 0,530 [0,507 ; 0,553] | 98,0 % |

Le U-Net fait mieux que la forêt B (+0,045 [+0,025 ; +0,065]) et que le disque (+0,090
[+0,065 ; +0,113]). Intervalles : bootstrap de 2 000 tirages de patientes, différences appariées.

**Limites.** Les imagettes sont centrées sur la vraie lésion : un disque qui ne voit pas l'image
obtient déjà 0,748, et le Dice du U-Net tombe à 0,575 quand la masse est décalée de 20 %. Ces scores
mesurent une segmentation sur imagettes centrées, pas une détection sur mammographie entière. Une
seule graine a été entraînée et aucun réglage n'a été comparé.

Fichiers sources de ces chiffres : [reports/results/full_run/](reports/results/full_run/).

## Organisation du dépôt

```text
notebooks/
  rendu_final.ipynb         Rendu final du projet
  kaggle_run_validation.ipynb  Notebook Kaggle du run de référence (avec ses sorties)
src/cbis_ddsm/              Pipeline U-Net
  data/                     Manifeste, audit, partitions, imagettes, Dataset
  models/                   Fabrique segmentation-models-pytorch
  training/                 Configuration, pertes, boucle d'entraînement avec reprise
  evaluation/               Dice, IoU, superpositions
  inference/                Prédiction et métriques par imagette
scripts/                    Points d'entrée du pipeline (kaggle_smoke.py les enchaîne)
configs/                    Configurations : unet_smoke.yaml, unet_baseline.yaml, env.yaml
classical_baselines/        Références sans deep learning : disque centré, forêts A et B, comparaison
analysis/full_run/          Scripts d'analyse du run de référence (provenance, non relançables seuls)
reports/
  results/full_run/         Scores, différences appariées, configurations, test de décalage
  figures/, *.pdf, *.pptx   Supports d'oral
tests/                      Tests du pipeline (cas synthétiques)
docs/                       Protocole, architecture, procédure Kaggle, contexte, journal
cours/, schemas/            Supports pédagogiques et schémas SVG
data/                       Données locales, hors Git (raw/, interim/, processed/, splits/)
experiments/                Runs locaux, hors Git
```

## Démarrage

1. Recréer l'environnement (Python 3.12, versions fixées dans `pyproject.toml` et `uv.lock`) et
   lancer les tests :
   ```bash
   uv sync --frozen
   uv run pytest
   uv run pytest classical_baselines/tests --rootdir classical_baselines -q -p no:cacheprovider
   ```
2. Télécharger le miroir Kaggle de CBIS-DDSM
   ([awsaf49/cbis-ddsm-breast-cancer-image-dataset](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset))
   dans `data/raw/` (`csv/` et `jpeg/`). Les données brutes ne sont jamais modifiées.
3. Curation, étape par étape :
   ```bash
   uv run python scripts/build_manifest.py --raw-dir data/raw
   uv run python scripts/audit_data.py --raw-dir data/raw --lesion-type mass
   uv run python scripts/make_splits.py --raw-dir data/raw
   uv run python scripts/extract_patches.py --raw-dir data/raw
   ```
   Résultat sur le jeu complet : 1 618 masses retenues sur 1 696 (78 masques à la mauvaise taille
   exclus), 525 / 132 / 196 patientes en entraînement / validation / test, 2 418 imagettes de 512 px
   centrées sur la lésion (marge de 15 %) ou tirées dans le fond.

## Reproduire les résultats

### 1. U-Net sur Kaggle

Le GPU local (MX350, 2 Go) ne suffit pas : l'entraînement se fait sur Kaggle. Le notebook
[rendu_final.ipynb](notebooks/rendu_final.ipynb) contient les cellules prêtes à l'emploi ;
[docs/KAGGLE.md](docs/KAGGLE.md) détaille la procédure.

1. Nouveau notebook Kaggle : accélérateur **GPU T4**, **Internet On**, input
   `awsaf49/cbis-ddsm-breast-cancer-image-dataset`.
2. Récupérer le code et la seule dépendance manquante. **Ne pas exécuter `pip install -e .`** : les
   roues `cu121` épinglées casseraient le GPU de l'image Kaggle.
   ```bash
   git clone https://github.com/vivirtuose/Breast-Cancer-Project-M2.git code
   pip install segmentation-models-pytorch==0.5.0
   ```
3. Lancer les huit étapes (environnement, manifeste, audit, partitions, imagettes, test de
   surapprentissage, entraînement, prédiction), environ 75 min sur un T4 :
   ```bash
   python scripts/kaggle_smoke.py --raw-dir /kaggle/input/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset --work-dir /kaggle/working/baseline --all-patients --train-config configs/unet_baseline.yaml
   ```
4. Après une coupure de session, reprendre le même run : ajouter
   `--skip-audit-if-present --resume-run /kaggle/working/baseline/experiments/unet_baseline_<horodatage>`.
   `/kaggle/working/` n'est pas persistant : publier `--work-dir` comme *Kaggle Dataset* pour le
   retrouver.
5. Récupérer `smoke_run.zip` et `smoke_report.json` dans l'onglet *Output*.

### 2. Disque centré et forêts aléatoires

Ils lisent les imagettes produites à l'étape précédente et refusent d'écrire dans le dépôt. Détails
et règles fixées avant le run : [classical_baselines/README.md](classical_baselines/README.md).

```bash
python classical_baselines/run_disc.py   --patch-root <work-dir>/processed/patches_v1 --output-dir <hors du dépôt>
python classical_baselines/run_forest.py --patch-root <work-dir>/processed/patches_v1 --output-dir <hors du dépôt>
```

Le rayon du disque (135 px) et les seuils des forêts (0,15 pour A, 0,20 pour B) sont choisis sur
l'entraînement. La forêt prend environ 1 h sur CPU.

### 3. Comparaison statistique

```bash
python classical_baselines/compare.py --output-dir <hors du dépôt>/comparaison \
  --method disc=<...>/disc/predictions/val_metrics.csv \
  --method forest_a=<...>/forest_a/predictions/val_metrics.csv \
  --method forest_b=<...>/forest_b/predictions/val_metrics.csv \
  --method unet=<work-dir>/experiments/unet_baseline_<horodatage>/predictions/val_metrics.csv \
  --n-boot 2000 --seed 0
```

Le script refuse de comparer des méthodes notées sur des imagettes différentes.

## Paramètres modifiables

**Orchestrateur** (`scripts/kaggle_smoke.py`) :

| Option | Défaut | Effet |
|---|---|---|
| `--raw-dir`, `--work-dir` | requis | Données brutes (lecture seule) ; dossier de toutes les sorties |
| `--train-config` | `configs/unet_smoke.yaml` | Configuration de la gate et de l'entraînement |
| `--limit-patients` / `--all-patients` | `30` / — | Run de fumée ou toutes les patientes |
| `--size`, `--n-folds` | `512`, `5` | Côté des imagettes, plis de validation (imposent une réextraction) |
| `--epochs`, `--encoder-weights` | config | Écrasent la configuration |
| `--seed`, `--device` | `0`, `auto` | Graine propagée partout ; `auto`, `cuda` ou `cpu` |
| `--overfit-n`, `--overfit-steps` | `8`, `300` | Taille et durée du test de surapprentissage |
| `--skip-audit-if-present`, `--resume-run` | — | Réutiliser la curation ; reprendre un run |

**Entraînement** ([configs/unet_baseline.yaml](configs/unet_baseline.yaml)), modifiable dans le YAML
ou avec `--set clé=valeur` sur `scripts/train.py` :

| Champ | Valeur du run | Rôle |
|---|---|---|
| `architecture`, `encoder`, `encoder_weights` | `unet`, `resnet34`, `imagenet` | Modèle (`unetplusplus`, `deeplabv3plus`, autres encodeurs possibles) |
| `epochs`, `early_stopping_patience`, `max_hours` | 60, 12, 8 | Durée maximale, arrêt anticipé, budget de temps |
| `batch_size`, `accumulation_steps` | 8, 2 | Lot effectif de 16 sur un T4 |
| `learning_rate`, `scheduler`, `min_learning_rate` | `3.0e-4`, `cosine`, `1.0e-6` | AdamW avec décroissance en cosinus |
| `weight_decay`, `bce_weight` | `1.0e-4`, 0,5 | Régularisation ; perte 0,5 × BCE + 0,5 × Dice |
| `selection_metric`, `threshold` | `val_dice_lesion`, 0,5 | Époque gardée = meilleur Dice sur les lésions ; seuil de binarisation |
| `augment`, `amp`, `seed` | `true`, `true`, 0 | Augmentations synchronisées, précision mixte, graine |

Pièges : en YAML, écrire `3.0e-4` et non `3e-4` (sinon c'est une chaîne). L'orchestrateur écrase
`patch_root`, `output_root`, `device` et `seed`. Une reprise refuse de changer `patch_root`,
`architecture`, `encoder`, `batch_size` ou `accumulation_steps`.

## Pour aller plus loin

- **Corriger le biais de centrage :** décentrer la lésion dans les imagettes, puis découper les
  mammographies entières en tuiles qui se recouvrent, pour que le modèle apprenne à trouver la masse.
- **Mesurer la détection :** sensibilité par lésion, fausses alarmes par image, HD95 pour les contours
  (règles dans [docs/PROTOCOLE.md](docs/PROTOCOLE.md)).
- **Comparer plusieurs graines, puis nnU-Net.**
- **Ouvrir le test une seule fois**, sur le modèle figé : `scripts/extract_patches.py --partitions test`
  puis `scripts/predict.py --partition test`. Il manque encore un garde-fou contre une seconde
  ouverture.

## Documents et sources

- [Protocole](docs/PROTOCOLE.md) : évaluation, comparaison de réglages et frontières scientifiques.
- [Plan](PLAN.md) et [journal de livraison](docs/superpowers/plans/2026-09-16-kaggle-smoke-pipeline.progress.md) :
  jalons, commits, preuves et limites.
- [Contexte complet](docs/CONTEXTE.md), [architecture](docs/ARCHITECTURE.md),
  [procédure Kaggle](docs/KAGGLE.md), [références](docs/REFERENCES.md).
- [Cours](cours/00_index.md) et [carte du projet](schemas/cbis_ddsm_project_map_fr.svg).
- `sdata2017177.pdf` : Lee et al., *Scientific Data*, 2017 (description de CBIS-DDSM).
- `Evaluation.pdf` : consignes de l'enseignement.

Ce dépôt est un projet d'enseignement : il ne constitue pas un dispositif médical validé.
