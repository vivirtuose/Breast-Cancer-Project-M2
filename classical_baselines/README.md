# Références sans deep learning : disque centré et Random Forest A / B

Ce package, à la racine du dépôt, lit le code du dépôt (`src/cbis_ddsm`) et les imagettes produites
par le pipeline, sans rien écrire dans le dépôt : les scripts refusent un `--output-dir` situé dans
le dépôt. Les résultats du run de référence sont archivés dans `reports/results/full_run/`.

## Les trois méthodes

Elles sont notées sur les mêmes imagettes de validation que le U-Net, avec les mêmes fonctions de
Dice et d'IoU.

| Méthode | Ce qu'elle voit | Ce qu'elle mesure |
|---|---|---|
| `disc` | Rien : le même disque central partout | Ce que le centrage des imagettes suffit à donner |
| `forest_a` | Intensité et texture autour de chaque pixel (26 variables) | Ce qu'apportent des variables choisies à la main |
| `forest_b` | Comme A, plus la distance au centre (27 variables) | **B − A** : ce que la position apporte à la forêt |

B − A ne mesure pas directement le biais de position du U-Net. Les bords des imagettes et leurs
zones noires (fenêtres qui dépassent de la mammographie) donnent aussi un faible indice de position à A.

## Règles fixées avant le run complet

- **Données :** les réglages sont appris sur les patientes d'entraînement et notés sur celles de
  validation. Les scripts ne chargent jamais le test et refusent une patiente présente des deux côtés.
- **Disque :** son rayon est celui qui donne le meilleur Dice moyen sur les imagettes de lésion
  d'entraînement. Il prédit toujours quelque chose, donc son taux de faux positifs sur le fond vaut
  toujours 1.
- **Variables :** l'intensité, plus 5 filtres à 5 échelles (σ = 1, 2, 4, 8 et 16 px) : flou gaussien,
  gradient, les 2 valeurs propres de la hessienne et l'écart-type local.
- **Forêts :** 100 arbres, profondeur maximale 20, au moins 20 pixels par feuille, 25 % des pixels
  par arbre, graine 0. Ces valeurs sont fixes : ce sont des points de départ, pas des réglages optimisés.
- **Pixels d'entraînement :** 1 000 par imagette (lésion et fond), tirés au hasard. La proportion
  réelle de lésion est donc conservée. A et B utilisent exactement les mêmes pixels.
- **Seuil des forêts :** comme il y a peu de pixels de lésion, un seuil de 0,5 peut presque tout
  effacer. Le seuil (de 0,01 à 0,95) est choisi séparément pour A et B, sur 90 imagettes de lésion
  d'entraînement. Il suit une validation croisée en 3 plis **par patiente** (`GroupKFold`) : une
  imagette n'est jamais notée par une forêt qui a vu sa patiente.
- **Résultat principal :** celui du seuil choisi, dans `predictions/`. Le résultat à 0,5, le seuil
  du U-Net, est donné pour comparaison dans `predictions_tau_050/`. Ne pas choisir entre les deux
  d'après la validation.
- **Comparaison :** bootstrap des patientes (2 000 tirages, graine 0), avec des différences
  appariées. Ce sont les règles de `docs/PROTOCOLE.md`, « Comparaison de réglages ».

Ces choix ne sont pas dans le protocole du dépôt. L'équipe doit les relire **avant de regarder les
résultats du run complet**, surtout le choix du seuil. Le U-Net garde un seuil de 0,5, mais sa
meilleure époque est choisie sur la validation, ce qui l'avantage légèrement.

## Utilisation

Toutes les commandes se lancent depuis la racine du dépôt. Les dossiers `../imagettes` et
`../resultats` sont créés **à côté** du dépôt, jamais dedans.

**1. Récupérer les imagettes.** Sur Kaggle, `scripts/kaggle_smoke.py` les écrit déjà dans
`<work-dir>/processed/patches_v1` : passe ce dossier à `--patch-root` et saute cette étape. Sur un PC
qui n'a que `smoke_run.zip` (index sans PNG), reconstruis-les depuis `data/raw`. Le script s'arrête
si un masque n'a pas le nombre de pixels de lésion indiqué par le run.

```powershell
uv run python classical_baselines/rebuild_patches.py --index ../full_run/processed/patches_v1/index.csv --output-dir ../imagettes
```

**2. Lancer le disque.**

```powershell
uv run python classical_baselines/run_disc.py --patch-root ../imagettes --output-dir ../resultats
```

**3. Lancer les forêts A et B.** Une seule commande entraîne les deux (environ 1 h sur CPU). Elles
utilisent tous les cœurs du processeur ; ajoute `--n-jobs 4` pour garder un PC plus réactif.

```powershell
uv run python classical_baselines/run_forest.py --patch-root ../imagettes --output-dir ../resultats
```

**4. Comparer avec le U-Net.** Remplace `unet_baseline_XXXX` par le dossier du run. Chaque
différence est « méthode citée après − méthode citée avant ».

```powershell
uv run python classical_baselines/compare.py --output-dir ../resultats/comparaison --method disc=../resultats/disc/predictions/val_metrics.csv --method forest_a=../resultats/forest_a/predictions/val_metrics.csv --method forest_b=../resultats/forest_b/predictions/val_metrics.csv --method unet=<work-dir>/experiments/unet_baseline_XXXX/predictions/val_metrics.csv
```

La comparaison s'arrête si les méthodes n'ont pas été notées sur les mêmes imagettes. Pour relancer
une méthode, choisis un nouveau `--output-dir` : les scripts n'écrasent pas les résultats existants.

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `<méthode>/config.json` | Réglages, SHA-256 de `index.csv`, rayon ou seuil choisi et courbe correspondante. Pour les forêts : importance des variables et durées. |
| `<méthode>/predictions/val_metrics.csv` et `val_summary.json` | Mêmes formats que `predict.py` pour le U-Net |
| `<méthode>/figures/` | 8 superpositions : vérité terrain en vert, prédiction en rouge |
| `forest_*/predictions_tau_050/` | Résultats des forêts au seuil 0,5 |
| `comparaison/scores.csv` | Score et intervalle à 95 % de chaque méthode |
| `comparaison/differences.csv` | Différences appariées ; `ci_excludes_zero` indique si l'intervalle exclut 0 |

L'importance des variables se lit avec prudence : les variables corrélées se la partagent, et elle
ne prouve pas une cause.

## Tests

```powershell
uv run pytest classical_baselines/tests --rootdir classical_baselines -q -p no:cacheprovider
```

Les tests utilisent des données synthétiques, sur CPU. Ils vérifient en particulier que :

- les fichiers produits sont identiques à ceux de l'évaluation du U-Net pour les mêmes prédictions ;
- la forêt A ignore la distance au centre ;
- aucune patiente ne sert à la fois à entraîner une forêt et à choisir son seuil dans un même pli ;
- le bootstrap tire des patientes, pas des imagettes.
