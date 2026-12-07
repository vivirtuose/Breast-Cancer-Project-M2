# Analyse du run de référence (provenance)

Ces scripts ont produit les chiffres de la présentation finale à partir du run
`unet_baseline_20261130-130822` (Kaggle, GPU T4, commit `2639270`, 30 novembre 2026).
Ils sont conservés **comme trace de provenance** : ils lisent des chemins locaux de la machine
d'analyse (archive `sauvegarde_14h06UTC_36epoques.tar`, `smoke_run.zip`, dossiers `full_run/` et
`scratch/`) et ne se relancent pas tels quels depuis le dépôt.

Leurs résultats, eux, sont versionnés dans `reports/results/full_run/` et suffisent pour vérifier
chaque chiffre cité.

| Script | Rôle |
|---|---|
| `step1_integrity.py` | Vérifie l'archive Kaggle (SHA-256, CRC) et sa cohérence avec l'index des imagettes. N'affiche aucun score. |
| `step2_inference.py` | Réinférence de validation (meilleure et dernière époque) et **test de décalage** : la fenêtre de chaque lésion est déplacée de 0, 10 et 20 % de son côté. |
| `step3_analysis.py` | Sous-groupes de validation (pathologie, vue, densité, taille) et superpositions représentatives. |
| `run_forest_resumable.py` | Lance `classical_baselines/run_forest.py` sans le modifier, avec un cache par étape pour survivre à une coupure. |
| `step4_forests.py` | Forêts, disque et U-Net : sous-groupes, test de décalage pour les quatre méthodes (`probe_all_methods.json`). |
| `step5_slide_facts.py` | Recalcule les chiffres de données cités sur les diapositives (patientes, lésions, exclusions). |
| `step6_slide_images.py` | Images des diapositives ; l'exemple est choisi par une règle, pas à l'œil. |
| `step7_probe_intervals.py` | Intervalles à 95 % du test de décalage (bootstrap de 2 000 patientes, graine 0). |
| `STATS.py` | Statistiques et figures des diapositives Random Forest / disque / U-Net ; vérifie qu'elles égalent `full_run/resultats`. |

Règles communes : seules les patientes d'entraînement et de validation sont lues ; le test réservé
n'est jamais ouvert. Les intervalles suivent `docs/PROTOCOLE.md` (bootstrap des patientes,
différences appariées).
