# Références et provenance

Chaque référence indique ce qu'elle justifie dans le projet. Consulter les publications originales
avant de reprendre leurs chiffres.

## Données

- [Miroir Kaggle choisi](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset)
  (csv + jpeg) et [collection CBIS-DDSM sur TCIA](https://www.cancerimagingarchive.net/collection/cbis-ddsm/).
- Lee R. S., Gimenez F., Hoogi A., Miyake K. K., Gorovoy M., Rubin D. L. (2017). *A curated mammography
  data set for use in computer-aided detection and diagnosis research.* **Scientific Data**, 4, 170177.
  [doi:10.1038/sdata.2017.177](https://doi.org/10.1038/sdata.2017.177). Copie locale :
  `sdata2017177.pdf`. Description et curation du jeu de données.

## Clinique : décrire et différencier les lésions en mammographie

- American College of Radiology (2013). *ACR BI-RADS® Atlas — Breast Imaging Reporting and Data
  System*, 5ᵉ édition (D'Orsi C. J., Sickles E. A., Mendelson E. B., Morris E. A. et al.). Reston, VA :
  ACR. [acr.org/birads](https://www.acr.org/birads).
  Lexique standard qui distingue masses et calcifications et décrit une masse par sa **forme** (ovale,
  ronde, irrégulière), ses **contours** (circonscrits, masqués, microlobulés, indistincts, spiculés) et
  sa **densité**. Les annotations de CBIS-DDSM utilisent ces descripteurs ; ils expliquent pourquoi le
  contour d'une masse (par exemple des spicules) porte une information clinique.

## Apprentissage automatique en mammographie

- Shen L., Margolies L. R., Rothstein J. H., Fluder E., McBride R., Sieh W. (2019). *Deep learning to
  improve breast cancer detection on screening mammography.* **Scientific Reports**, 9, 12495.
  [doi:10.1038/s41598-019-48995-4](https://doi.org/10.1038/s41598-019-48995-4). Classification
  d'images entières entraînée sur CBIS-DDSM : référence de classification, pas un score de
  segmentation comparable aux nôtres.
- McKinney S. M. et al. (2020). *International evaluation of an AI system for breast cancer
  screening.* **Nature**, 577, 89–94.
  [doi:10.1038/s41586-019-1799-6](https://doi.org/10.1038/s41586-019-1799-6). Évaluation d'un
  système d'IA de dépistage sur des cohortes britannique et américaine, comparé aux radiologues.

## Modèles

- Ronneberger O., Fischer P., Brox T. (2015). *U-Net: Convolutional Networks for Biomedical Image
  Segmentation.* MICCAI 2015, LNCS 9351, p. 234–241.
  [doi:10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28) ;
  [arXiv:1505.04597](https://arxiv.org/abs/1505.04597). Architecture U-Net.
- He K., Zhang X., Ren S., Sun J. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016,
  p. 770–778. [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90). Encodeur ResNet-34.
- Isensee F., Jaeger P. F., Kohl S. A. A., Petersen J., Maier-Hein K. H. (2021). *nnU-Net: a
  self-configuring method for deep learning-based biomedical image segmentation.* **Nature Methods**,
  18(2), 203–211. [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z).
  Point de repère pour les réglages ; non utilisé dans ce projet.
- [segmentation-models-pytorch](https://pypi.org/project/segmentation-models-pytorch/) (version
  0.5.0) : implémentation du U-Net à encodeur ResNet-34.
- Breiman L. (2001). *Random Forests.* **Machine Learning**, 45, 5–32.
  [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324). Forêts aléatoires A et B.

## Variables des forêts et choix du seuil

- Arganda-Carreras I., Kaynig V., Rueden C., Eliceiri K. W., Schindelin J., Cardona A., Seung H. S.
  (2017). *Trainable Weka Segmentation: a machine learning tool for microscopy pixel classification.*
  **Bioinformatics**, 33(15), 2424–2426.
  [doi:10.1093/bioinformatics/btx180](https://doi.org/10.1093/bioinformatics/btx180).
  Classification de pixels par forêt aléatoire à partir de filtres multi-échelles : flou gaussien,
  gradient (Sobel), valeurs propres de la hessienne, variance locale (liste des filtres d'après la
  [documentation Fiji](https://imagej.net/TWS)).
- Berg S. et al. (2019). *ilastik: interactive machine learning for (bio)image analysis.*
  **Nature Methods**, 16, 1226–1232.
  [doi:10.1038/s41592-019-0582-9](https://doi.org/10.1038/s41592-019-0582-9). Même principe :
  lissage gaussien, gradient et valeurs propres de la hessienne à plusieurs échelles.
- Lipton Z. C., Elkan C., Narayanaswamy B. (2014). *Optimal Thresholding of Classifiers to Maximize
  F1 Measure.* ECML PKDD 2014, LNCS 8725, p. 225–239.
  [doi:10.1007/978-3-662-44851-9_15](https://doi.org/10.1007/978-3-662-44851-9_15). Avec des
  probabilités calibrées, le seuil qui maximise F1 (le Dice) est inférieur ou égal à 0,5.
- Elkan C. (2001). *The Foundations of Cost-Sensitive Learning.* IJCAI 2001, p. 973–978.
  [ijcai.org/proceedings/2001/133](https://ijcai.org/proceedings/2001/133). Le seuil de 0,5 ne vaut
  que si faux positifs et faux négatifs coûtent autant.

## Statistiques

- Efron B., Tibshirani R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall/CRC.
  Bootstrap et intervalle de confiance par percentiles (chapitre 13).
- Field C. A., Welsh A. H. (2007). *Bootstrapping clustered data.* **Journal of the Royal Statistical
  Society : Series B**, 69(3), 369–390.
  [doi:10.1111/j.1467-9868.2007.00593.x](https://doi.org/10.1111/j.1467-9868.2007.00593.x).
  *Cluster bootstrap* : tirer des groupes entiers (ici les patientes) quand les observations d'un
  même groupe sont corrélées.

## Provenance des résultats du projet

Les chiffres du run de référence (2026-11-30) sont dans `reports/results/full_run/` ; leur
provenance est décrite dans `analysis/full_run/README.md` et dans le
[journal](superpowers/plans/2026-09-16-kaggle-smoke-pipeline.progress.md). 
