# Segmentation d'images par clustering

Application web interactive de segmentation d'images utilisant des algorithmes de clustering non supervisé. L'utilisateur peut charger une image, choisir un modèle de clustering et visualiser le résultat segmenté avec différentes palettes de couleurs.

## Fonctionnalités

- **5 algorithmes de clustering** : KMeans, DBSCAN, GMM (Gaussian Mixture), Mean Shift, Agglomératif
- **Paramétrage interactif** de chaque modèle via l'interface
- **Réduction de dimensionnalité** optionnelle par PCA
- **5 palettes de couleurs** prédéfinies (Vive, Pastel, Terre, Océan, Aléatoire) + import JSON
- **Visualisation 3D** des clusters dans l'espace RGB
- **Métriques** : score de silhouette, temps d'exécution, nombre de clusters
- **Export** des images segmentées, graphiques 3D et palettes

## Structure du projet

```
segmentation_app/
├── app.py                     # Application Streamlit
├── models/
│   ├── base_model.py          # Classe abstraite des modèles
│   ├── kmeans_model.py        # KMeans
│   ├── dbscan_model.py        # DBSCAN
│   ├── gmm_model.py           # Gaussian Mixture Model
│   ├── meanshift_model.py     # Mean Shift
│   └── agglomerative_model.py # Clustering hiérarchique
└── utils/
    ├── image_utils.py         # Chargement et traitement d'images
    ├── palette.py             # Gestion des palettes de couleurs
    └── visualization.py       # Visualisation 3D des clusters
```

## Prérequis

- Python 3.14+
- [uv](https://docs.astral.sh/uv/)

## Installation

```bash
uv sync
```

## Lancement

```bash
uv run streamlit run segmentation_app/app.py
```

## Algorithmes

| Modèle | Type | Nb clusters | Particularité |
|---|---|---|---|
| KMeans | Partition | Manuel | Rapide, usage général |
| DBSCAN | Densité | Automatique | Détecte le bruit |
| GMM | Probabiliste | Manuel | Covariances flexibles |
| Mean Shift | Densité | Automatique | Estimation par bandwidth |
| Agglomératif | Hiérarchique | Manuel | Différents types de linkage |

## Dépendances

- streamlit
- scikit-learn
- numpy
- pillow
- matplotlib
