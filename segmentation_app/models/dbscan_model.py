"""Modèle de segmentation par DBSCAN."""

import numpy as np
from sklearn.cluster import DBSCAN

from models.base_model import BaseSegmentationModel
from utils.image_utils import subsample_pixels, reassign_labels


class DBSCANModel(BaseSegmentationModel):
    """Segmentation d'image via DBSCAN (clustering par densité).

    Détecte automatiquement le nombre de clusters et identifie le bruit.
    Sous-échantillonnage automatique si > 30 000 pixels.
    """

    MAX_PIXELS = 30000

    def __init__(self):
        super().__init__(name="DBSCAN")

    def get_params_config(self) -> list[dict]:
        """Configuration des paramètres DBSCAN pour l'interface."""
        return [
            {
                "name": "eps",
                "label": "Epsilon (rayon de voisinage)",
                "type": "float",
                "default": 0.3,
                "min": 0.01,
                "max": 2.0,
                "step": 0.01,
                "help": "Distance maximale entre deux points pour être voisins.",
            },
            {
                "name": "min_samples",
                "label": "Échantillons minimum",
                "type": "int",
                "default": 10,
                "min": 1,
                "max": 100,
                "step": 1,
                "help": "Nombre minimal de points pour former un cluster dense.",
            },
        ]

    def segment(self, pixels: np.ndarray, **params) -> np.ndarray:
        """Applique DBSCAN sur les pixels avec sous-échantillonnage si nécessaire.

        Args:
            pixels: tableau (N, 3) normalisé [0, 1].
            **params: eps, min_samples.

        Returns:
            Labels (N,). Le label -1 correspond au bruit.
        """
        eps = params.get("eps", 0.3)
        min_samples = params.get("min_samples", 10)

        needs_subsample = pixels.shape[0] > self.MAX_PIXELS

        if needs_subsample:
            # Sous-échantillonner pour accélérer le clustering
            sampled_pixels, _ = subsample_pixels(pixels, self.MAX_PIXELS)
            model = DBSCAN(eps=eps, min_samples=min_samples)
            sampled_labels = model.fit_predict(sampled_pixels)
            # Réassigner les labels à tous les pixels via KDTree
            self.labels_ = reassign_labels(pixels, sampled_pixels, sampled_labels)
        else:
            model = DBSCAN(eps=eps, min_samples=min_samples)
            self.labels_ = model.fit_predict(pixels)

        self.get_n_clusters()
        return self.labels_
