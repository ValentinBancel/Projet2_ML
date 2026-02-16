"""Modèle de segmentation par KMeans."""

import numpy as np
from sklearn.cluster import KMeans

from models.base_model import BaseSegmentationModel


class KMeansModel(BaseSegmentationModel):
    """Segmentation d'image via l'algorithme KMeans.

    Rapide et efficace, pas de sous-échantillonnage nécessaire.
    """

    def __init__(self):
        super().__init__(name="KMeans")

    def get_params_config(self) -> list[dict]:
        """Configuration des paramètres KMeans pour l'interface."""
        return [
            {
                "name": "n_clusters",
                "label": "Nombre de clusters",
                "type": "int",
                "default": 3,
                "min": 2,
                "max": 20,
                "step": 1,
                "help": "Nombre de segments souhaités dans l'image.",
            },
            {
                "name": "n_init",
                "label": "Nombre d'initialisations",
                "type": "int",
                "default": 10,
                "min": 1,
                "max": 50,
                "step": 1,
                "help": "Nombre de fois que l'algorithme est lancé avec des centroïdes différents.",
            },
            {
                "name": "max_iter",
                "label": "Itérations maximales",
                "type": "int",
                "default": 300,
                "min": 50,
                "max": 1000,
                "step": 50,
                "help": "Nombre maximal d'itérations par exécution.",
            },
        ]

    def segment(self, pixels: np.ndarray, **params) -> np.ndarray:
        """Applique KMeans sur les pixels.

        Args:
            pixels: tableau (N, 3) normalisé [0, 1].
            **params: n_clusters, n_init, max_iter.

        Returns:
            Labels (N,).
        """
        model = KMeans(
            n_clusters=params.get("n_clusters", 3),
            n_init=params.get("n_init", 10),
            max_iter=params.get("max_iter", 300),
            random_state=42,
        )
        self.labels_ = model.fit_predict(pixels)
        self.get_n_clusters()
        return self.labels_
