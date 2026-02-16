"""Modèle de segmentation par mélange gaussien (GMM)."""

import numpy as np
from sklearn.mixture import GaussianMixture

from models.base_model import BaseSegmentationModel


class GMMModel(BaseSegmentationModel):
    """Segmentation d'image via Gaussian Mixture Model.

    Modèle probabiliste flexible avec différents types de covariance.
    """

    def __init__(self):
        super().__init__(name="GMM")

    def get_params_config(self) -> list[dict]:
        """Configuration des paramètres GMM pour l'interface."""
        return [
            {
                "name": "n_components",
                "label": "Nombre de composantes",
                "type": "int",
                "default": 3,
                "min": 2,
                "max": 20,
                "step": 1,
                "help": "Nombre de distributions gaussiennes (= segments).",
            },
            {
                "name": "covariance_type",
                "label": "Type de covariance",
                "type": "select",
                "default": "full",
                "options": ["full", "tied", "diag", "spherical"],
                "help": "Structure de la matrice de covariance des gaussiennes.",
            },
            {
                "name": "max_iter",
                "label": "Itérations maximales",
                "type": "int",
                "default": 100,
                "min": 10,
                "max": 500,
                "step": 10,
                "help": "Nombre maximal d'itérations EM.",
            },
        ]

    def segment(self, pixels: np.ndarray, **params) -> np.ndarray:
        """Applique le mélange gaussien sur les pixels.

        Args:
            pixels: tableau (N, 3) normalisé [0, 1].
            **params: n_components, covariance_type, max_iter.

        Returns:
            Labels (N,).
        """
        model = GaussianMixture(
            n_components=params.get("n_components", 3),
            covariance_type=params.get("covariance_type", "full"),
            max_iter=params.get("max_iter", 100),
            random_state=42,
        )
        self.labels_ = model.fit_predict(pixels)
        self.get_n_clusters()
        return self.labels_
