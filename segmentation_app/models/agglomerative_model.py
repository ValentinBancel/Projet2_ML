"""Modèle de segmentation par clustering agglomératif."""

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from models.base_model import BaseSegmentationModel
from utils.image_utils import subsample_pixels, reassign_labels


class AgglomerativeModel(BaseSegmentationModel):
    """Segmentation d'image via clustering agglomératif hiérarchique.

    Très gourmand en RAM. Limité à 10 000 pixels maximum
    avec sous-échantillonnage + réassignation KDTree.
    """

    MAX_PIXELS = 10000

    def __init__(self):
        super().__init__(name="Agglomératif")

    def get_params_config(self) -> list[dict]:
        """Configuration des paramètres du clustering agglomératif."""
        return [
            {
                "name": "n_clusters",
                "label": "Nombre de clusters",
                "type": "int",
                "default": 3,
                "min": 2,
                "max": 20,
                "step": 1,
                "help": "Nombre de segments souhaités.",
            },
            {
                "name": "linkage",
                "label": "Type de liaison",
                "type": "select",
                "default": "ward",
                "options": ["ward", "complete", "average", "single"],
                "help": "Critère de fusion des clusters (ward = variance minimale).",
            },
        ]

    def segment(self, pixels: np.ndarray, **params) -> np.ndarray:
        """Applique le clustering agglomératif avec sous-échantillonnage obligatoire.

        Args:
            pixels: tableau (N, 3) normalisé [0, 1].
            **params: n_clusters, linkage.

        Returns:
            Labels (N,).
        """
        n_clusters = params.get("n_clusters", 3)
        linkage = params.get("linkage", "ward")

        needs_subsample = pixels.shape[0] > self.MAX_PIXELS

        if needs_subsample:
            sampled_pixels, _ = subsample_pixels(pixels, self.MAX_PIXELS)
            model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
            sampled_labels = model.fit_predict(sampled_pixels)
            self.labels_ = reassign_labels(pixels, sampled_pixels, sampled_labels)
        else:
            model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
            self.labels_ = model.fit_predict(pixels)

        self.get_n_clusters()
        return self.labels_
