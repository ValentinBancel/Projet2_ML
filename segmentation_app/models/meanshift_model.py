"""Modèle de segmentation par Mean Shift."""

import numpy as np
from sklearn.cluster import MeanShift, estimate_bandwidth

from models.base_model import BaseSegmentationModel
from utils.image_utils import subsample_pixels, reassign_labels


class MeanShiftModel(BaseSegmentationModel):
    """Segmentation d'image via Mean Shift.

    Détecte automatiquement le nombre de clusters via estimation de la bande passante.
    Sous-échantillonnage automatique si > 30 000 pixels.
    """

    MAX_PIXELS = 30000

    def __init__(self):
        super().__init__(name="Mean Shift")

    def get_params_config(self) -> list[dict]:
        """Configuration des paramètres Mean Shift pour l'interface."""
        return [
            {
                "name": "bandwidth",
                "label": "Bande passante (0 = auto)",
                "type": "float",
                "default": 0.0,
                "min": 0.0,
                "max": 2.0,
                "step": 0.01,
                "help": "Rayon du noyau. 0 = estimation automatique.",
            },
            {
                "name": "bin_seeding",
                "label": "Bin seeding",
                "type": "select",
                "default": "Oui",
                "options": ["Oui", "Non"],
                "help": "Accélère l'algorithme en discrétisant l'espace initial.",
            },
        ]

    def segment(self, pixels: np.ndarray, **params) -> np.ndarray:
        """Applique Mean Shift sur les pixels avec sous-échantillonnage si nécessaire.

        Args:
            pixels: tableau (N, 3) normalisé [0, 1].
            **params: bandwidth, bin_seeding.

        Returns:
            Labels (N,).
        """
        bandwidth = params.get("bandwidth", 0.0)
        bin_seeding = params.get("bin_seeding", "Oui") == "Oui"

        # Estimation automatique de la bande passante si demandé
        if bandwidth == 0.0:
            bandwidth = estimate_bandwidth(pixels, quantile=0.2, n_samples=500)
            # Valeur de secours si l'estimation échoue
            if bandwidth == 0.0:
                bandwidth = 0.1

        needs_subsample = pixels.shape[0] > self.MAX_PIXELS

        if needs_subsample:
            sampled_pixels, _ = subsample_pixels(pixels, self.MAX_PIXELS)
            model = MeanShift(bandwidth=bandwidth, bin_seeding=bin_seeding)
            sampled_labels = model.fit_predict(sampled_pixels)
            self.labels_ = reassign_labels(pixels, sampled_pixels, sampled_labels)
        else:
            model = MeanShift(bandwidth=bandwidth, bin_seeding=bin_seeding)
            self.labels_ = model.fit_predict(pixels)

        self.get_n_clusters()
        return self.labels_
