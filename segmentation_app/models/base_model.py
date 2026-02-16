"""Classe abstraite pour tous les modèles de segmentation par clustering."""

from abc import ABC, abstractmethod
import numpy as np


class BaseSegmentationModel(ABC):
    """Classe de base pour les modèles de segmentation d'images.

    Chaque modèle concret doit implémenter get_params_config() et segment().
    """

    def __init__(self, name: str):
        self.name = name
        self.labels_ = None
        self.n_clusters_ = None

    @abstractmethod
    def get_params_config(self) -> list[dict]:
        """Retourne la configuration des paramètres pour l'interface utilisateur.

        Chaque dict contient :
            - name : nom du paramètre (str)
            - label : libellé affiché (str)
            - type : 'int', 'float' ou 'select'
            - default : valeur par défaut
            - min, max, step : pour les types numériques
            - options : liste de choix pour le type 'select'
            - help : texte d'aide (str)
        """
        pass

    @abstractmethod
    def segment(self, pixels: np.ndarray, **params) -> np.ndarray:
        """Exécute le clustering sur les pixels.

        Args:
            pixels: tableau (N, 3) de pixels normalisés dans [0, 1].
            **params: paramètres spécifiques au modèle.

        Returns:
            Tableau de labels (N,) attribués à chaque pixel.
        """
        pass

    def get_n_clusters(self) -> int:
        """Retourne le nombre de clusters détectés (hors bruit label -1)."""
        if self.labels_ is not None:
            self.n_clusters_ = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        return self.n_clusters_
