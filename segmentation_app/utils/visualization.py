"""Visualisation 3D des clusters dans l'espace RGB."""

# Backend non-interactif AVANT tout import matplotlib
import matplotlib
matplotlib.use("Agg")

import io
import numpy as np
import matplotlib.pyplot as plt

from utils.image_utils import COULEUR_BRUIT

# Couleur de bruit normalisée [0, 1] pour matplotlib
_COULEUR_BRUIT_NORM = COULEUR_BRUIT.astype(np.float64) / 255.0


def plot_clusters_3d(pixels: np.ndarray, labels: np.ndarray, palette: np.ndarray,
                     max_points: int = 5000,
                     axis_labels: tuple = ("R", "G", "B")) -> plt.Figure:
    """Crée un nuage de points 3D coloré par cluster.

    Args:
        pixels: tableau (N, 3) de pixels normalisés [0, 1].
        labels: tableau (N,) de labels.
        palette: tableau (n_clusters, 3) uint8 des couleurs.
        max_points: nombre maximal de points à afficher.
        axis_labels: noms des axes (R, G, B).

    Returns:
        Figure matplotlib.
    """
    # Sous-échantillonner pour l'affichage si nécessaire
    if pixels.shape[0] > max_points:
        indices = np.random.choice(pixels.shape[0], size=max_points, replace=False)
        pixels_plot = pixels[indices]
        labels_plot = labels[indices]
    else:
        pixels_plot = pixels
        labels_plot = labels

    # Construire les couleurs par indexation vectorisée
    colors = palette[labels_plot % len(palette)] / 255.0
    colors[labels_plot == -1] = _COULEUR_BRUIT_NORM

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pixels_plot[:, 0], pixels_plot[:, 1], pixels_plot[:, 2],
               c=colors, s=1, alpha=0.6)
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_zlabel(axis_labels[2])
    ax.set_title("Distribution des clusters dans l'espace RGB")
    plt.tight_layout()
    return fig


def fig_to_bytes(fig: plt.Figure) -> bytes:
    """Convertit une figure matplotlib en bytes PNG.

    Args:
        fig: figure matplotlib.

    Returns:
        Contenu PNG en bytes.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()
