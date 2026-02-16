"""Utilitaires de manipulation d'images : chargement, reshape, reconstruction, sous-échantillonnage."""

import numpy as np
from PIL import Image
from sklearn.neighbors import KDTree

# Couleur gris foncé attribuée aux pixels de bruit (label -1)
COULEUR_BRUIT = np.array([40, 40, 40], dtype=np.uint8)


def load_image(uploaded_file) -> np.ndarray:
    """Charge un fichier uploadé et le convertit en tableau RGB uint8.

    Args:
        uploaded_file: fichier issu de st.file_uploader.

    Returns:
        Image (H, W, 3) en uint8.
    """
    image = Image.open(uploaded_file).convert("RGB")
    return np.array(image)


def image_to_pixels(image: np.ndarray) -> np.ndarray:
    """Transforme une image (H, W, 3) uint8 en matrice de pixels normalisés.

    Args:
        image: tableau (H, W, 3) uint8.

    Returns:
        Tableau (H*W, 3) float64 normalisé dans [0, 1].
    """
    return image.reshape(-1, image.shape[2]).astype(np.float64) / 255.0


def labels_to_image(labels: np.ndarray, shape: tuple, palette: np.ndarray) -> np.ndarray:
    """Reconstruit une image segmentée à partir des labels et d'une palette.

    Args:
        labels: tableau (N,) de labels entiers.
        shape: (H, W) dimensions de l'image originale.
        palette: tableau (n_clusters, 3) uint8 des couleurs.

    Returns:
        Image segmentée (H, W, 3) uint8.
    """
    # Indexation vectorisée : chaque pixel reçoit la couleur de son cluster
    segmented = palette[labels % len(palette)]
    # Écraser les pixels de bruit (label -1) avec du gris foncé
    segmented[labels == -1] = COULEUR_BRUIT
    return segmented.reshape(*shape, 3)


def subsample_pixels(pixels: np.ndarray, max_pixels: int = 30000) -> tuple:
    """Sous-échantillonne aléatoirement les pixels si nécessaire.

    Args:
        pixels: tableau (N, 3) de pixels normalisés.
        max_pixels: nombre maximal de pixels à conserver.

    Returns:
        Tuple (pixels_échantillonnés, indices) ou (pixels, None) si pas besoin.
    """
    n = pixels.shape[0]
    if n <= max_pixels:
        return pixels, None
    indices = np.random.choice(n, size=max_pixels, replace=False)
    indices.sort()
    return pixels[indices], indices


def reassign_labels(all_pixels: np.ndarray, sampled_pixels: np.ndarray,
                    sampled_labels: np.ndarray) -> np.ndarray:
    """Réassigne les labels à tous les pixels via KDTree.

    Pour les modèles lents qui ont clusterisé un sous-échantillon,
    on attribue à chaque pixel le label de son plus proche voisin échantillonné.

    Args:
        all_pixels: tous les pixels (N, 3).
        sampled_pixels: pixels échantillonnés (M, 3).
        sampled_labels: labels des pixels échantillonnés (M,).

    Returns:
        Tableau de labels (N,) pour tous les pixels.
    """
    tree = KDTree(sampled_pixels)
    _, ind = tree.query(all_pixels, k=1)
    return sampled_labels[ind.flatten()]
