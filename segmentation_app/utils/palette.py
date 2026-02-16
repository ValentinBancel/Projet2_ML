"""Gestion des palettes de couleurs pour la segmentation."""

import json
import numpy as np


# Palettes prédéfinies de 20 couleurs RGB chacune
PALETTES = {
    "Vive": [
        [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255],
        [0, 255, 255], [255, 128, 0], [128, 0, 255], [0, 255, 128], [255, 0, 128],
        [128, 255, 0], [0, 128, 255], [255, 64, 64], [64, 255, 64], [64, 64, 255],
        [255, 192, 0], [192, 0, 255], [0, 192, 255], [255, 128, 128], [128, 255, 128],
    ],
    "Pastel": [
        [255, 179, 186], [255, 223, 186], [255, 255, 186], [186, 255, 201], [186, 225, 255],
        [219, 186, 255], [255, 186, 243], [186, 255, 255], [255, 204, 153], [204, 255, 153],
        [153, 204, 255], [255, 153, 204], [204, 153, 255], [153, 255, 204], [255, 230, 179],
        [179, 255, 230], [230, 179, 255], [255, 210, 210], [210, 255, 210], [210, 210, 255],
    ],
    "Terre": [
        [139, 90, 43], [160, 120, 60], [107, 142, 35], [85, 107, 47], [139, 119, 101],
        [205, 175, 149], [210, 180, 140], [188, 143, 143], [160, 82, 45], [128, 128, 0],
        [178, 154, 100], [120, 100, 80], [180, 140, 100], [150, 120, 70], [100, 80, 60],
        [170, 130, 90], [140, 110, 70], [200, 170, 130], [110, 90, 60], [190, 160, 120],
    ],
    "Océan": [
        [0, 49, 83], [0, 80, 115], [0, 105, 148], [0, 128, 167], [0, 150, 199],
        [0, 175, 215], [0, 200, 230], [100, 200, 230], [150, 220, 240], [70, 130, 180],
        [30, 100, 160], [50, 150, 200], [80, 180, 220], [20, 60, 120], [0, 90, 140],
        [40, 120, 180], [60, 160, 210], [90, 190, 230], [10, 70, 130], [110, 210, 240],
    ],
}


def _generate_random_palette(n: int) -> np.ndarray:
    """Génère une palette aléatoire de n couleurs distinctes."""
    rng = np.random.RandomState(42)
    colors = rng.randint(30, 230, size=(n, 3))
    return colors.astype(np.uint8)


def get_palette(name: str, n_clusters: int) -> np.ndarray:
    """Retourne une palette de couleurs sous forme de tableau numpy.

    Args:
        name: nom de la palette ('Vive', 'Pastel', 'Terre', 'Océan', 'Aléatoire').
        n_clusters: nombre de couleurs nécessaires.

    Returns:
        Tableau (n_clusters, 3) uint8.
    """
    if name == "Aléatoire":
        return _generate_random_palette(n_clusters)

    if name not in PALETTES:
        return _generate_random_palette(n_clusters)

    colors = list(PALETTES[name])
    # Répéter la palette si on a besoin de plus de couleurs
    while len(colors) < n_clusters:
        colors = colors + colors
    return np.array(colors[:n_clusters], dtype=np.uint8)


def save_palette(filepath: str, palette: np.ndarray) -> None:
    """Sauvegarde une palette au format JSON.

    Args:
        filepath: chemin du fichier JSON de sortie.
        palette: tableau (n, 3) uint8.
    """
    data = {"colors": palette.tolist()}
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_palette(source) -> np.ndarray:
    """Charge une palette depuis un fichier JSON (chemin ou objet file-like).

    Args:
        source: chemin du fichier (str) ou objet file-like (ex. UploadedFile).

    Returns:
        Tableau (n, 3) uint8.
    """
    if isinstance(source, str):
        with open(source, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json.load(source)
    return np.array(data["colors"], dtype=np.uint8)
