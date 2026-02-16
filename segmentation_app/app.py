"""Application Streamlit de segmentation d'images par clustering non-supervisé."""

import io
import json
import time

import numpy as np
import streamlit as st
from PIL import Image
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from models import KMeansModel, DBSCANModel, GMMModel, MeanShiftModel, AgglomerativeModel
from utils.image_utils import load_image, image_to_pixels, labels_to_image
from utils.palette import get_palette, load_palette
from utils.visualization import plot_clusters_3d, fig_to_bytes

# --- Dictionnaire polymorphique des modèles (JAMAIS de if/elif par modèle) ---
MODELS = {
    "KMeans": KMeansModel(),
    "DBSCAN": DBSCANModel(),
    "GMM": GMMModel(),
    "Mean Shift": MeanShiftModel(),
    "Agglomératif": AgglomerativeModel(),
}

# Noms des palettes disponibles
PALETTE_NAMES = ["Vive", "Pastel", "Terre", "Océan", "Aléatoire"]

# --- Configuration de la page ---
st.set_page_config(
    page_title="Segmentation d'images",
    page_icon="🎨",
    layout="wide",
)

st.title("Segmentation d'images par clustering non-supervisé")

# --- Initialisation du session_state ---
for key in ["segmented_image", "labels", "pixels", "n_clusters", "exec_time",
            "silhouette", "model_name", "plot_bytes", "original_image"]:
    if key not in st.session_state:
        st.session_state[key] = None


# ============================================================================
# SIDEBAR
# ============================================================================

st.sidebar.header("Paramètres")

# 1. Sélection du modèle
model_name = st.sidebar.selectbox("Modèle de clustering", list(MODELS.keys()))
model = MODELS[model_name]

# 2. Paramètres dynamiques du modèle sélectionné
st.sidebar.subheader(f"Paramètres {model.name}")
params = {}
for config in model.get_params_config():
    if config["type"] == "int":
        params[config["name"]] = st.sidebar.slider(
            label=config["label"],
            min_value=config["min"],
            max_value=config["max"],
            value=config["default"],
            step=config["step"],
            help=config.get("help", ""),
        )
    elif config["type"] == "float":
        params[config["name"]] = st.sidebar.slider(
            label=config["label"],
            min_value=float(config["min"]),
            max_value=float(config["max"]),
            value=float(config["default"]),
            step=float(config["step"]),
            help=config.get("help", ""),
        )
    elif config["type"] == "select":
        params[config["name"]] = st.sidebar.selectbox(
            label=config["label"],
            options=config["options"],
            index=config["options"].index(config["default"]),
            help=config.get("help", ""),
        )

# 3. Option ACP
st.sidebar.subheader("Réduction de dimension")
use_pca = st.sidebar.checkbox("Appliquer une ACP avant clustering", value=False)
pca_components = 3
if use_pca:
    pca_components = st.sidebar.slider(
        "Nombre de composantes ACP",
        min_value=2,
        max_value=3,
        value=3,
        help="Nombre de composantes principales à conserver.",
    )

# 4. Palette de couleurs
st.sidebar.subheader("Palette de couleurs")
palette_name = st.sidebar.selectbox("Palette", PALETTE_NAMES)

# Sauvegarde / chargement de palette personnalisée
col_save, col_load = st.sidebar.columns(2)

with col_save:
    if st.session_state.n_clusters is not None:
        palette_data = get_palette(palette_name, st.session_state.n_clusters)
        palette_json = json.dumps({"colors": palette_data.tolist()}, indent=2)
        st.download_button(
            label="💾 Sauvegarder",
            data=palette_json,
            file_name="palette.json",
            mime="application/json",
            use_container_width=True,
        )
    else:
        st.button("💾 Sauvegarder", disabled=True, use_container_width=True)

with col_load:
    uploaded_palette = st.file_uploader(
        "Charger palette JSON",
        type=["json"],
        label_visibility="collapsed",
    )

custom_palette = None
if uploaded_palette is not None:
    try:
        custom_palette = load_palette(uploaded_palette)
        st.sidebar.success(f"Palette chargée : {len(custom_palette)} couleurs.")
    except Exception as e:
        st.sidebar.error(f"Erreur de chargement de la palette : {e}")

# 5. Bouton de segmentation
run_segmentation = st.sidebar.button(
    "🔬 Segmenter",
    type="primary",
    use_container_width=True,
)


# ============================================================================
# ZONE PRINCIPALE
# ============================================================================

# Upload d'image
uploaded_file = st.file_uploader(
    "Choisissez une image à segmenter",
    type=["png", "jpg", "jpeg"],
)

if uploaded_file is not None:
    # Charger et stocker l'image originale
    original_image = load_image(uploaded_file)
    st.session_state.original_image = original_image

    # --- Exécution de la segmentation ---
    if run_segmentation:
        try:
            with st.spinner("Segmentation en cours..."):
                start_time = time.time()

                # Préparer les pixels
                pixels = image_to_pixels(original_image)

                # ACP optionnelle
                if use_pca:
                    pca = PCA(n_components=pca_components)
                    pixels_for_clustering = pca.fit_transform(pixels)
                else:
                    pixels_for_clustering = pixels

                # Exécuter le clustering (polymorphisme)
                labels = model.segment(pixels_for_clustering, **params)

                elapsed = time.time() - start_time
                n_clusters = model.get_n_clusters()

                # Palette de couleurs
                if custom_palette is not None:
                    palette = custom_palette
                    # Compléter si pas assez de couleurs
                    while len(palette) < n_clusters:
                        palette = np.vstack([palette, palette])
                    palette = palette[:n_clusters]
                else:
                    palette = get_palette(palette_name, n_clusters)

                # Reconstruction de l'image segmentée
                h, w = original_image.shape[:2]
                segmented_image = labels_to_image(labels, (h, w), palette)

                # Score de silhouette (sur échantillon de 5000 max)
                sil_score = None
                if n_clusters is not None and n_clusters > 1:
                    n_total = pixels_for_clustering.shape[0]
                    if n_total > 5000:
                        sil_indices = np.random.choice(n_total, size=5000, replace=False)
                        sil_pixels = pixels_for_clustering[sil_indices]
                        sil_labels = labels[sil_indices]
                    else:
                        sil_pixels = pixels_for_clustering
                        sil_labels = labels
                    # Vérifier qu'il y a au moins 2 clusters dans l'échantillon
                    unique_labels = set(sil_labels)
                    unique_labels.discard(-1)
                    if len(unique_labels) > 1:
                        sil_score = silhouette_score(sil_pixels, sil_labels)

                # Visualisation 3D
                fig = plot_clusters_3d(pixels, labels, palette)
                plot_bytes = fig_to_bytes(fig)

                # Stocker dans session_state
                st.session_state.segmented_image = segmented_image
                st.session_state.labels = labels
                st.session_state.pixels = pixels
                st.session_state.n_clusters = n_clusters
                st.session_state.exec_time = elapsed
                st.session_state.silhouette = sil_score
                st.session_state.model_name = model.name
                st.session_state.plot_bytes = plot_bytes

        except Exception as e:
            st.error(f"Erreur lors de la segmentation : {e}")

    # --- Affichage des résultats ---
    col_orig, col_seg = st.columns(2)

    with col_orig:
        st.subheader("Image originale")
        st.image(original_image, use_container_width=True)

    with col_seg:
        st.subheader("Image segmentée")
        if st.session_state.segmented_image is not None:
            st.image(st.session_state.segmented_image, use_container_width=True)
        else:
            st.info("Cliquez sur « Segmenter » pour lancer l'analyse.")

    # --- Métriques ---
    if st.session_state.segmented_image is not None:
        st.subheader("Métriques")
        met_cols = st.columns(4)
        with met_cols[0]:
            st.metric("Modèle", st.session_state.model_name)
        with met_cols[1]:
            st.metric("Clusters", st.session_state.n_clusters)
        with met_cols[2]:
            st.metric("Temps (s)", f"{st.session_state.exec_time:.2f}")
        with met_cols[3]:
            if st.session_state.silhouette is not None:
                st.metric("Score silhouette", f"{st.session_state.silhouette:.3f}")
            else:
                st.metric("Score silhouette", "N/A")

        # --- Visualisation 3D dans un expander ---
        with st.expander("Visualisation 3D des clusters", expanded=False):
            if st.session_state.plot_bytes is not None:
                st.image(st.session_state.plot_bytes, use_container_width=True)
                st.download_button(
                    label="📥 Télécharger le graphique 3D",
                    data=st.session_state.plot_bytes,
                    file_name="clusters_3d.png",
                    mime="image/png",
                )

        # --- Téléchargement de l'image segmentée ---
        seg_pil = Image.fromarray(st.session_state.segmented_image)
        buf = io.BytesIO()
        seg_pil.save(buf, format="PNG")
        st.download_button(
            label="📥 Télécharger l'image segmentée",
            data=buf.getvalue(),
            file_name="image_segmentee.png",
            mime="image/png",
        )

else:
    st.info("Veuillez uploader une image pour commencer.")
