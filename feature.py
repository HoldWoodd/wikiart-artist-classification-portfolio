# -*- coding: utf-8 -*-
"""
CSCC11 Project – Artist Classification Feature Extraction Utilities
--------------------------------------------------------------------
Five feature extractors for distinguishing paintings by artist:
    1. extract_raw_pixels    – flattened & normalized pixel values
    2. extract_hog_features  – Histogram of Oriented Gradients
    3. extract_color_hist    – Per-channel RGB color histogram
    4. extract_gabor         – Gabor filter bank texture responses
    5. extract_lbp           – Local Binary Pattern texture descriptor

Usage (quick start)
-------------------
    from features import load_dataset_artist, EXTRACTORS
    X_raw, y, class_names = load_dataset_artist("path/to/dataset")

    # pick any extractor
    X_feat = EXTRACTORS["color_hist"](X_raw)

    # or loop over all five
    for name, fn in EXTRACTORS.items():
        X_feat = fn(X_raw)
        # ... train your model here

Dataset folder structure expected
----------------------------------
    dataset_root/
        van_gogh/
            img001.jpg
            ...
        monet/
            ...
        picasso/
            ...
        rembrandt/
            ...
        dali/
            ...
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from typing import Optional

from skimage.feature import hog, local_binary_pattern
from skimage.color import rgb2gray
from skimage.filters import gabor

from sklearn.manifold import TSNE

# ─────────────────────────────────────────────────────────────
# 0.  CONFIG
# ─────────────────────────────────────────────────────────────

RANDOM_STATE = 42
HEIGHT       = 64
WIDTH        = 64

# Default label map – update artist names to match your folder names exactly
LABEL_MAP = {
    0: "Gogh",
    1: "Hokusai",
    2: "Monet",
    3: "Picasso",
    4: "Rembrandt",
}


# ─────────────────────────────────────────────────────────────
# 1.  DATA LOADER
# ─────────────────────────────────────────────────────────────

def load_dataset_artist(
    data_folder: str,
    image_size: tuple[int, int] = None,   # None → reads HEIGHT, WIDTH from CONFIG
    label_map: dict = None,               # None → reads LABEL_MAP from CONFIG
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load RGB paintings from a folder-per-artist structure and return
    flattened raw pixel arrays ready to be passed into any extractor.

    Parameters
    ----------
    data_folder : str
        Root directory containing one sub-folder per artist.
    image_size : tuple[int, int] or None
        (height, width) to resize every image to.
        Defaults to (HEIGHT, WIDTH) from CONFIG at the top of this file.
    label_map : dict or None
        Mapping {integer_label: "folder_name"}.
        Defaults to LABEL_MAP from CONFIG at the top of this file.

    Returns
    -------
    X : np.ndarray of shape (n_samples, height * width * 3), dtype uint8
        Flattened RGB images.  Pixel values in [0, 255].
    y : np.ndarray of shape (n_samples,), dtype uint8
        Integer class labels corresponding to label_map keys.
    class_names : list[str]
        Ordered list of artist names matching label indices.
    """
    # Read from CONFIG if not explicitly passed in
    if image_size is None:
        image_size = (HEIGHT, WIDTH)
    if label_map is None:
        label_map = LABEL_MAP

    all_images, all_labels = [], []

    for label, artist in label_map.items():
        folder_path = os.path.join(data_folder, artist)

        if not os.path.exists(folder_path):
            print(f"[WARN] Folder not found: {folder_path}")
            continue

        files = [
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ]
        print(f"Loading {artist}: {len(files)} images ...")

        for fname in files:
            fpath = os.path.join(folder_path, fname)
            try:
                img = (
                    Image.open(fpath)
                    .convert("RGB")
                    .resize((image_size[1], image_size[0]))   # PIL uses (w, h)
                )
                img_arr = np.array(img)                        # shape (H, W, 3)
                all_images.append(img_arr.flatten())           # shape (H*W*3,)
                all_labels.append(label)
            except Exception as e:
                print(f"  [WARN] Could not load {fname}: {e}")

    X = np.array(all_images, dtype=np.uint8)
    y = np.array(all_labels,  dtype=np.uint8)

    class_names = [label_map[k] for k in sorted(label_map.keys())]

    print(f"\nDataset summary:")
    print(f"  Total images  : {len(X)}")
    print(f"  Feature shape : {X.shape}")
    print(f"  Classes       : {class_names}")
    for label, artist in sorted(label_map.items()):
        print(f"    {artist}: {(y == label).sum()} samples")

    return X, y, class_names


# ─────────────────────────────────────────────────────────────
# 2.  FEATURE EXTRACTORS
# ─────────────────────────────────────────────────────────────

# ── 2-A  Raw Pixels ──────────────────────────────────────────

def extract_raw_pixels(
    X_flat: np.ndarray,
) -> np.ndarray:
    """
    Normalize flattened RGB pixel values to [0, 1].

    Accuracy expectation : LOWEST
        Raw pixels carry no spatial invariance and are highly sensitive
        to lighting, crop position, and canvas texture.  A linear model
        on raw pixels struggles to find artist-specific patterns.

    Parameters
    ----------
    X_flat : np.ndarray of shape (n_samples, H*W*3), dtype uint8
        Flattened RGB images as returned by load_dataset_artist.

    Returns
    -------
    np.ndarray of shape (n_samples, H*W*3), dtype float32
        Pixel values scaled to [0.0, 1.0].
    """
    return (X_flat.astype(np.float32) / 255.0)


# ── 2-B  HOG ─────────────────────────────────────────────────

def extract_hog_features(
    X_flat: np.ndarray,
    height: int = None,   # None → reads HEIGHT from CONFIG
    width:  int = None,   # None → reads WIDTH from CONFIG
    orientations:     int        = 9,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """
    Histogram of Oriented Gradients computed on the grayscale image.

    HOG captures edge directions and stroke patterns (e.g. Van Gogh's
    swirling brushwork vs Mondrian's straight lines), making it more
    discriminative than raw pixels while remaining fast to compute.

    Accuracy expectation : LOW-MEDIUM
        Better than raw pixels for style edges, but colour-blind –
        misses the vivid palette differences between artists.

    Parameters
    ----------
    X_flat : np.ndarray of shape (n_samples, H*W*3), dtype uint8
    height, width : int
        Spatial dimensions to reshape each flat vector.
    orientations : int
        Number of gradient orientation bins. Default 9.
    pixels_per_cell : tuple[int, int]
        Size (in pixels) of a cell. Default (8, 8).
    cells_per_block : tuple[int, int]
        Number of cells in each block for normalization. Default (2, 2).

    Returns
    -------
    np.ndarray of shape (n_samples, n_hog_features), dtype float64
    """
    if height is None: height = HEIGHT
    if width  is None: width  = WIDTH
    features = []
    for img_flat in X_flat:
        img_rgb  = img_flat.reshape(height, width, 3)
        img_gray = rgb2gray(img_rgb)                  # (H, W) float64 in [0,1]
        feat = hog(
            img_gray,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm="L2-Hys",
        )
        features.append(feat)
    return np.array(features, dtype=np.float64)


# ── 2-C  Color Histogram ──────────────────────────────────────

def extract_color_hist(
    X_flat: np.ndarray,
    height: int = None,   # None → reads HEIGHT from CONFIG
    width:  int = None,   # None → reads WIDTH from CONFIG
    bins:   int = 64,
) -> np.ndarray:
    """
    Concatenated, normalized per-channel (R, G, B) color histogram.

    Artist palettes are highly distinctive: Monet's soft pastels,
    Van Gogh's saturated yellows and blues, Picasso's blue/rose period
    tones. Color histograms capture this global palette signature.

    Accuracy expectation : MEDIUM
        Strong for palette-driven style, but loses all spatial layout –
        two paintings with the same colours in different arrangements
        look identical to this descriptor.

    Parameters
    ----------
    X_flat : np.ndarray of shape (n_samples, H*W*3), dtype uint8
    height, width : int
        Spatial dimensions of each image.
    bins : int
        Number of histogram bins per channel. Default 64.

    Returns
    -------
    np.ndarray of shape (n_samples, 3*bins), dtype float32
        Each row is [hist_R | hist_G | hist_B], normalized to sum ≈ 1
        per channel.
    """
    if height is None: height = HEIGHT
    if width  is None: width  = WIDTH
    features = []
    for img_flat in X_flat:
        img_rgb = img_flat.reshape(height, width, 3)
        hist_channels = []
        for ch in range(3):
            h, _ = np.histogram(img_rgb[:, :, ch], bins=bins, range=(0, 256))
            hist_channels.append(h / (h.sum() + 1e-6))   # normalize
        features.append(np.concatenate(hist_channels))
    return np.array(features, dtype=np.float32)


# ── 2-D  Gabor Filter Bank ────────────────────────────────────

def extract_gabor(
    X_flat: np.ndarray,
    height: int = None,   # None → reads HEIGHT from CONFIG
    width:  int = None,   # None → reads WIDTH from CONFIG
    frequencies: tuple[float, ...] = (0.1, 0.2, 0.4),
    thetas:       tuple[float, ...] = (0, np.pi/4, np.pi/2, 3*np.pi/4),
) -> np.ndarray:
    """
    Gabor filter bank: mean and standard deviation of responses at
    multiple orientations and spatial frequencies.

    Gabor filters mimic primary visual cortex neurons and are highly
    effective at capturing brushstroke texture patterns at different
    scales and orientations.  Van Gogh's thick impasto strokes produce
    very different frequency responses than Monet's fine dabs.

    Accuracy expectation : MEDIUM-HIGH
        Combines spatial frequency AND orientation sensitivity.
        Complements colour histograms well (different failure modes).
        Speed: moderate – O(n_images * n_frequencies * n_thetas).

    Parameters
    ----------
    X_flat : np.ndarray of shape (n_samples, H*W*3), dtype uint8
    height, width : int
        Spatial dimensions of each image.
    frequencies : tuple[float]
        Spatial frequencies for the Gabor kernels. Default (0.1, 0.2, 0.4).
    thetas : tuple[float]
        Orientations in radians. Default 0, 45, 90, 135 degrees.

    Returns
    -------
    np.ndarray of shape (n_samples, 2 * n_frequencies * n_thetas), dtype float32
        Each filter produces a mean and std response → 2 values per filter.
        Default output width: 2 * 3 * 4 = 24 features.
    """
    if height is None: height = HEIGHT
    if width  is None: width  = WIDTH
    features = []
    for img_flat in X_flat:
        img_rgb  = img_flat.reshape(height, width, 3)
        img_gray = rgb2gray(img_rgb)         # (H, W) float64

        row = []
        for freq in frequencies:
            for theta in thetas:
                real, _ = gabor(img_gray, frequency=freq, theta=theta)
                row.append(real.mean())
                row.append(real.std())
        features.append(row)

    return np.array(features, dtype=np.float32)


# ── 2-E  LBP (Local Binary Pattern) ──────────────────────────

def extract_lbp(
    X_flat: np.ndarray,
    height: int = None,   # None → reads HEIGHT from CONFIG
    width:  int = None,   # None → reads WIDTH from CONFIG
    n_points: int  = 24,
    radius:   int  = 3,
    bins:     int  = 64,
) -> np.ndarray:
    """
    Uniform Local Binary Pattern histogram.

    LBP encodes the micro-texture around every pixel by thresholding
    its circular neighbourhood.  It is robust to monotonic illumination
    changes and fast to compute.  Paintings share locally repetitive
    texture patterns tied to an artist's technique (pointillism,
    hatching, impasto), making LBP a useful discriminator.

    Accuracy expectation : MEDIUM-HIGH
        Captures fine brushstroke texture independently of colour and
        global layout.  Complements colour histograms perfectly.
        Speed: FAST – single pass over the image.

    Parameters
    ----------
    X_flat : np.ndarray of shape (n_samples, H*W*3), dtype uint8
    height, width : int
        Spatial dimensions of each image.
    n_points : int
        Number of circularly-symmetric neighbour points. Default 24.
    radius : int
        Radius of the LBP circle in pixels. Default 3.
    bins : int
        Number of histogram bins. Default 64.

    Returns
    -------
    np.ndarray of shape (n_samples, bins), dtype float32
        Normalized LBP histogram per image.
    """
    if height is None: height = HEIGHT
    if width  is None: width  = WIDTH
    features = []
    for img_flat in X_flat:
        img_rgb  = img_flat.reshape(height, width, 3)
        img_gray = rgb2gray(img_rgb)

        lbp = local_binary_pattern(img_gray, n_points, radius, method="uniform")
        hist, _ = np.histogram(lbp, bins=bins, range=(0, n_points + 2))
        hist = hist / (hist.sum() + 1e-6)   # normalize
        features.append(hist)

    return np.array(features, dtype=np.float32)


# ─────────────────────────────────────────────────────────────
# 3.  EXTRACTOR REGISTRY
#     Convenient dict so teammates can loop over all features.
# ─────────────────────────────────────────────────────────────

EXTRACTORS: dict[str, callable] = {
    "raw_pixels":  extract_raw_pixels,
    "hog":         extract_hog_features,
    "color_hist":  extract_color_hist,
    "gabor":       extract_gabor,
    "lbp":         extract_lbp,
}
"""
Expected accuracy ranking (low → high):
    raw_pixels  <  hog  <  color_hist  ≈  lbp  <  gabor
Note: color_hist and lbp are close; their relative order may flip
depending on the specific artists in your dataset.
"""


# ─────────────────────────────────────────────────────────────
# 4.  VISUALIZATION HELPERS
# ─────────────────────────────────────────────────────────────

def show_image(
    x: np.ndarray,
    label: int,
    height: int = None,   # None → reads HEIGHT from CONFIG
    width:  int = None,   # None → reads WIDTH from CONFIG
    label_map: dict = None,
) -> None:
    """Display a single flattened RGB image with its artist label."""
    if height    is None: height    = HEIGHT
    if width     is None: width     = WIDTH
    if label_map is None: label_map = LABEL_MAP
    img = x.reshape(height, width, 3)
    plt.imshow(img)
    plt.title(f"Label {label}: {label_map.get(label, 'unknown')}")
    plt.axis("off")
    plt.show()


def visualize_hog_sample(
    pixel_vector: np.ndarray,
    height: int = None,   # None → reads HEIGHT from CONFIG
    width:  int = None,   # None → reads WIDTH from CONFIG
    title: str = "Image and HOG",
    orientations:     int        = 9,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """
    Plot the original RGB image alongside its HOG visualization.

    Returns
    -------
    np.ndarray
        The extracted HOG feature vector.
    """
    if height is None: height = HEIGHT
    if width  is None: width  = WIDTH
    img_rgb  = pixel_vector.reshape(height, width, 3)
    img_gray = rgb2gray(img_rgb)

    feat, hog_image = hog(
        img_gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        visualize=True,
        block_norm="L2-Hys",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    ax1.imshow(img_rgb);        ax1.set_title("Original"); ax1.axis("off")
    ax2.imshow(hog_image, cmap="gray"); ax2.set_title("HOG"); ax2.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()
    return feat


def visualize_color_hist(
    pixel_vector: np.ndarray,
    height: int = None,   # None → reads HEIGHT from CONFIG
    width:  int = None,   # None → reads WIDTH from CONFIG
    bins:   int = 64,
    title:  str = "Color Histogram",
) -> None:
    """Plot per-channel RGB histogram for one image."""
    if height is None: height = HEIGHT
    if width  is None: width  = WIDTH
    img_rgb = pixel_vector.reshape(height, width, 3)
    colors  = ("red", "green", "blue")
    labels  = ("R", "G", "B")

    plt.figure(figsize=(7, 3))
    for ch, (color, label) in enumerate(zip(colors, labels)):
        h, edges = np.histogram(img_rgb[:, :, ch], bins=bins, range=(0, 256))
        plt.plot(edges[:-1], h / (h.sum() + 1e-6), color=color, label=label)
    plt.title(title)
    plt.xlabel("Pixel value")
    plt.ylabel("Normalized frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()


def visualize_embeddings(
    embeddings: np.ndarray,
    y: np.ndarray,
    feature_name: str = "UNKNOWN",
    label_map: dict = None,   # None → reads LABEL_MAP from CONFIG
) -> None:
    """
    Project embeddings to 2-D with t-SNE and plot a scatter coloured by artist.

    Parameters
    ----------
    embeddings : np.ndarray of shape (n_samples, n_features)
    y : np.ndarray of shape (n_samples,)
    feature_name : str
        Title label describing which feature was used.
    label_map : dict or None
        {integer_label: artist_name}. Defaults to LABEL_MAP from CONFIG.
    """
    if label_map is None: label_map = LABEL_MAP
    print(f"Running t-SNE on {embeddings.shape} array ...")
    reducer      = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=30)
    embeddings2d = reducer.fit_transform(embeddings)

    plt.figure(figsize=(8, 6))
    for label in np.unique(y):
        mask = y == label
        name = label_map.get(int(label), str(label))
        plt.scatter(embeddings2d[mask, 0], embeddings2d[mask, 1],
                    label=name, alpha=0.7, s=20)
    plt.title(f"{feature_name} Features (t-SNE)")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.legend(markerscale=2)
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────
# 5.  QUICK DEMO  (run this file directly to test)
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # -- change this to your actual dataset path --
    DATASET_PATH = "C:/Users/27142/lab1/lab01/lab01/project CSCC11/WikiArt_sampled"

    if not os.path.isdir(DATASET_PATH):
        print(f"Demo: '{DATASET_PATH}' not found. Generating synthetic data instead.")
        # create tiny fake dataset so teammates can test the API
        n = 20
        X_raw = np.random.randint(0, 256, (n, HEIGHT * WIDTH * 3), dtype=np.uint8)
        y     = np.array([i % 5 for i in range(n)], dtype=np.uint8)
        class_names = list(LABEL_MAP.values())
    else:
        X_raw, y, class_names = load_dataset_artist(DATASET_PATH)

    print("\n--- Running all five feature extractors ---")
    for name, fn in EXTRACTORS.items():
        feats = fn(X_raw)
        print(f"  {name:<14}  output shape: {feats.shape}  dtype: {feats.dtype}")

    print("\nDemo complete. Import this module in your notebook to use the extractors.")