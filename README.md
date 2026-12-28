# Artist Classification on WikiArt

[Joe Chen’s project portfolio](https://holdwoodd.github.io/#wikiart) · [Project report (PDF)](https://holdwoodd.github.io/wikiart-report.pdf)

**April 2026 · Team project**

This project compares classical machine learning and deep learning methods for identifying the artist of a painting. The team curated a balanced WikiArt subset of 1,000 paintings by Van Gogh, Hokusai, Monet, Picasso, and Rembrandt. On the held-out test split, the ResNet-18 model achieved 74.0% accuracy, compared with 63.5% for Random Forest, the strongest classical baseline.

## Team and individual contributions

This was a collaborative project by Zhuo (Joe) Chen, Luoming Lin, Chengxuan Ma, and Xinyue Zhang.

My main contributions were designing the research question, collecting and curating the dataset, and developing and evaluating models including Gaussian Naive Bayes and the ResNet-18 CNN. Other teammates led feature engineering, including the handcrafted image descriptors used by the classical models.

## Repository contents

- `1_Small_Wiki_Set.ipynb` and `2_Sampling.ipynb` cover dataset preparation and sampling.
- `Classic Models.ipynb` and `CNN.ipynb` contain the classical model and CNN workflows.
- `feature.py` and `compare_features.py` contain feature extraction and comparison code.
- Dataset source: [WikiArt on Kaggle](https://www.kaggle.com/datasets/steubk/wikiart). The preparation notebooks document the subset used in the project.

This repository presents the April 2026 team project for portfolio review.

## Sample manifest and data split

[`samples.csv`](samples.csv) lists the exact image filenames from the curated
subset, artist labels, alphabetical class IDs, and a reproducible train,
validation, and test assignment. Paths are relative to the extracted
`WikiArt_128` directory.

We have not verified redistribution permission for the WikiArt images, so
the resized dataset is not included in this public repository. We provide
only the sample manifest, class labels, and data split. See
[WikiArt's terms](https://www.wikiart.org/en/terms-of-use).

The split uses sorted paths, stratification, and the notebooks' seed (42) and
split proportions (64/16/20). The original notebooks read filenames in
filesystem order and did not export per-image assignments. This manifest
therefore documents a reproducible reconstruction and may differ from the
historical split behind the reported results.

To regenerate it with the original archive and scikit-learn installed, run
`python build_manifest.py /path/to/WikiArt_128.zip`.

## Open-access examples

These illustrations use open-access digital images
from the Art Institute of Chicago collection. They illustrate four artist classes
and are separate from the WikiArt files in the sample manifest.

| Artwork | 128 × 128 image | Source |
| --- | --- | --- |
| Claude Monet, *Water Lilies* | [JPEG](examples/monet-water-lilies.jpg) | [Art Institute of Chicago](https://www.artic.edu/artworks/16568) |
| Vincent van Gogh, *Self-Portrait* | [JPEG](examples/van-gogh-self-portrait.jpg) | [Art Institute of Chicago](https://www.artic.edu/artworks/80607) |
| Katsushika Hokusai, *The Great Wave* | [JPEG](examples/hokusai-great-wave.jpg) | [Art Institute of Chicago](https://www.artic.edu/artworks/24645) |

### Larger images

- [Water Lilies](examples/full/monet-water-lilies.jpg)
- [Self-Portrait](examples/full/van-gogh-self-portrait.jpg)
- [The Great Wave](examples/full/hokusai-great-wave.png)
- [Old Man with a Gold Chain](examples/full/rembrandt-old-man.jpg) · [Art Institute of Chicago](https://www.artic.edu/artworks/95998)
