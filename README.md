# Artist Classification on WikiArt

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
