# Music Similarity Clustering and Recommendation

## Project Overview

This project investigates whether unsupervised machine learning and dimensionality reduction can improve content-based music recommendation. The objective is to recommend acoustically similar songs regardless of genre and evaluate whether clustering improves recommendation quality and computational efficiency.

For in depth analysis of datatypes, variables, feature selection, visualization, models and their Hyperparameter tuning could be found here :
https://docs.google.com/document/d/1FuQINHQ41WpYllWf_g-ZuDP3liioCslrCu42uHsDALI/edit?tab=t.0

Download required files and access Jupyter Notebook to follow along.

## Dataset

The project uses the Free Music Archive (FMA) dataset.

- 8,000 songs
- 8 music genres
- 148 selected acoustic features
- Standardized numerical features

Original dataset: https://github.com/mdeff/fma

Download: "fma_metadata.zip"

Extract: "features.cvs" & "tracks.cvs"

## Methodology

- Data preprocessing and exploratory data analysis
- Principal Component Analysis (PCA)
- K-Means clustering
- Agglomerative clustering
- Autoencoder-based dimensionality reduction
- Hyperparameter tuning
- Cluster evaluation and interpretation

The final autoencoder configuration uses a 4-dimensional bottleneck with Leaky ReLU activation and K-Means clustering with K = 2.

## Recommendation Systems

Five recommendation systems were developed:

1. Unrestricted Nearest Neighbors
2. K-Means + Nearest Neighbors
3. Agglomerative + Nearest Neighbors
4. Autoencoder + Nearest Neighbors
5. Autoencoder + K-Means + Nearest Neighbors

## Evaluation

The clustering models were evaluated using Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index, and Adjusted Rand Index.

Recommendation performance was evaluated using 400 query songs, acoustic distances, genre diversity, search time, candidate pool size, and Recall@5 relative to the baseline.

A human listening evaluation was also conducted using eight query songs across eight genres.

## Results

| Recommendation System | Mean Human Similarity (1-5) | Recall@5 |
|---|---:|---:|
| Unrestricted Nearest Neighbors | 3.575 | 1.0000 |
| Agglomerative + NN | 3.500 | 0.8795 |
| K-Means + NN | 3.475 | 0.8540 |
| Autoencoder + NN | 2.775 | 0.0655 |
| Autoencoder + K-Means + NN | 2.775 | 0.0640 |

## Conclusion

Traditional clustering reduced the recommendation search space while maintaining comparable human listening scores to the unrestricted baseline. Although the autoencoder achieved stronger clustering metrics within its learned latent space, its recommendations received lower human similarity ratings.

These findings demonstrate that improved internal clustering metrics do not necessarily translate into improved recommendation quality.

## Future Improvements

Future work would expand the human listening evaluation to include more query songs and multiple independent evaluators.

## Technologies Used

- Python
- Google Colab
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- Matplotlib
- Seaborn

## Running the Project

Open the Jupyter notebook in Google Colab, obtain the required FMA dataset files, update the dataset paths, and execute the notebook cells in order.
