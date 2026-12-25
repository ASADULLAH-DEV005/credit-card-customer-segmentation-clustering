"""K-Means and hierarchical clustering utilities."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


@dataclass
class ClusterEvaluation:
    """Evaluation results for candidate cluster counts."""

    k_values: list[int]
    inertias: list[float]
    silhouette_scores: list[float]


def evaluate_kmeans(
    scaled_features: pd.DataFrame,
    k_values: range = range(2, 11),
) -> ClusterEvaluation:
    """Evaluate K-Means inertia and silhouette score for candidate k values."""
    inertias: list[float] = []
    scores: list[float] = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled_features)
        inertias.append(float(model.inertia_))
        scores.append(float(silhouette_score(scaled_features, labels)))
    return ClusterEvaluation(list(k_values), inertias, scores)


def select_optimal_k(evaluation: ClusterEvaluation) -> tuple[int, str]:
    """Select k using the largest silhouette score with a documented tie-break."""
    best_index = int(np.argmax(evaluation.silhouette_scores))
    silhouette_k = evaluation.k_values[best_index]

    distances = np.array(evaluation.inertias)
    x = np.array(evaluation.k_values)
    line_start = np.array([x[0], distances[0]])
    line_end = np.array([x[-1], distances[-1]])
    line_vector = line_end - line_start
    point_vectors = np.column_stack((x, distances)) - line_start
    cross = np.abs(
        point_vectors[:, 0] * line_vector[1]
        - point_vectors[:, 1] * line_vector[0]
    )
    denominator = np.linalg.norm(line_vector)
    elbow_distances = cross / denominator
    elbow_k = evaluation.k_values[int(np.argmax(elbow_distances))]
    return silhouette_k, f"Silhouette score selected k={silhouette_k}; elbow distance selected k={elbow_k}."


def fit_kmeans(
    scaled_features: pd.DataFrame,
    k: int,
) -> tuple[pd.Series, KMeans]:
    """Fit the final K-Means model and return labels."""
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(scaled_features)
    return pd.Series(labels, index=scaled_features.index, name="Cluster"), model


def fit_hierarchical(
    scaled_features: pd.DataFrame,
    k: int,
) -> pd.Series:
    """Fit Agglomerative Clustering and return labels."""
    model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels = model.fit_predict(scaled_features)
    return pd.Series(labels, index=scaled_features.index, name="Hierarchical_Cluster")


def compare_clusterings(
    kmeans_labels: pd.Series,
    hierarchical_labels: pd.Series,
) -> tuple[pd.DataFrame, float]:
    """Create a cross-tabulation and adjusted Rand index."""
    comparison = pd.crosstab(kmeans_labels, hierarchical_labels)
    ari = adjusted_rand_score(kmeans_labels, hierarchical_labels)
    return comparison, float(ari)
