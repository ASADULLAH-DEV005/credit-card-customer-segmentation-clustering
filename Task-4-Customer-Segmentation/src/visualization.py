"""Visualization helpers for customer segmentation."""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage

from .clustering import ClusterEvaluation

sns.set_theme(style="whitegrid")


def save_elbow_curve(evaluation: ClusterEvaluation, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(evaluation.k_values, evaluation.inertias, marker="o", linewidth=2, color="#1f77b4")
    ax.set_title("K-Means Elbow Curve", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia")
    ax.set_xticks(evaluation.k_values)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_silhouette_curve(evaluation: ClusterEvaluation, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(evaluation.k_values, evaluation.silhouette_scores, marker="o", linewidth=2, color="#2ca02c")
    best_index = evaluation.silhouette_scores.index(max(evaluation.silhouette_scores))
    best_k = evaluation.k_values[best_index]
    ax.scatter(best_k, evaluation.silhouette_scores[best_index], color="#d62728", s=90, zorder=5, label=f"Best k={best_k}")
    ax.set_title("Silhouette Score by Cluster Count", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(evaluation.k_values)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_cluster_heatmap(profile: pd.DataFrame, output_path: Path) -> None:
    standardized_profile = ((profile - profile.mean()) / profile.std(ddof=0)).fillna(0)
    fig, ax = plt.subplots(figsize=(16, 8))
    sns.heatmap(standardized_profile, cmap="RdYlGn", center=0, annot=True, fmt=".2f", linewidths=0.5, ax=ax)
    ax.set_title("Cluster Feature Profile (Standardized Mean)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Features")
    ax.set_ylabel("Cluster")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_dendrogram(scaled_features: pd.DataFrame, output_path: Path) -> None:
    sample = scaled_features.sample(n=300, random_state=42)
    linked = linkage(sample, method="ward")
    fig, ax = plt.subplots(figsize=(12, 7))
    dendrogram(linked, ax=ax, truncate_mode="level", p=5, no_labels=True)
    threshold = linked[-2, 2]
    ax.axhline(y=threshold, color="#d62728", linestyle="--", linewidth=2, label="Chosen cut")
    ax.set_title("Hierarchical Clustering Dendrogram (300-sample Ward linkage)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Cluster or Sample Group")
    ax.set_ylabel("Ward Distance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_cluster_distribution(counts: pd.Series, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    counts.sort_index().plot(kind="bar", ax=ax, color="#4c78a8")
    ax.set_title("Customer Distribution by Cluster", fontsize=14, fontweight="bold")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of Customers")
    for container in ax.containers:
        ax.bar_label(container, fmt="%d")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_cluster_comparison(comparison: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(comparison, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("K-Means vs Hierarchical Cluster Cross-Tabulation", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hierarchical Cluster")
    ax.set_ylabel("K-Means Cluster")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
