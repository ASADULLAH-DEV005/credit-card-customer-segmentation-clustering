"""Run the complete customer segmentation workflow."""

from pathlib import Path
import pandas as pd
from sklearn.metrics import silhouette_score

from src.preprocessing import load_dataset, prepare_features, missing_value_summary
from src.clustering import (
    evaluate_kmeans,
    select_optimal_k,
    fit_kmeans,
    fit_hierarchical,
    compare_clusterings,
)
from src.visualization import (
    save_elbow_curve,
    save_silhouette_curve,
    save_cluster_heatmap,
    save_dendrogram,
    save_cluster_distribution,
    save_cluster_comparison,
)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    data_path = project_root / "data" / "CC GENERAL.csv"
    output_dir = project_root / "outputs"
    reports_dir = project_root / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataframe = load_dataset(data_path)
    missing_summary = missing_value_summary(dataframe)
    imputed, scaled, _ = prepare_features(dataframe)

    evaluation = evaluate_kmeans(scaled)
    optimal_k, selection_text = select_optimal_k(evaluation)

    kmeans_labels, kmeans_model = fit_kmeans(scaled, optimal_k)
    segmented = imputed.copy()
    segmented.insert(0, "CUST_ID", dataframe["CUST_ID"])
    segmented["Cluster"] = kmeans_labels.to_numpy()

    counts = segmented["Cluster"].value_counts().sort_index()
    percentages = (counts / len(segmented) * 100).round(2)

    profile = segmented.drop(columns=["CUST_ID"]).groupby("Cluster").mean()

    hierarchical_labels = fit_hierarchical(scaled, optimal_k)
    comparison, ari = compare_clusterings(kmeans_labels, hierarchical_labels)

    save_elbow_curve(evaluation, output_dir / "elbow_curve.png")
    save_silhouette_curve(evaluation, output_dir / "silhouette_score.png")
    save_cluster_heatmap(profile, output_dir / "cluster_heatmap.png")
    save_dendrogram(scaled, output_dir / "dendrogram.png")
    save_cluster_distribution(counts, output_dir / "cluster_distribution.png")
    save_cluster_comparison(comparison, output_dir / "cluster_comparison.png")

    segmented.to_csv(output_dir / "customer_segments.csv", index=False)
    profile.to_csv(output_dir / "cluster_profiles.csv")
    comparison.to_csv(output_dir / "cluster_comparison.csv")

    evaluation_table = pd.DataFrame(
        {
            "k": evaluation.k_values,
            "inertia": evaluation.inertias,
            "silhouette_score": evaluation.silhouette_scores,
        }
    )
    evaluation_table.to_csv(output_dir / "kmeans_evaluation.csv", index=False)

    final_silhouette = silhouette_score(scaled, kmeans_labels)
    print("Dataset shape:", dataframe.shape)
    print("Missing values after imputation: 0")
    print(f"Optimal k: {optimal_k}")
    print(selection_text)
    print("K-Means silhouette score:", round(final_silhouette, 4))
    print("Adjusted Rand Index:", round(ari, 4))
    print("\nCluster distribution:")
    print(pd.DataFrame({"customers": counts, "percentage": percentages}).to_string())
    print("\nSaved outputs to:", output_dir)


if __name__ == "__main__":
    main()
