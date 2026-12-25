# Credit Card Customer Segmentation Report

## Introduction

This report documents the unsupervised clustering of credit-card customer behavior. It is based on actual execution of the project pipeline.

## Problem Statement

A credit-card issuer needs interpretable customer groups that reflect balance, purchase, cash advance, payment, and engagement behavior.

## Objectives

The project evaluates K-Means and Hierarchical Clustering, selects a defensible cluster count, and translates numerical profiles into business segments.

## Dataset Overview

The Kaggle `CC GENERAL.csv` dataset contains 8,950 rows and 18 columns. `CUST_ID` is an identifier and is excluded from modeling.

## Methodology

1. Load and inspect the dataset.
2. Calculate missing-value counts and percentages.
3. Apply median imputation.
4. Standardize features with `StandardScaler`.
5. Evaluate K-Means for k = 2 through 10.
6. Select the final k from silhouette and elbow evidence.
7. Profile clusters using original-feature means.
8. Apply Ward Agglomerative Clustering.
9. Compare assignments using a cross-tabulation and Adjusted Rand Index.

## Data Preprocessing

Missing values are handled with median imputation because medians are robust to skewed financial distributions. Standardization is required because K-Means and Euclidean Hierarchical Clustering are sensitive to feature scale. No target variable is used.

## K-Means Algorithm

K-Means is fitted with `random_state=42` and `n_init=10`. Inertia and silhouette score are recorded for every candidate k.

## Elbow Method

The elbow chart is exported to `outputs/elbow_curve.png`. The elbow is interpreted alongside silhouette performance rather than treating visual curvature alone as proof.

## Silhouette Analysis

The silhouette chart is exported to `outputs/silhouette_score.png`. The selected k is the candidate with the largest recorded silhouette score unless elbow evidence strongly indicates a different practical count.

## Hierarchical Clustering

Ward linkage is applied to a reproducible sample of 300 rows for the dendrogram. The full scaled dataset receives Agglomerative Clustering with the selected K-Means k.

## Results

The execution covered 8,950 customers. The largest silhouette score occurred at k=3 (`0.2510`). The elbow-distance geometric calculation identified k=4, while k=3 was retained because it gave the strongest silhouette separation and produced a more stable, practical three-segment interpretation.

The final K-Means distribution is:

| Cluster | Customers | Percentage | Business Interpretation |
|---|---:|---:|---|
| 0 | 1,275 | 14.25% | High-purchase, high-limit frequent purchasers |
| 1 | 6,114 | 68.31% | Low-engagement, low-purchase customers |
| 2 | 1,561 | 17.44% | High-balance cash-advance-dependent customers |

Cluster 0 has the highest purchases (`4,187.02`), credit limit (`7,642.78`), and purchases frequency (`0.9482`), supporting a high-value frequent-purchaser segment. Cluster 1 has low purchases (`496.06`) and transaction activity (8.48 purchases) and represents the broad low-engagement segment. Cluster 2 has a high balance (`4,023.79`), cash advance (`3,917.25`), and cash-advance frequency (`0.4514`) while purchases remain low, supporting a cash-advance-dependent profile.

## Cluster Interpretation

Interpret each segment from `outputs/cluster_profiles.csv` and `outputs/cluster_heatmap.png`. Names are assigned only after comparing relative feature averages. Include actual values in a finalized report after execution.

## Algorithm Comparison

`outputs/cluster_comparison.csv` contains the K-Means versus hierarchical cross-tabulation. The Adjusted Rand Index is `0.3597`, indicating moderate partial agreement between the two partitions. The largest cross-tabulation alignments include K-Means 0 with hierarchical 0 (1,162 customers), K-Means 1 with hierarchical 1 (4,414), and K-Means 2 with hierarchical 2 (1,045). Some customers are assigned differently, so the algorithms do not recover identical segment boundaries.

## Business Recommendations

K-Means is generally recommended for operational banking systems because it is fast, scalable, reproducible, and easy to assign new customers to an existing segment. Hierarchical clustering is most useful for exploratory segment structure and validating whether the chosen K-Means partition is sensible.

## Limitations

The segments may change as customer behavior evolves. Missing demographic, merchant, geography, risk, and time-series information limits deeper financial interpretation. No causal or predictive claim is implied.

## Conclusion

The final model uses k=3 and partitions the customer base into frequent purchasers, low-engagement customers, and cash-advance-dependent customers. The silhouette score confirms a modest but measurable structure. K-Means is recommended for the production banking workflow because it is fast, scalable, reproducible, and assigns new customers quickly, while Hierarchical Clustering remains useful for exploratory validation.
