# Credit Card Customer Segmentation Using Unsupervised Learning

## Overview

This project identifies meaningful credit-card customer segments using K-Means and Hierarchical clustering. The workflow loads the Kaggle credit-card dataset, imputes missing values, scales features, compares cluster counts, profiles clusters, generates visualizations, and exports the results.

## Business Problem

Banks must distinguish customer behaviors such as high spending, cash advance dependence, regular repayment, inactive usage, and low engagement. Because no target label exists, unsupervised learning is used to discover segments that support targeted marketing, retention, credit-risk review, and customer-service strategies.

## Objectives

- Clean and scale all usable numerical customer features.
- Compare K-Means solutions for k = 2 through 10.
- Select a cluster count using inertia and silhouette evidence.
- Interpret clusters using original-feature averages.
- Compare K-Means with Ward-linkage Agglomerative Clustering.
- Export reproducible CSV results and publication-quality charts.

## Dataset

Source: [Kaggle Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)

The dataset contains 8,950 customer records and the following categories of features:

- Balances and credit limits
- Purchase and cash advance amounts
- Purchase and cash advance frequencies
- Transaction counts
- Payment amounts
- Minimum payment behavior
- Full-payment proportion
- Account tenure

The `CUST_ID` identifier is removed before modeling.

## Algorithms

- K-Means clustering
- Agglomerative Hierarchical clustering with Ward linkage
- Median imputation and standardization
- Silhouette analysis and the elbow method

## Technologies

- Python 3.10+
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- SciPy
- Jupyter Notebook

## Project Structure

```text
Task-4-Customer-Segmentation/
├── data/CC GENERAL.csv
├── notebooks/week4_clustering.ipynb
├── src/
│   ├── preprocessing.py
│   ├── clustering.py
│   └── visualization.py
├── outputs/
├── reports/customer_segmentation_report.md
├── README.md
├── requirements.txt
├── .gitignore
└── main.py
```

## Installation

From the project directory in Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate
python -m pip install -r requirements.txt
```

If `CC GENERAL.csv` is not present, download it from the Kaggle dataset page and place it in `data/`.

## Execution

```powershell
python main.py
```

Launch the notebook with:

```powershell
jupyter notebook notebooks/week4_clustering.ipynb
```

## Outputs

Running `main.py` creates:

- `outputs/customer_segments.csv`
- `outputs/cluster_profiles.csv`
- `outputs/cluster_comparison.csv`
- `outputs/kmeans_evaluation.csv`
- `outputs/elbow_curve.png`
- `outputs/silhouette_score.png`
- `outputs/cluster_heatmap.png`
- `outputs/dendrogram.png`
- `outputs/cluster_distribution.png`
- `outputs/cluster_comparison.png`

## Results and Analysis

The executed dataset contains 8,950 customers. K-Means selected k=3 based on the highest silhouette score (`0.2510`) among k=2–10; the elbow-distance method identified k=4 as a secondary visual candidate. Cluster sizes are 1,275, 6,114, and 1,561 customers (14.25%, 68.31%, and 17.44%). K-Means and Hierarchical Clustering have an Adjusted Rand Index of `0.3597`.

## Business Applications

- Target marketing campaigns by customer segment
- Promote credit or reward products based on purchase patterns
- Identify cash-advance-dependent customers for financial guidance
- Prioritize retention strategies for inactive accounts
- Support segmentation-based credit-risk monitoring

## Limitations

- Clustering reveals associations, not causal relationships.
- Segment behavior may change over time.
- Hierarchical clustering is computationally heavier than K-Means.
- Results may differ if features or preprocessing choices change.
- The dataset does not include demographic or geographic attributes.

## Future Improvements

- Test additional clustering algorithms such as DBSCAN or Gaussian Mixture Models.
- Add temporal transaction data.
- Validate segment stability across bootstrapped samples.
- Build a supervised retention model using learned segments.
- Deploy an API or dashboard for segment monitoring.

## Author

Internship Machine Learning Project — Task 4
