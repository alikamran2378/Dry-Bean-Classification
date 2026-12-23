"""
kmeans_module.py  (Student C)
-----------------------------
Job of this module:
  1. Scale the 16 features with StandardScaler
  2. Run K-Means with a fixed number of clusters (7)
  3. Show the cluster assignments and the number of records in each cluster

IMPORTANT: K-Means is UNSUPERVISED. It only groups similar beans together.
The cluster numbers (0 to 6) are just group labels. They are NOT bean varieties
and they do not directly predict the 'Class' column.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

import data_module
from data_module import CHARTS_DIR, TARGET_COLUMN

N_CLUSTERS = 7     # fixed number of clusters (the dataset has 7 varieties)


def run_kmeans_module(df=None):
    """Menu option 3: K-Means clustering."""
    if df is None:
        df = data_module.get_clean_data()

    # Only the 16 measurements are used. The 'Class' column is NOT given to K-Means.
    X, y = data_module.split_features_target(df)

    # K-Means measures distances, so features must be on the same scale.
    # (Area is around 50000 but ShapeFactor1 is around 0.006.)
    X_scaled = StandardScaler().fit_transform(X)

    # Group the beans into 7 clusters.
    model = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=42)
    cluster_ids = model.fit_predict(X_scaled)

    # Put the cluster number next to each bean.
    result = X.copy()
    result["Cluster"] = cluster_ids

    print("\n--- K-MEANS CLUSTERING (7 clusters) ---")
    print("Features used : 16 measurements (scaled with StandardScaler)")
    print("Records used  :", len(result))

    # Cluster assignments (15 random beans, because the file is sorted by class)
    print("\nCluster assignment of 15 randomly chosen beans:")
    preview = result[["Area", "MajorAxisLength", "MinorAxisLength", "Cluster"]].sample(15, random_state=1).sort_index()
    preview["Actual Class (not used by K-Means)"] = y.loc[preview.index].values
    print(preview.to_string())

    # Number of records in each cluster
    counts = result["Cluster"].value_counts().sort_index()
    print("\nNumber of records in each cluster:")
    print(f"{'Cluster':<10}{'Records':>10}{'Percent':>10}")
    for cluster, number in counts.items():
        print(f"{cluster:<10}{number:>10}{100 * number / len(result):>9.1f}%")
    print(f"{'Total':<10}{counts.sum():>10}")

    # Save a bar chart of the cluster sizes
    os.makedirs(CHARTS_DIR, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.bar([str(c) for c in counts.index], counts.values, color="darkorange")
    plt.title("Number of Records in Each K-Means Cluster")
    plt.xlabel("Cluster number")
    plt.ylabel("Number of beans")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "chart6_kmeans_cluster_counts.png"), dpi=120)
    plt.close()
    print("\nChart saved: charts/chart6_kmeans_cluster_counts.png")

    # Simple explanation for the user
    print("\nNOTE: Clusters are groups of similar beans found WITHOUT using the Class column.")
    print("Cluster 0, 1, 2 ... are only group numbers. They do NOT mean a bean variety,")
    print("so K-Means does not directly predict the bean variety. Use KNN for prediction.")

    return result


if __name__ == "__main__":
    run_kmeans_module()
