"""
Program 7: Perform K-Means Clustering on unlabeled data (e.g., Iris dataset).

This program demonstrates unsupervised clustering using K-Means on the Iris dataset. It:
1. Loads the Iris dataset and drops the labels to simulate unlabeled data.
2. Scales features using StandardScaler.
3. Uses the Elbow Method (plotting inertia for K=1 to 10) to find the optimal number of clusters.
4. Fits the K-Means model with K=3 (since we know there are 3 species).
5. Computes the Silhouette Score to evaluate cluster separation.
6. Compares cluster assignments with true species labels using a contingency matrix (crosstab).
7. Visualizes the Elbow Curve and the final cluster assignments with marked centroids.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def main():
    print("=" * 60)
    print(" PROGRAM 7: K-MEANS CLUSTERING ".center(60, "="))
    print("=" * 60)

    # 1. Load Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    
    print(f"\n[INFO] Dataset details:")
    print(f"  - Features: {feature_names}")
    print(f"  - Number of samples: {len(X)}")
    print(f"  - Note: True labels are hidden from K-Means during training!")

    # 2. Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. Use Elbow Method to find optimal K
    print("\n[INFO] Running K-Means for K=1..10 to compute inertia (Elbow Method)...")
    wcss = []  # Within-Cluster Sum of Squares (Inertia)
    k_range = range(1, 11)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
        
    for k, inertia in zip(k_range, wcss):
        print(f"  - K = {k:<2} | WCSS (Inertia): {inertia:.4f}")
        
    # 4. Fit K-Means with optimal K=3
    print("\n[INFO] Fitting K-Means with K=3...")
    kmeans_opt = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels = kmeans_opt.fit_predict(X_scaled)
    
    # 5. Evaluate clustering performance
    # Silhouette Score ranges from -1 to 1; high values indicate good clustering
    sil_score = silhouette_score(X_scaled, cluster_labels)
    print(f"\n[INFO] Clustering Evaluation:")
    print(f"  - Silhouette Score: {sil_score:.4f} (indicates reasonable structure)")
    
    # 6. Compare with true labels (Contingency Matrix / Crosstab)
    # Note: K-Means cluster numbers (0, 1, 2) are arbitrary and may not line up with true label integers.
    comparison_df = pd.DataFrame({
        'True_Species': [iris.target_names[i] for i in y],
        'KMeans_Cluster': [f'Cluster {c}' for c in cluster_labels]
    })
    crosstab = pd.crosstab(comparison_df['True_Species'], comparison_df['KMeans_Cluster'])
    print("\n[INFO] Contingency Matrix (True Species vs. KMeans Clusters):")
    print(crosstab)
    
    # 7. Visualization: Elbow Plot & Cluster Scatter Plot
    print("\n[INFO] Generating plots...")
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', '07_kmeans.png')
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left subplot: Elbow Curve
    axes[0].plot(k_range, wcss, 'bo-', linewidth=2, markersize=8, color='darkviolet')
    # Annotate K=3 as the elbow point
    axes[0].annotate('Elbow Point (K=3)', xy=(3, wcss[2]), xytext=(5, wcss[2] + 150),
                     arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))
    axes[0].set_title("Elbow Method for Optimal K", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Number of Clusters (K)", fontsize=12)
    axes[0].set_ylabel("Inertia (WCSS)", fontsize=12)
    axes[0].set_xticks(k_range)
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    # Right subplot: Scatter plot of clusters (projected in Petal Length & Petal Width spaces)
    # Petal length is index 2, Petal width is index 3
    petal_length_idx = 2
    petal_width_idx = 3
    
    # Plot clusters
    colors = ['tomato', 'mediumseagreen', 'dodgerblue']
    for cluster_idx in range(3):
        cluster_data = X[cluster_labels == cluster_idx]
        axes[1].scatter(cluster_data[:, petal_length_idx], cluster_data[:, petal_width_idx],
                        color=colors[cluster_idx], label=f'Cluster {cluster_idx}', s=65, edgecolors='k', alpha=0.8)
        
    # Standardize centroids back to original scale to plot them correctly in original scale space
    centroids_scaled = kmeans_opt.cluster_centers_
    centroids_original = scaler.inverse_transform(centroids_scaled)
    
    # Plot Centroids
    axes[1].scatter(centroids_original[:, petal_length_idx], centroids_original[:, petal_width_idx],
                    color='black', marker='X', s=250, label='Centroids', edgecolors='white', linewidths=2)
    
    axes[1].set_title("K-Means Cluster Assignments (K=3)", fontsize=13, fontweight='bold')
    axes[1].set_xlabel(iris.feature_names[petal_length_idx], fontsize=12)
    axes[1].set_ylabel(iris.feature_names[petal_width_idx], fontsize=12)
    axes[1].legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.suptitle("Unsupervised Learning: K-Means Clustering on Iris Dataset", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"[SUCCESS] K-Means Clustering complete! Plot saved to: {plot_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
