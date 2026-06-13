"""
Program 4: Use K-Nearest Neighbors (KNN) for classification.

This program demonstrates K-Nearest Neighbors classification on the full Iris dataset. It:
1. Loads the complete Iris dataset (all 3 classes: Setosa, Versicolor, Virginica).
2. Selects Petal Length and Petal Width as features to visualize decision regions.
3. Splits into training and testing sets.
4. Performs feature scaling (StandardScaler), which is critical for distance-based models like KNN.
5. Fits a KNN classifier with K=5.
6. Evaluates the model using accuracy, confusion matrix, precision, recall, and F1-score.
7. Visualizes the 2D decision boundary regions.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics

def main():
    print("=" * 60)
    print(" PROGRAM 4: K-NEAREST NEIGHBORS (KNN) CLASSIFICATION ".center(60, "="))
    print("=" * 60)

    # 1. Load the full Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # 2. Select Petal Length and Petal Width (excellent separation features)
    # Feature indices: 2 (petal length), 3 (petal width)
    selected_features = [2, 3]
    X_subset = X[:, selected_features]
    
    feature_names = [iris.feature_names[i].replace(' (cm)', '').replace(' ', '_') for i in selected_features]
    print(f"\n[INFO] Selected features: {feature_names}")
    print(f"[INFO] Classes: {iris.target_names}")
    print(f"[INFO] Dataset shape: {X.shape}")

    # 3. Train-test split (75% train, 25% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_subset, y, test_size=0.25, random_state=42, stratify=y
    )
    
    # 4. Standardize features (essential for distance calculations in KNN)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Fit the KNN model (let's use K=5)
    k_neighbors = 5
    model = KNeighborsClassifier(n_neighbors=k_neighbors)
    model.fit(X_train_scaled, y_train)
    
    # 6. Predict on the test set
    y_pred = model.predict(X_test_scaled)
    
    # 7. Evaluate performance
    accuracy = metrics.accuracy_score(y_test, y_pred)
    # Using 'weighted' average for precision, recall, f1 to account for multi-class structure
    precision = metrics.precision_score(y_test, y_pred, average='weighted')
    recall = metrics.recall_score(y_test, y_pred, average='weighted')
    f1 = metrics.f1_score(y_test, y_pred, average='weighted')
    conf_matrix = metrics.confusion_matrix(y_test, y_pred)
    
    print("\n[INFO] Model Evaluation on Test Set (Weighted Averages):")
    print(f"  - Chosen K (Neighbors): {k_neighbors}")
    print(f"  - Accuracy: {accuracy:.4f}")
    print(f"  - Precision (Weighted): {precision:.4f}")
    print(f"  - Recall (Weighted): {recall:.4f}")
    print(f"  - F1-Score (Weighted): {f1:.4f}")
    
    print("\n[INFO] Confusion Matrix:")
    print(conf_matrix)
    
    print("\n[INFO] Detailed Classification Report:")
    print(metrics.classification_report(y_test, y_pred, target_names=iris.target_names))

    # 8. Visualize Decision Boundaries
    print("\n[INFO] Generating plots...")
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', '04_knn_classification.png')
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Create grid for decision boundary visualization
    x_min, x_max = X_train_scaled[:, 0].min() - 0.5, X_train_scaled[:, 0].max() + 0.5
    y_min, y_max = X_train_scaled[:, 1].min() - 0.5, X_train_scaled[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    # Predict probabilities or classes over grid
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot contour decision zones
    colors = ['#FFAAAA', '#AAFFAA', '#AAAAFF']
    cmap_light = plt.cm.colors.ListedColormap(colors)
    axes[0].pcolormesh(xx, yy, Z, cmap=cmap_light, shading='auto', alpha=0.5)
    
    # Plot data points
    colors_dark = ['red', 'green', 'blue']
    cmap_dark = plt.cm.colors.ListedColormap(colors_dark)
    
    # Scatter training points
    for idx, name in enumerate(iris.target_names):
        axes[0].scatter(X_train_scaled[y_train == idx, 0], X_train_scaled[y_train == idx, 1], 
                        c=colors_dark[idx], label=f'{name} (Train)', edgecolors='k', s=55)
        
    # Scatter testing points
    for idx, name in enumerate(iris.target_names):
        axes[0].scatter(X_test_scaled[y_test == idx, 0], X_test_scaled[y_test == idx, 1], 
                        c=colors_dark[idx], label=f'{name} (Test)', marker='X', edgecolors='k', s=85)
        
    axes[0].set_title(f"KNN (K={k_neighbors}) Decision Regions", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Petal Length (Standardized)")
    axes[0].set_ylabel("Petal Width (Standardized)")
    axes[0].legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)
    
    # Right subplot: Confusion Matrix Heatmap
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Greens', cbar=False, ax=axes[1],
                xticklabels=iris.target_names, yticklabels=iris.target_names,
                annot_kws={'size': 14, 'weight': 'bold'})
    axes[1].set_title("Confusion Matrix Heatmap", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Predicted Label", fontsize=12)
    axes[1].set_ylabel("True Label", fontsize=12)
    
    plt.suptitle("K-Nearest Neighbors Multiclass Classifier on Iris", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"[SUCCESS] KNN complete! Plot saved to: {plot_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
