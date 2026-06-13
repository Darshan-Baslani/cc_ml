"""
Program 8: Use Support Vector Machine (SVM) for binary classification.

This program demonstrates binary classification using Support Vector Machines (SVM) on the breast cancer dataset. It:
1. Loads the Breast Cancer Wisconsin dataset (binary: Malignant vs. Benign).
2. Performs a train-test split.
3. Standardizes features (crucial for SVM to ensure fair margin maximization).
4. Employs Principal Component Analysis (PCA) to reduce 30-dimensional features to 2D for visualization.
5. Fits a Support Vector Classifier (SVC) using a Radial Basis Function (RBF) kernel.
6. Evaluates performance using accuracy, precision, recall, F1-score, and confusion matrix.
7. Visualizes the complex RBF decision boundary and margins in 2D PCA space.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn import metrics

def main():
    print("=" * 60)
    print(" PROGRAM 8: SUPPORT VECTOR MACHINE (SVM) ".center(60, "="))
    print("=" * 60)

    # 1. Load Breast Cancer dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    target_names = data.target_names  # ['malignant', 'benign']
    
    print(f"\n[INFO] Dataset Summary:")
    print(f"  - Number of samples: {X.shape[0]}")
    print(f"  - Number of features: {X.shape[1]}")
    print(f"  - Classes: {target_names[0]} (0) vs {target_names[1]} (1)")
    print(pd.Series(y).value_counts().rename(index={0: 'Malignant (0)', 1: 'Benign (1)'}))

    # 2. Train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Apply PCA to reduce features to 2D for visual demonstration of SVM boundaries
    # We train the SVM directly on this 2D space to display the decision boundary
    print("\n[INFO] Reducing 30 features to 2D using Principal Component Analysis (PCA)...")
    pca = PCA(n_components=2)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    # Explained variance ratio
    var_exp = pca.explained_variance_ratio_
    print(f"  - Variance explained by PC1: {var_exp[0]*100:.2f}%")
    print(f"  - Variance explained by PC2: {var_exp[1]*100:.2f}%")
    print(f"  - Total explained variance: {sum(var_exp)*100:.2f}%")

    # 5. Fit the Support Vector Classifier with RBF kernel
    print("\n[INFO] Fitting SVM with RBF (Radial Basis Function) kernel...")
    # C controls penalty, gamma controls influence of support vectors
    model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
    model.fit(X_train_pca, y_train)
    
    # 6. Predict on test set
    y_pred = model.predict(X_test_pca)
    
    # 7. Evaluate model
    accuracy = metrics.accuracy_score(y_test, y_pred)
    precision = metrics.precision_score(y_test, y_pred)
    recall = metrics.recall_score(y_test, y_pred)
    f1 = metrics.f1_score(y_test, y_pred)
    conf_matrix = metrics.confusion_matrix(y_test, y_pred)
    
    print("\n[INFO] Model Evaluation on 2D PCA Space (Test Set):")
    print(f"  - Accuracy: {accuracy:.4f}")
    print(f"  - Precision: {precision:.4f}")
    print(f"  - Recall (Sensitivity): {recall:.4f}")
    print(f"  - F1-Score: {f1:.4f}")
    
    print("\n[INFO] Confusion Matrix:")
    print(conf_matrix)
    print("\n[INFO] Detailed Classification Report:")
    print(metrics.classification_report(y_test, y_pred, target_names=target_names))

    # 8. Visualize Decision Boundary in PCA space
    print("\n[INFO] Generating plots...")
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', '08_svm_classification.png')
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left subplot: RBF SVM Decision Boundary and Margins
    # Create grid
    x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
    y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    # Predict decision values to plot decision contours
    Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary and margin lines
    axes[0].contourf(xx, yy, Z, levels=[-100, 0, 100], alpha=0.3, colors=['#FF9999', '#99FF99'])
    # Draw exact boundary line (Z=0) and margins (Z=-1, Z=1)
    contours = axes[0].contour(xx, yy, Z, levels=[-1, 0, 1], colors='black', linestyles=['--', '-', '--'], linewidths=[1, 2.5, 1])
    axes[0].clabel(contours, inline=True, fontsize=10, fmt={-1: 'Margin -1', 0: 'Boundary', 1: 'Margin +1'})
    
    # Scatter training data points
    axes[0].scatter(X_train_pca[y_train == 0, 0], X_train_pca[y_train == 0, 1], 
                    color='red', label=f'{target_names[0]} (Malignant)', edgecolors='k', s=45, alpha=0.6)
    axes[0].scatter(X_train_pca[y_train == 1, 0], X_train_pca[y_train == 1, 1], 
                    color='green', label=f'{target_names[1]} (Benign)', edgecolors='k', s=45, alpha=0.6)
    
    # Highlight support vectors
    axes[0].scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], s=120,
                    facecolors='none', edgecolors='gold', linewidths=1.5, label='Support Vectors')
    
    axes[0].set_title("SVM Decision Boundary in PCA Space", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Principal Component 1 (PC1)")
    axes[0].set_ylabel("Principal Component 2 (PC2)")
    axes[0].legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.9)
    
    # Right subplot: Confusion Matrix Heatmap
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Reds', cbar=False, ax=axes[1],
                xticklabels=target_names, yticklabels=target_names,
                annot_kws={'size': 14, 'weight': 'bold'})
    axes[1].set_title("Confusion Matrix Heatmap", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Predicted Label", fontsize=12)
    axes[1].set_ylabel("True Label", fontsize=12)
    
    plt.suptitle("Support Vector Machine (RBF Kernel) Binary Classification", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"[SUCCESS] SVM complete! Plot saved to: {plot_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
