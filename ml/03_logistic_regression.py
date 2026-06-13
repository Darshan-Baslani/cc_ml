"""
Program 3: Apply Logistic Regression for binary classification (e.g., Iris or Titanic dataset).

This program demonstrates binary classification using Logistic Regression on the Iris dataset. It:
1. Loads the Iris dataset and filters it to Setosa (0) and Versicolor (1) for binary classification.
2. Selects two features (Sepal Length and Sepal Width) for 2D visualization of the decision boundary.
3. Standardizes the features for regularized logistic regression.
4. Performs a train-test split.
5. Fits a Logistic Regression model.
6. Evaluates using accuracy, confusion matrix, precision, recall, and F1-score.
7. Visualizes the 2D decision boundary line and data points.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

def main():
    print("=" * 60)
    print(" PROGRAM 3: LOGISTIC REGRESSION (BINARY CLASSIFICATION) ".center(60, "="))
    print("=" * 60)

    # 1. Load Iris and filter for two classes: Setosa and Versicolor
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # Filter out class 2 (Virginica) to make it binary classification
    binary_mask = y != 2
    X = X[binary_mask]
    y = y[binary_mask]
    
    feature_names = [name.replace(' (cm)', '').replace(' ', '_') for name in iris.feature_names]
    df = pd.DataFrame(X, columns=feature_names)
    df['species'] = y
    df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor'})

    print(f"\n[INFO] Filtered Dataset Summary:")
    print(f"  - Target classes: {iris.target_names[0]} (0) vs {iris.target_names[1]} (1)")
    print(f"  - Total samples: {df.shape[0]}")
    print(df['species_name'].value_counts())
    
    # 2. Select two features for easy 2D visualization: Sepal Length and Sepal Width
    selected_features = ['sepal_length', 'sepal_width']
    X_subset = df[selected_features].values
    
    # 3. Train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_subset, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 4. Standardize features (essential for regularized models)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Fit the Logistic Regression model
    model = LogisticRegression(solver='liblinear')
    model.fit(X_train_scaled, y_train)
    
    # 6. Predict on the test set
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # 7. Evaluate the model performance
    accuracy = metrics.accuracy_score(y_test, y_pred)
    precision = metrics.precision_score(y_test, y_pred)
    recall = metrics.recall_score(y_test, y_pred)
    f1 = metrics.f1_score(y_test, y_pred)
    conf_matrix = metrics.confusion_matrix(y_test, y_pred)
    
    print("\n[INFO] Model Evaluation on Test Set:")
    print(f"  - Accuracy: {accuracy:.4f}")
    print(f"  - Precision: {precision:.4f}")
    print(f"  - Recall (Sensitivity): {recall:.4f}")
    print(f"  - F1-Score: {f1:.4f}")
    print("\n[INFO] Confusion Matrix:")
    print(conf_matrix)
    print("\n[INFO] Classification Report:")
    print(metrics.classification_report(y_test, y_pred, target_names=['setosa', 'versicolor']))

    # 8. Visualize Decision Boundary
    print("\n[INFO] Generating plots...")
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', '03_logistic_regression.png')
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left subplot: Decision boundary
    # Create a grid to plot the decision boundary
    x_min, x_max = X_train_scaled[:, 0].min() - 0.5, X_train_scaled[:, 0].max() + 0.5
    y_min, y_max = X_train_scaled[:, 1].min() - 0.5, X_train_scaled[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    # Predict over the grid
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot contour and training/test data points
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    
    # Map predictions back to original scale for visualization (inverse transform)
    # We plot in standardized coordinate space as it's cleaner for demonstrating linear boundaries
    scatter_train = axes[0].scatter(X_train_scaled[:, 0], X_train_scaled[:, 1], c=y_train, 
                                    cmap=plt.cm.coolwarm, edgecolors='k', s=60, label='Train')
    scatter_test = axes[0].scatter(X_test_scaled[:, 0], X_test_scaled[:, 1], c=y_test, 
                                   cmap=plt.cm.coolwarm, marker='x', s=80, linewidths=2, label='Test')
    
    # Retrieve model parameters to draw the explicit boundary line: w0*x + w1*y + b = 0 => y = -(w0*x + b)/w1
    coef = model.coef_[0]
    intercept = model.intercept_[0]
    x_vals = np.array(axes[0].get_xlim())
    y_vals = -(coef[0] * x_vals + intercept) / coef[1]
    axes[0].plot(x_vals, y_vals, '--', color='black', linewidth=2, label='Decision Boundary')
    
    axes[0].set_title("Decision Boundary (Standardized Space)", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Sepal Length (Standardized)")
    axes[0].set_ylabel("Sepal Width (Standardized)")
    axes[0].legend(loc='lower left')
    
    # Right subplot: Confusion Matrix Heatmap
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[1],
                xticklabels=['setosa', 'versicolor'], yticklabels=['setosa', 'versicolor'],
                annot_kws={'size': 14, 'weight': 'bold'})
    axes[1].set_title("Confusion Matrix Heatmap", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Predicted Label", fontsize=12)
    axes[1].set_ylabel("True Label", fontsize=12)
    
    plt.suptitle("Logistic Regression Binary Classifier: Setosa vs. Versicolor", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"[SUCCESS] Logistic Regression complete! Plot saved to: {plot_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
