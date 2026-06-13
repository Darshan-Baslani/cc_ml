"""
Program 5: Apply Decision Tree Classifier on a dataset and visualize the tree.

This program demonstrates classification with a Decision Tree on the Iris dataset. It:
1. Loads the complete Iris dataset.
2. Performs a train-test split (75% train, 25% test).
3. Fits a Decision Tree Classifier (restricting max_depth for visual clarity).
4. Evaluates performance using accuracy, confusion matrix, precision, recall, and F1-score.
5. Visualizes the hierarchical decision tree structure and saves it as a high-resolution image.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn import metrics

def main():
    print("=" * 60)
    print(" PROGRAM 5: DECISION TREE CLASSIFIER ".center(60, "="))
    print("=" * 60)

    # 1. Load the Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    class_names = iris.target_names
    
    print(f"\n[INFO] Dataset description:")
    print(f"  - Features: {feature_names}")
    print(f"  - Classes: {class_names}")
    print(f"  - Number of samples: {len(X)}")

    # 2. Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # 3. Fit Decision Tree Classifier
    # Limit max_depth to 3 to keep the visualization readable and avoid overfitting
    model = DecisionTreeClassifier(max_depth=3, criterion='entropy', random_state=42)
    model.fit(X_train, y_train)
    
    # 4. Predict on the test set
    y_pred = model.predict(X_test)
    
    # 5. Evaluate the model performance
    accuracy = metrics.accuracy_score(y_test, y_pred)
    precision = metrics.precision_score(y_test, y_pred, average='weighted')
    recall = metrics.recall_score(y_test, y_pred, average='weighted')
    f1 = metrics.f1_score(y_test, y_pred, average='weighted')
    conf_matrix = metrics.confusion_matrix(y_test, y_pred)
    
    print("\n[INFO] Model Evaluation on Test Set (Weighted Averages):")
    print(f"  - Tree Max Depth: 3 (Criterion: Entropy)")
    print(f"  - Accuracy: {accuracy:.4f}")
    print(f"  - Precision (Weighted): {precision:.4f}")
    print(f"  - Recall (Weighted): {recall:.4f}")
    print(f"  - F1-Score (Weighted): {f1:.4f}")
    
    print("\n[INFO] Confusion Matrix:")
    print(conf_matrix)
    
    print("\n[INFO] Detailed Classification Report:")
    print(metrics.classification_report(y_test, y_pred, target_names=class_names))
    
    # Print feature importances
    importances = model.feature_importances_
    print("\n[INFO] Feature Importances:")
    for name, imp in zip(feature_names, importances):
        print(f"  - {name}: {imp:.4f}")

    # 6. Visualize the Decision Tree and the Confusion Matrix
    print("\n[INFO] Generating plots...")
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', '05_decision_tree.png')
    
    fig = plt.figure(figsize=(16, 9))
    
    # Create subplots (one wide tree plot and one smaller confusion matrix)
    ax_tree = plt.subplot2grid((1, 3), (0, 0), colspan=2)
    ax_cm = plt.subplot2grid((1, 3), (0, 2))
    
    # Plot the decision tree
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=10,
        ax=ax_tree
    )
    ax_tree.set_title("Visualized Decision Tree Structure (Max Depth = 3)", fontsize=14, fontweight='bold')
    
    # Plot the confusion matrix heatmap
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Oranges', cbar=False, ax=ax_cm,
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={'size': 14, 'weight': 'bold'})
    ax_cm.set_title("Confusion Matrix Heatmap", fontsize=14, fontweight='bold')
    ax_cm.set_xlabel("Predicted Label", fontsize=12)
    ax_cm.set_ylabel("True Label", fontsize=12)
    
    plt.suptitle("Decision Tree Classification & Structure Visualization", fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save the combined visualization
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"[SUCCESS] Decision Tree complete! Plot saved to: {plot_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
