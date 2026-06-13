"""
Program 10: Perform train-test split and cross-validation to assess model generalization.

This program demonstrates how to evaluate machine learning models for generalization:
1. Loads the Iris dataset.
2. Explains and evaluates using a standard single Train-Test Split.
3. Explains and evaluates using Stratified K-Fold Cross-Validation (K=5).
4. Implements a manual loop over K-Fold splits to show how train/val sets change per fold.
5. Computes fold scores, mean score, and standard deviation.
6. Compares this with scikit-learn's built-in cross_val_score.
7. Visualizes the accuracy per fold, the average score, and standard deviation boundary.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def main():
    print("=" * 60)
    print(" PROGRAM 10: CROSS-VALIDATION & MODEL GENERALIZATION ".center(60, "="))
    print("=" * 60)

    # 1. Load Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # 2. Single Train-Test Split (70% train, 30% test)
    print("\n[INFO] METHOD 1: Single Train-Test Split")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    model = RandomForestClassifier(n_estimators=30, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    simple_split_acc = accuracy_score(y_test, y_pred)
    
    print(f"  - Train Set Size: {X_train.shape[0]} | Test Set Size: {X_test.shape[0]}")
    print(f"  - Single Split Accuracy: {simple_split_acc:.4f}")

    # 3. K-Fold Cross Validation (Stratified K-Fold with K=5)
    print("\n[INFO] METHOD 2: Stratified K-Fold Cross-Validation (K=5)")
    print("  (Stratification ensures each fold has the same proportion of classes)")
    
    k_folds = 5
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    fold_accuracies = []
    
    # Manual loop to demonstrate how K-Fold splits work
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        # Split the data into train and validation sets for this fold
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        # Fit model on training fold
        model_fold = RandomForestClassifier(n_estimators=30, random_state=42)
        model_fold.fit(X_train_fold, y_train_fold)
        
        # Predict and evaluate on validation fold
        y_pred_fold = model_fold.predict(X_val_fold)
        fold_acc = accuracy_score(y_val_fold, y_pred_fold)
        fold_accuracies.append(fold_acc)
        
        print(f"  - Fold {fold}: Train size = {len(train_idx)}, Val size = {len(val_idx)} | Accuracy = {fold_acc:.4f}")
        
    fold_accuracies = np.array(fold_accuracies)
    mean_cv = fold_accuracies.mean()
    std_cv = fold_accuracies.std()
    
    print(f"\n[INFO] Cross-Validation Results Summary:")
    print(f"  - Individual Fold Scores: {fold_accuracies}")
    print(f"  - Mean Cross-Validation Accuracy: {mean_cv:.4f}")
    print(f"  - Standard Deviation (Variance):  {std_cv:.4f}")

    # 4. Verify with Sklearn's built-in cross_val_score
    print("\n[INFO] Verification with sklearn's cross_val_score:")
    cv_scores = cross_val_score(
        RandomForestClassifier(n_estimators=30, random_state=42), 
        X, y, cv=skf, scoring='accuracy'
    )
    print(f"  - cross_val_score outputs: {cv_scores}")
    print(f"  - Output Mean Accuracy:  {cv_scores.mean():.4f}")

    # 5. Visualize Results
    print("\n[INFO] Generating plots...")
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', '10_cross_validation.png')
    
    plt.figure(figsize=(10, 6))
    
    # Bar plot for individual folds
    fold_labels = [f"Fold {i}" for i in range(1, k_folds + 1)]
    colors = sns.color_palette("muted", k_folds)
    bars = plt.bar(fold_labels, fold_accuracies, color=colors, edgecolor='black', alpha=0.85, width=0.6)
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f"{height:.3f}", ha='center', va='bottom', fontweight='bold')
        
    # Draw horizontal lines for Mean CV score and Single Split score
    plt.axhline(mean_cv, color='crimson', linestyle='-', linewidth=2.5, 
                label=f'Mean CV Accuracy ({mean_cv:.3f})')
    plt.axhline(simple_split_acc, color='darkblue', linestyle='--', linewidth=2, 
                label=f'Single Split Accuracy ({simple_split_acc:.3f})')
    
    # Fill the standard deviation region around mean CV score
    plt.fill_between(range(-1, k_folds + 1), mean_cv - std_cv, mean_cv + std_cv, 
                     color='crimson', alpha=0.15, label=f'Standard Deviation (±{std_cv:.3f})')
    
    plt.title("Model Validation Comparison: Folds vs. Single Split", fontsize=14, fontweight='bold')
    plt.xlabel("Evaluation Folds", fontsize=12)
    plt.ylabel("Accuracy Score", fontsize=12)
    plt.ylim(min(fold_accuracies.min() - 0.05, simple_split_acc - 0.05, 0.8), 1.05)
    plt.xlim(-0.5, k_folds - 0.5)
    plt.legend(fontsize=11, loc='lower left', frameon=True, facecolor='white', framealpha=0.9)
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"[SUCCESS] Cross-Validation complete! Plot saved to: {plot_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
