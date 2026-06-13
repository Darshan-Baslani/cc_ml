"""
Program 9: Evaluate model performance using confusion matrix, accuracy, precision, recall, F1-score.

This program provides an in-depth look at model evaluation metrics for binary classification. It:
1. Generates a synthetic dataset for binary classification.
2. Fits a Random Forest classifier.
3. Obtains actual predictions and predicted probabilities on the test set.
4. Performs manual mathematical calculation of:
   - Accuracy, Precision, Recall, and F1-score.
5. Verifies manual calculations using scikit-learn's metrics.
6. Visualizes three key evaluation plots:
   - Heatmap of the Confusion Matrix (TP, TN, FP, FN)
   - ROC (Receiver Operating Characteristic) Curve with AUC score
   - Precision-Recall Curve
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics

def main():
    print("=" * 60)
    print(" PROGRAM 9: COMPREHENSIVE MODEL EVALUATION ".center(60, "="))
    print("=" * 60)

    # 1. Generate a synthetic binary classification dataset (1000 samples, 10 features)
    X, y = make_classification(
        n_samples=1000, n_features=10, n_classes=2, 
        weights=[0.6, 0.4], random_state=42  # slightly imbalanced to make metrics interesting
    )
    
    # 2. Train-test split (75% train, 25% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    # 3. Fit a Random Forest Classifier
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train)
    
    # 4. Predict class labels and probabilities on test set
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]  # Probabilities of the positive class

    # 5. Extract Confusion Matrix values manually
    # True Negatives (TN), False Positives (FP), False Negatives (FN), True Positives (TP)
    cm = metrics.confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print("\n[INFO] Confusion Matrix Breakdown:")
    print(f"  - True Negatives (TN):  {tn} (Actual Negative predicted as Negative)")
    print(f"  - False Positives (FP): {fp} (Actual Negative predicted as Positive - Type I error)")
    print(f"  - False Negatives (FN): {fn} (Actual Positive predicted as Negative - Type II error)")
    print(f"  - True Positives (TP):  {tp} (Actual Positive predicted as Positive)")
    
    # 6. Manual math calculations
    print("\n[INFO] Step-by-Step Manual Calculations:")
    
    manual_accuracy = (tp + tn) / (tp + tn + fp + fn)
    print(f"  - Accuracy = (TP + TN) / (TP + TN + FP + FN)")
    print(f"             = ({tp} + {tn}) / ({tp} + {tn} + {fp} + {fn}) = {manual_accuracy:.5f}")
    
    manual_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    print(f"  - Precision = TP / (TP + FP)")
    print(f"              = {tp} / ({tp} + {fp}) = {manual_precision:.5f}")
    
    manual_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"  - Recall = TP / (TP + FN)")
    print(f"           = {tp} / ({tp} + {fn}) = {manual_recall:.5f}")
    
    manual_f1 = 2 * (manual_precision * manual_recall) / (manual_precision + manual_recall) if (manual_precision + manual_recall) > 0 else 0
    print(f"  - F1-Score = 2 * (Precision * Recall) / (Precision + Recall)")
    print(f"             = 2 * ({manual_precision:.4f} * {manual_recall:.4f}) / ({manual_precision:.4f} + {manual_recall:.4f}) = {manual_f1:.5f}")

    # 7. Verification using Scikit-Learn APIs
    print("\n[INFO] Verification with Scikit-Learn Metrics:")
    print(f"  - Sklearn Accuracy:  {metrics.accuracy_score(y_test, y_pred):.5f}")
    print(f"  - Sklearn Precision: {metrics.precision_score(y_test, y_pred):.5f}")
    print(f"  - Sklearn Recall:    {metrics.recall_score(y_test, y_pred):.5f}")
    print(f"  - Sklearn F1-Score:  {metrics.f1_score(y_test, y_pred):.5f}")

    # 8. Visualizing Model Performance Metrics
    print("\n[INFO] Generating plots...")
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', '09_model_evaluation.png')
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Plot 1: Confusion Matrix Heatmap with labels
    cm_labels = np.array([[f"TN\n{tn}", f"FP (Type I)\n{fp}"],
                           [f"FN (Type II)\n{fn}", f"TP\n{tp}"]])
    sns.heatmap(cm, annot=cm_labels, fmt='', cmap='Blues', cbar=False, ax=axes[0],
                xticklabels=['Predicted 0', 'Predicted 1'], yticklabels=['Actual 0', 'Actual 1'],
                annot_kws={'size': 13, 'weight': 'bold'})
    axes[0].set_title("Confusion Matrix Heatmap", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Predicted", fontsize=11)
    axes[0].set_ylabel("Actual", fontsize=11)
    
    # Plot 2: ROC Curve
    fpr, tpr, thresholds_roc = metrics.roc_curve(y_test, y_proba)
    roc_auc = metrics.auc(fpr, tpr)
    axes[1].plot(fpr, tpr, color='darkorange', lw=2.5, label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[1].plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random Guess')
    axes[1].set_xlim([-0.02, 1.02])
    axes[1].set_ylim([-0.02, 1.02])
    axes[1].set_xlabel('False Positive Rate (FPR)', fontsize=11)
    axes[1].set_ylabel('True Positive Rate (TPR / Recall)', fontsize=11)
    axes[1].set_title('ROC (Receiver Operating Characteristic) Curve', fontsize=13, fontweight='bold')
    axes[1].legend(loc="lower right")
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    # Plot 3: Precision-Recall Curve
    precision_vals, recall_vals, thresholds_pr = metrics.precision_recall_curve(y_test, y_proba)
    avg_precision = metrics.average_precision_score(y_test, y_proba)
    axes[2].plot(recall_vals, precision_vals, color='forestgreen', lw=2.5, label=f'AP = {avg_precision:.3f}')
    axes[2].set_xlim([-0.02, 1.02])
    axes[2].set_ylim([-0.02, 1.02])
    axes[2].set_xlabel('Recall (Sensitivity)', fontsize=11)
    axes[2].set_ylabel('Precision (Positive Predictive Value)', fontsize=11)
    axes[2].set_title('Precision-Recall Curve', fontsize=13, fontweight='bold')
    axes[2].legend(loc="lower left")
    axes[2].grid(True, linestyle='--', alpha=0.5)
    
    plt.suptitle("Binary Classifier Evaluation: Confusion Matrix, ROC, & Precision-Recall", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"[SUCCESS] Model Evaluation complete! Plot saved to: {plot_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
