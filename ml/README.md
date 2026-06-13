# Semester 2 Machine Learning Lab Programs

This repository contains 10 educational Python scripts demonstrating fundamental Machine Learning (ML) techniques. Each script is self-contained, easy to read, implements proper Exploratory Data Analysis (EDA) where appropriate, follows correct ML training workflows (scaling, splitting, regularizing), evaluates models using detailed metrics, and saves high-resolution visualization plots.

All plots are exported to the [plots/](file:///mnt/Code/college_project/sem2_lab_programs/ml/plots) directory.

---

## Directory Structure
- [01_dataset_exploration.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/01_dataset_exploration.py) - EDA and visualization using Pandas, Matplotlib, and Seaborn.
- [02_linear_regression.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/02_linear_regression.py) - Regression predicting exam scores based on study hours.
- [03_logistic_regression.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/03_logistic_regression.py) - Binary classification of Setosa vs. Versicolor Iris flowers.
- [04_knn_classification.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/04_knn_classification.py) - Multiclass classification of the full Iris dataset using KNN.
- [05_decision_tree.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/05_decision_tree.py) - Classification of Iris flowers and visualization of the hierarchical tree structure.
- [06_naive_bayes_spam.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/06_naive_bayes_spam.py) - Text classification pipeline (TF-IDF + Multinomial NB) for spam detection.
- [07_kmeans_clustering.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/07_kmeans_clustering.py) - Unsupervised clustering, elbow method analysis, and silhouette scoring on Iris data.
- [08_svm_classification.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/08_svm_classification.py) - SVM classification with RBF kernel and PCA dimension reduction.
- [09_model_evaluation.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/09_model_evaluation.py) - Deep-dive into metrics: manual derivations vs. scikit-learn APIs, ROC and PR curves.
- [10_cross_validation.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/10_cross_validation.py) - Generalization assessment comparing train-test splits vs. Stratified K-Fold CV.

---

## Detailed Program Summaries & Results

### 1. Dataset Exploration
- **File**: [01_dataset_exploration.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/01_dataset_exploration.py)
- **Concept**: Loads the Iris dataset into a Pandas DataFrame. Performs inspection using `.info()`, `.describe()`, and `.isnull()`.
- **Visualizations Generated**:
  - `plots/01_dataset_exploration.png` (a 4-panel dashboard containing Sepal Length distribution, Petal Length boxplot, Sepal/Petal width scatter plot, and a correlation heatmap).
  - `plots/01_pairplot.png` (a full feature pairwise pairplot color-coded by species).

### 2. Linear Regression
- **File**: [02_linear_regression.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/02_linear_regression.py)
- **Concept**: Models a continuous relationship between study hours and exam score ($Exam\_Score = m \cdot Hours + b + \epsilon$).
- **Results**:
  - Fitted Equation: $Exam\_Score = 7.25 \cdot Hours\_Studied + 26.03$
  - Mean Absolute Error (MAE): **2.9376**
  - Root Mean Squared Error (RMSE): **4.0353**
  - R-squared ($R^2$): **0.9613** (explains 96.1% of the test set variance).
- **Visualization**: `plots/02_linear_regression.png` (regression line overlaying training and test observations).

### 3. Logistic Regression
- **File**: [03_logistic_regression.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/03_logistic_regression.py)
- **Concept**: Binary classifier predicting whether an Iris flower is Setosa (0) or Versicolor (1). Includes feature standardization.
- **Results**:
  - Test Accuracy: **1.0000**
  - F1-Score: **1.0000**
- **Visualization**: `plots/03_logistic_regression.png` (decision boundary line plotted in standardized feature space and a confusion matrix heatmap).

### 4. K-Nearest Neighbors (KNN)
- **File**: [04_knn_classification.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/04_knn_classification.py)
- **Concept**: Multiclass classification using $K=5$. Computes distance-based class assignments with standardized features.
- **Results**:
  - Test Accuracy: **0.9474**
  - F1-Score (Weighted): **0.9474**
- **Visualization**: `plots/04_knn_classification.png` (2D shaded decision regions alongside a confusion matrix heatmap).

### 5. Decision Tree Classifier
- **File**: [05_decision_tree.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/05_decision_tree.py)
- **Concept**: Constructs a tree-based classifier with `entropy` split criterion. Bounds tree depth (`max_depth=3`) to prevent overfitting and ensure readability.
- **Results**:
  - Test Accuracy: **0.8947**
  - Most Informative Feature: Petal Length (Importance: **0.9185**)
- **Visualization**: `plots/05_decision_tree.png` (a diagram showing the decision nodes, split criteria, sample sizes, and entropy values, along with a confusion matrix heatmap).

### 6. Naive Bayes (Text Classification)
- **File**: [06_naive_bayes_spam.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/06_naive_bayes_spam.py)
- **Concept**: Uses a Multinomial Naive Bayes classifier paired with TF-IDF Vectorization to identify spam text. Includes custom prediction validation.
- **Results**:
  - Test Accuracy: **0.6667** (on a small sample dataset)
  - Custom predictions:
    - `"Hey buddy, let's catch up..."` $\rightarrow$ **HAM** (63.2% confidence)
    - `"URGENT: Click here to claim your free cash prize..."` $\rightarrow$ **SPAM** (71.1% confidence)
- **Visualization**: `plots/06_naive_bayes.png` (two bar charts highlighting the top 10 most predictive terms for Ham vs. Spam classes).

### 7. K-Means Clustering
- **File**: [07_kmeans_clustering.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/07_kmeans_clustering.py)
- **Concept**: Unsupervised clustering of features. Employs standard scaling.
- **Results**:
  - Silhouette Score: **0.4599** (indicates strong structure)
  - Contingency matrix highlights that Cluster 1 perfectly maps to Setosa, while Clusters 0 and 2 separate Versicolor and Virginica with some overlap.
- **Visualization**: `plots/07_kmeans.png` (the Elbow Curve showing a distinct bend at $K=3$, and the final cluster assignments highlighting the three centroids).

### 8. Support Vector Machine (SVM)
- **File**: [08_svm_classification.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/08_svm_classification.py)
- **Concept**: Binary classification on the Breast Cancer dataset. Employs PCA for 2D visual projection.
- **Results**:
  - Test Accuracy: **0.9474**
  - F1-Score: **0.9589**
- **Visualization**: `plots/08_svm_classification.png` (2D PCA space showing the non-linear decision boundary, margins, and highlighting the support vectors).

### 9. Comprehensive Model Evaluation
- **File**: [09_model_evaluation.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/09_model_evaluation.py)
- **Concept**: Explains the fundamental mathematical derivations of classification metrics and calculates them both manually and programmatically.
- **Formulas Derived**:
  - **Accuracy**: $\frac{TP + TN}{TP + TN + FP + FN} = 0.94000$
  - **Precision**: $\frac{TP}{TP + FP} = 0.98851$
  - **Recall**: $\frac{TP}{TP + FN} = 0.86000$
  - **F1-Score**: $\frac{2 \cdot Precision \cdot Recall}{Precision + Recall} = 0.91979$
- **Visualization**: `plots/09_model_evaluation.png` (three panel figure containing: Confusion Matrix with cell definitions, ROC curve with AUC score, and a Precision-Recall curve).

### 10. Cross-Validation & Generalization
- **File**: [10_cross_validation.py](file:///mnt/Code/college_project/sem2_lab_programs/ml/10_cross_validation.py)
- **Concept**: Demonstrates how a single train-test split can be noisy and how Stratified K-Fold CV gives a more robust estimate of model generalization.
- **Results**:
  - Single Train-Test Split Accuracy: **0.8889**
  - Stratified 5-Fold Scores: `[0.9667, 0.9667, 0.9333, 1.0000, 0.9000]`
  - Mean CV Accuracy: **0.9533** (StDev: **0.0340**)
- **Visualization**: `plots/10_cross_validation.png` (bar chart of individual fold accuracies showing the mean CV score, standard deviation band, and the single split baseline).

---

## How to Run the Scripts

You can execute any of these scripts individually. All of them are self-contained and run out of the box using Python 3:

```bash
# Example: Run Program 1 (Exploration and EDA)
python3 01_dataset_exploration.py

# Example: Run Program 5 (Decision Tree Classifier)
python3 05_decision_tree.py

# Example: Run Program 9 (Model Evaluation Metrics)
python3 09_model_evaluation.py
```

### Requirements
Ensure the following packages are installed:
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
