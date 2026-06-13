"""
Program 1: Load and explore a dataset using Pandas and visualize it using Matplotlib/Seaborn.

This program demonstrates Exploratory Data Analysis (EDA) on the classic Iris dataset.
It explores data shapes, missing values, descriptive statistics, and creates visual plots:
1. Feature distributions (Histograms and KDEs)
2. Pair plots showing pairwise feature relationships grouped by species
3. Correlation heatmaps to identify feature collinearity
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

def main():
    print("=" * 60)
    print(" PROGRAM 1: DATA EXPLORATION AND VISUALIZATION ".center(60, "="))
    print("=" * 60)

    # 1. Load the Iris dataset from sklearn and convert to a Pandas DataFrame
    iris = load_iris()
    
    # Feature columns and target target column
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    
    # Map numeric target species to their actual string names
    species_map = {i: name for i, name in enumerate(iris.target_names)}
    df['species_name'] = df['species'].map(species_map)

    # Clean up column names for easier indexing and visualization
    df.columns = [col.replace(' (cm)', '').replace(' ', '_') for col in df.columns]
    
    # 2. Exploratory Data Analysis (EDA)
    print("\n[INFO] First 5 rows of the dataset:")
    print(df.head())
    
    print("\n[INFO] Dataset Info (Columns, Data Types, Non-Null counts):")
    print(df.info())
    
    print("\n[INFO] Checking for missing (null) values in each column:")
    print(df.isnull().sum())
    
    print("\n[INFO] Summary Statistics:")
    print(df.describe())
    
    print("\n[INFO] Class Distribution (Species count):")
    print(df['species_name'].value_counts())

    # Create a directory for saving plots if it doesn't exist
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', '01_dataset_exploration.png')
    
    # 3. Data Visualization
    print("\n[INFO] Generating plots...")
    
    # Set the plotting style and color palette
    sns.set_theme(style="whitegrid")
    
    # Create a multi-plot figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Distribution of Sepal Length by Species
    sns.histplot(data=df, x="sepal_length", hue="species_name", kde=True, ax=axes[0, 0], palette="Set2", multiple="stack")
    axes[0, 0].set_title("Distribution of Sepal Length by Species", fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel("Sepal Length (cm)")
    
    # Plot 2: Distribution of Petal Length by Species
    sns.boxplot(data=df, x="species_name", y="petal_length", ax=axes[0, 1], palette="Set2")
    axes[0, 1].set_title("Boxplot of Petal Length by Species", fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel("Species")
    axes[0, 1].set_ylabel("Petal Length (cm)")
    
    # Plot 3: Scatter Plot of Sepal Width vs Petal Width
    sns.scatterplot(data=df, x="sepal_width", y="petal_width", hue="species_name", style="species_name", ax=axes[1, 0], palette="Set2", s=85)
    axes[1, 0].set_title("Sepal Width vs Petal Width", fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel("Sepal Width (cm)")
    axes[1, 0].set_ylabel("Petal Width (cm)")
    
    # Plot 4: Heatmap of feature correlations
    # Exclude non-numeric columns for correlation
    numerical_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    corr_matrix = df[numerical_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".3f", linewidths=.5, ax=axes[1, 1], cbar_kws={'shrink': .8})
    axes[1, 1].set_title("Correlation Heatmap of Features", fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    # Also generate a standalone Seaborn Pairplot and save it
    pairplot_path = os.path.join('plots', '01_pairplot.png')
    pair_grid = sns.pairplot(df[numerical_cols + ['species_name']], hue="species_name", palette="Set2", diag_kind="kde")
    pair_grid.fig.suptitle("Pairwise Relationships of Iris Features", y=1.02, fontsize=14, fontweight='bold')
    pair_grid.savefig(pairplot_path, dpi=300)
    plt.close()
    
    print(f"[SUCCESS] Exploration complete!")
    print(f"  - Saved main visualization panel to: {plot_path}")
    print(f"  - Saved pairplot visualization to: {pairplot_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
