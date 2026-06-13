"""
Program 2: Implement Linear Regression on a dataset (e.g., student scores).

This program demonstrates simple linear regression. It:
1. Generates a synthetic dataset of "Hours Studied" vs. "Exam Score".
2. Performs a train-test split.
3. Fits a Linear Regression model.
4. Evaluates performance using Mean Absolute Error (MAE), Mean Squared Error (MSE), 
   Root Mean Squared Error (RMSE), and the R-squared (R2) score.
5. Visualizes the regression line over the training and testing data.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

def main():
    print("=" * 60)
    print(" PROGRAM 2: LINEAR REGRESSION ".center(60, "="))
    print("=" * 60)

    # 1. Generate a synthetic dataset: Hours Studied vs. Exam Score
    np.random.seed(42)  # For reproducibility
    n_samples = 100
    
    # Hours studied ranges from 1 to 10
    hours = np.random.uniform(1.0, 10.0, n_samples)
    
    # Target score is hours * 7.5 + 25 + some normal noise
    noise = np.random.normal(0, 5, n_samples)
    scores = 7.5 * hours + 25 + noise
    
    # Clip scores to be within realistic bounds [0, 100]
    scores = np.clip(scores, 0, 100)

    # Create a DataFrame
    df = pd.DataFrame({
        'Hours_Studied': hours,
        'Exam_Score': scores
    })
    
    print("\n[INFO] First 5 samples of the generated student dataset:")
    print(df.head())
    
    # 2. Split features and target
    X = df[['Hours_Studied']]  # Feature matrix (must be 2D)
    y = df['Exam_Score']       # Target vector
    
    # Perform train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n[INFO] Split dataset into:")
    print(f"  - Training set size: {X_train.shape[0]} samples")
    print(f"  - Testing set size: {X_test.shape[0]} samples")
    
    # 3. Initialize and fit the Linear Regression model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Print the model coefficients
    print("\n[INFO] Model Coefficients:")
    print(f"  - Slope (Coefficient / m): {model.coef_[0]:.4f}")
    print(f"  - Intercept (b): {model.intercept_:.4f}")
    print(f"  - Derived Equation: Exam_Score = {model.coef_[0]:.2f} * Hours_Studied + {model.intercept_:.2f}")
    
    # 4. Make predictions on the test set
    y_pred = model.predict(X_test)
    
    # 5. Evaluate the model performance
    mae = metrics.mean_absolute_error(y_test, y_pred)
    mse = metrics.mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = metrics.r2_score(y_test, y_pred)
    
    print("\n[INFO] Model Evaluation on Test Set:")
    print(f"  - Mean Absolute Error (MAE): {mae:.4f}")
    print(f"  - Mean Squared Error (MSE): {mse:.4f}")
    print(f"  - Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"  - R-squared (R2 Score): {r2:.4f} (explains {r2*100:.1f}% of variance)")
    
    # Compare actual vs predicted values
    comparison_df = pd.DataFrame({
        'Hours': X_test['Hours_Studied'],
        'Actual_Score': y_test,
        'Predicted_Score': y_pred,
        'Residual': y_test - y_pred
    })
    print("\n[INFO] Actual vs. Predicted values comparison (First 5 test samples):")
    print(comparison_df.head())
    
    # 6. Visualize results
    print("\n[INFO] Generating plot...")
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', '02_linear_regression.png')
    
    plt.figure(figsize=(10, 6))
    
    # Plot training points (blue) and test points (green)
    plt.scatter(X_train, y_train, color='royalblue', alpha=0.7, label='Training Data')
    plt.scatter(X_test, y_test, color='forestgreen', alpha=0.8, edgecolors='black', s=55, label='Testing Data')
    
    # Plot the regression line
    x_line = np.linspace(1, 10, 100).reshape(-1, 1)
    y_line = model.predict(x_line)
    plt.plot(x_line, y_line, color='crimson', linewidth=2.5, label=f'Regression Line (R² = {r2:.2f})')
    
    plt.title("Linear Regression: Hours Studied vs. Exam Score", fontsize=14, fontweight='bold')
    plt.xlabel("Hours Studied", fontsize=12)
    plt.ylabel("Exam Score", fontsize=12)
    plt.xlim(0.5, 10.5)
    plt.ylim(0, 105)
    plt.legend(fontsize=11, loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"[SUCCESS] Linear Regression complete! Plot saved to: {plot_path}")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
