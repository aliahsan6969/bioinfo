"""
Computational Drug Discovery - Part 4: Regression Model with Random Forest
Builds and evaluates a Random Forest regression model to predict pIC50 values
Based on: CDD_ML_Part_4_Acetylcholinesterase_Regression_Random_Forest.ipynb
Author: Data Professor (Chanin Nantasenamat)
Converted to standalone Python script for Windows/VS Code

Requirements:
    pip install pandas numpy scikit-learn matplotlib seaborn scipy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_selection import VarianceThreshold
from scipy import stats
import pickle
import os

# Set random seed for reproducibility
np.random.seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input file from Part 3
INPUT_FILE = 'acetylcholinesterase_06_bioactivity_data_3class_pIC50_pubchem_fp.csv'

# Output files
MODEL_FILE = 'acetylcholinesterase_random_forest_model.pkl'
RESULTS_FILE = 'model_performance_results.csv'

# Model parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 100

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

def load_data(filename):
    """Load the descriptor dataset from Part 3"""
    print("=" * 80)
    print("STEP 1: Loading descriptor dataset")
    print("=" * 80)
    
    try:
        df = pd.read_csv(filename)
        print(f"✓ Loaded dataset: {filename}")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {df.shape[1]}")
        print(f"  Samples: {df.shape[0]}")
        
        # Display first few rows
        print(f"\nFirst few rows:")
        print(df.head())
        
        # Check for target variable
        if 'pIC50' not in df.columns:
            print("\n✗ Error: 'pIC50' column not found!")
            return None
        
        print(f"\npIC50 statistics:")
        print(df['pIC50'].describe())
        
        return df
        
    except FileNotFoundError:
        print(f"\n✗ Error: File not found: {filename}")
        print("\nPlease ensure you have run Part 3 first to generate this file.")
        return None
    except Exception as e:
        print(f"\n✗ Error loading data: {e}")
        return None

# ============================================================================
# STEP 2: PREPARE DATA FOR MODELING
# ============================================================================

def prepare_data(df):
    """
    Prepare X (features) and Y (target) matrices
    Remove low variance features
    """
    print("\n" + "=" * 80)
    print("STEP 2: Preparing data for modeling")
    print("=" * 80)
    
    # Separate features and target
    X = df.drop(columns=['molecule_chembl_id', 'pIC50', 'bioactivity_class'])
    Y = df['pIC50']
    
    print(f"\nInitial feature matrix shape: {X.shape}")
    print(f"Target variable shape: {Y.shape}")
    
    # Remove low variance features
    print("\nRemoving low variance features...")
    selection = VarianceThreshold(threshold=0.01)
    X_filtered = selection.fit_transform(X)
    
    print(f"Features after variance filtering: {X_filtered.shape[1]}")
    print(f"Features removed: {X.shape[1] - X_filtered.shape[1]}")
    
    # Convert back to DataFrame with selected feature names
    selected_features = X.columns[selection.get_support()]
    X_filtered = pd.DataFrame(X_filtered, columns=selected_features)
    
    print(f"\nFinal feature matrix shape: {X_filtered.shape}")
    print(f"Final features: {X_filtered.shape[1]}")
    
    return X_filtered, Y

# ============================================================================
# STEP 3: SPLIT DATA INTO TRAINING AND TEST SETS
# ============================================================================

def split_data(X, Y, test_size=0.2, random_state=42):
    """Split data into training and test sets"""
    print("\n" + "=" * 80)
    print("STEP 3: Splitting data into train and test sets")
    print("=" * 80)
    
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, 
        test_size=test_size, 
        random_state=random_state
    )
    
    print(f"\nTrain/Test split: {int((1-test_size)*100)}% / {int(test_size*100)}%")
    print(f"\nTraining set:")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  Y_train shape: {Y_train.shape}")
    
    print(f"\nTest set:")
    print(f"  X_test shape: {X_test.shape}")
    print(f"  Y_test shape: {Y_test.shape}")
    
    print(f"\nY_train statistics:")
    print(Y_train.describe())
    
    print(f"\nY_test statistics:")
    print(Y_test.describe())
    
    return X_train, X_test, Y_train, Y_test

# ============================================================================
# STEP 4: BUILD RANDOM FOREST MODEL
# ============================================================================

def build_model(X_train, Y_train, n_estimators=100, random_state=42):
    """Build and train Random Forest regression model"""
    print("\n" + "=" * 80)
    print("STEP 4: Building Random Forest regression model")
    print("=" * 80)
    
    print(f"\nModel parameters:")
    print(f"  Algorithm: Random Forest Regressor")
    print(f"  Number of trees (n_estimators): {n_estimators}")
    print(f"  Random state: {random_state}")
    
    # Create model
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1  # Use all CPU cores
    )
    
    print(f"\nTraining model on {X_train.shape[0]} samples...")
    
    # Train model
    model.fit(X_train, Y_train)
    
    print(f"✓ Model training complete!")
    
    # Display model info
    print(f"\nModel information:")
    print(f"  Number of features used: {model.n_features_in_}")
    print(f"  Number of trees: {model.n_estimators}")
    
    return model

# ============================================================================
# STEP 5: EVALUATE MODEL PERFORMANCE
# ============================================================================

def evaluate_model(model, X_train, Y_train, X_test, Y_test):
    """Evaluate model performance on training and test sets"""
    print("\n" + "=" * 80)
    print("STEP 5: Evaluating model performance")
    print("=" * 80)
    
    # Make predictions
    print("\nMaking predictions...")
    Y_train_pred = model.predict(X_train)
    Y_test_pred = model.predict(X_test)
    
    # Calculate metrics for training set
    train_r2 = r2_score(Y_train, Y_train_pred)
    train_mse = mean_squared_error(Y_train, Y_train_pred)
    train_rmse = np.sqrt(train_mse)
    
    # Calculate metrics for test set
    test_r2 = r2_score(Y_test, Y_test_pred)
    test_mse = mean_squared_error(Y_test, Y_test_pred)
    test_rmse = np.sqrt(test_mse)
    
    # Display results
    print("\n" + "-" * 80)
    print("MODEL PERFORMANCE METRICS")
    print("-" * 80)
    
    print("\nTraining Set Performance:")
    print(f"  R² Score:  {train_r2:.4f}")
    print(f"  MSE:       {train_mse:.4f}")
    print(f"  RMSE:      {train_rmse:.4f}")
    
    print("\nTest Set Performance:")
    print(f"  R² Score:  {test_r2:.4f}")
    print(f"  MSE:       {test_mse:.4f}")
    print(f"  RMSE:      {test_rmse:.4f}")
    
    # Check for overfitting
    print("\n" + "-" * 80)
    print("MODEL DIAGNOSIS")
    print("-" * 80)
    
    diff_r2 = train_r2 - test_r2
    print(f"\nR² difference (train - test): {diff_r2:.4f}")
    
    if diff_r2 > 0.1:
        print("⚠️  Warning: Potential overfitting detected!")
        print("   Consider using regularization or reducing model complexity.")
    elif diff_r2 < 0:
        print("⚠️  Unusual: Test performance better than training.")
        print("   This might indicate data leakage or very small dataset.")
    else:
        print("✓ Model appears well-balanced.")
    
    # Store results
    results = {
        'Dataset': ['Training', 'Test'],
        'R2_Score': [train_r2, test_r2],
        'MSE': [train_mse, test_mse],
        'RMSE': [train_rmse, test_rmse]
    }
    
    results_df = pd.DataFrame(results)
    
    return results_df, Y_train_pred, Y_test_pred

# ============================================================================
# STEP 6: VISUALIZE RESULTS
# ============================================================================

def plot_predictions(Y_train, Y_train_pred, Y_test, Y_test_pred):
    """Create scatter plots comparing actual vs predicted values"""
    print("\n" + "=" * 80)
    print("STEP 6: Creating visualization plots")
    print("=" * 80)
    
    # Set style
    sns.set(style='whitegrid')
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Training set plot
    axes[0].scatter(Y_train, Y_train_pred, alpha=0.5, edgecolors='k', s=50)
    axes[0].plot([Y_train.min(), Y_train.max()], 
                 [Y_train.min(), Y_train.max()], 
                 'r--', lw=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual pIC50', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Predicted pIC50', fontsize=12, fontweight='bold')
    axes[0].set_title('Training Set', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Add R² to plot
    train_r2 = r2_score(Y_train, Y_train_pred)
    axes[0].text(0.05, 0.95, f'R² = {train_r2:.4f}', 
                transform=axes[0].transAxes, 
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Test set plot
    axes[1].scatter(Y_test, Y_test_pred, alpha=0.5, edgecolors='k', s=50, color='orange')
    axes[1].plot([Y_test.min(), Y_test.max()], 
                 [Y_test.min(), Y_test.max()], 
                 'r--', lw=2, label='Perfect Prediction')
    axes[1].set_xlabel('Actual pIC50', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Predicted pIC50', fontsize=12, fontweight='bold')
    axes[1].set_title('Test Set', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Add R² to plot
    test_r2 = r2_score(Y_test, Y_test_pred)
    axes[1].text(0.05, 0.95, f'R² = {test_r2:.4f}', 
                transform=axes[1].transAxes, 
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save figure
    output_file = 'random_forest_predictions.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved as: {output_file}")
    
    plt.show()
    print("✓ Plot displayed")

def plot_residuals(Y_train, Y_train_pred, Y_test, Y_test_pred):
    """Create residual plots"""
    print("\nCreating residual plots...")
    
    # Calculate residuals
    train_residuals = Y_train - Y_train_pred
    test_residuals = Y_test - Y_test_pred
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Training residuals
    axes[0].scatter(Y_train_pred, train_residuals, alpha=0.5, edgecolors='k', s=50)
    axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[0].set_xlabel('Predicted pIC50', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Residuals', fontsize=12, fontweight='bold')
    axes[0].set_title('Training Set Residuals', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Test residuals
    axes[1].scatter(Y_test_pred, test_residuals, alpha=0.5, edgecolors='k', s=50, color='orange')
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Predicted pIC50', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Residuals', fontsize=12, fontweight='bold')
    axes[1].set_title('Test Set Residuals', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    output_file = 'random_forest_residuals.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Residual plot saved as: {output_file}")
    
    plt.show()
    print("✓ Residual plot displayed")

# ============================================================================
# STEP 7: FEATURE IMPORTANCE ANALYSIS
# ============================================================================

def analyze_feature_importance(model, feature_names, top_n=20):
    """Analyze and visualize feature importance"""
    print("\n" + "=" * 80)
    print("STEP 7: Analyzing feature importance")
    print("=" * 80)
    
    # Get feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Create DataFrame
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names[indices],
        'Importance': importances[indices]
    })
    
    print(f"\nTop {top_n} most important features:")
    print(feature_importance_df.head(top_n))
    
    # Plot feature importance
    plt.figure(figsize=(10, 8))
    
    top_features = feature_importance_df.head(top_n)
    
    plt.barh(range(top_n), top_features['Importance'], align='center')
    plt.yticks(range(top_n), top_features['Feature'])
    plt.xlabel('Feature Importance', fontsize=12, fontweight='bold')
    plt.ylabel('Features', fontsize=12, fontweight='bold')
    plt.title(f'Top {top_n} Feature Importances', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    # Save figure
    output_file = 'feature_importance.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Feature importance plot saved as: {output_file}")
    
    plt.show()
    print("✓ Feature importance plot displayed")
    
    # Save feature importance to CSV
    feature_importance_df.to_csv('feature_importance.csv', index=False)
    print("✓ Feature importance saved to: feature_importance.csv")
    
    return feature_importance_df

# ============================================================================
# STEP 8: SAVE MODEL
# ============================================================================

def save_model(model, filename):
    """Save trained model to disk"""
    print("\n" + "=" * 80)
    print("STEP 8: Saving model")
    print("=" * 80)
    
    try:
        with open(filename, 'wb') as f:
            pickle.dump(model, f)
        print(f"✓ Model saved to: {filename}")
        
        # Get file size
        file_size = os.path.getsize(filename) / (1024 * 1024)  # Convert to MB
        print(f"  File size: {file_size:.2f} MB")
        
        return True
    except Exception as e:
        print(f"✗ Error saving model: {e}")
        return False

def load_saved_model(filename):
    """Load a saved model from disk"""
    try:
        with open(filename, 'rb') as f:
            model = pickle.load(f)
        print(f"✓ Model loaded from: {filename}")
        return model
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("\n" + "=" * 80)
    print("COMPUTATIONAL DRUG DISCOVERY - PART 4")
    print("Random Forest Regression Model")
    print("=" * 80)
    print("\nThis script builds a Random Forest model to predict pIC50 values")
    print("Target: Acetylcholinesterase inhibitors")
    
    # Step 1: Load data
    df = load_data(INPUT_FILE)
    if df is None:
        return
    
    # Step 2: Prepare data
    X, Y = prepare_data(df)
    
    # Step 3: Split data
    X_train, X_test, Y_train, Y_test = split_data(X, Y, TEST_SIZE, RANDOM_STATE)
    
    # Step 4: Build model
    model = build_model(X_train, Y_train, N_ESTIMATORS, RANDOM_STATE)
    
    # Step 5: Evaluate model
    results_df, Y_train_pred, Y_test_pred = evaluate_model(
        model, X_train, Y_train, X_test, Y_test
    )
    
    # Save results
    results_df.to_csv(RESULTS_FILE, index=False)
    print(f"\n✓ Performance metrics saved to: {RESULTS_FILE}")
    
    # Step 6: Visualize results
    plot_predictions(Y_train, Y_train_pred, Y_test, Y_test_pred)
    plot_residuals(Y_train, Y_train_pred, Y_test, Y_test_pred)
    
    # Step 7: Feature importance
    feature_importance_df = analyze_feature_importance(model, X.columns, top_n=20)
    
    # Step 8: Save model
    save_model(model, MODEL_FILE)
    
    # Final summary
    print("\n" + "=" * 80)
    print("✓ PART 4 COMPLETE!")
    print("=" * 80)
    
    print(f"\nGenerated files:")
    print(f"  1. {MODEL_FILE} - Trained Random Forest model")
    print(f"  2. {RESULTS_FILE} - Performance metrics")
    print(f"  3. random_forest_predictions.png - Actual vs Predicted plots")
    print(f"  4. random_forest_residuals.png - Residual plots")
    print(f"  5. feature_importance.png - Top feature importance plot")
    print(f"  6. feature_importance.csv - Full feature importance list")
    
    print(f"\nModel Performance Summary:")
    print(results_df.to_string(index=False))
    
    print(f"\nNext step: Run Part 5 to compare multiple ML algorithms")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()