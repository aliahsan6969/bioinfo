"""
Computational Drug Discovery - Part 5: Model Comparison
Compares multiple ML algorithms for predicting pIC50 values
Algorithms: Linear Regression, Random Forest, Support Vector Machine, XGBoost, 
            K-Nearest Neighbors, Decision Tree, Gradient Boosting
Based on: CDD_ML_Part_5_Compare_Regressors
Author: Data Professor (Chanin Nantasenamat)
Converted to standalone Python script for Windows/VS Code

Requirements:
    pip install pandas numpy scikit-learn matplotlib seaborn xgboost lazypredict
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.feature_selection import VarianceThreshold
import time
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input file from Part 3
INPUT_FILE = 'acetylcholinesterase_06_bioactivity_data_3class_pIC50_pubchem_fp.csv'

# Output files
RESULTS_FILE = 'model_comparison_results.csv'
PLOT_FILE = 'model_comparison_plots.png'

# Model parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ============================================================================
# STEP 1: LOAD AND PREPARE DATA
# ============================================================================

def load_and_prepare_data(filename):
    """Load the descriptor dataset and prepare for modeling"""
    print("=" * 80)
    print("STEP 1: Loading and preparing data")
    print("=" * 80)
    
    try:
        df = pd.read_csv(filename)
        print(f"✓ Loaded dataset: {filename}")
        print(f"  Shape: {df.shape}")
        print(f"  Samples: {df.shape[0]}")
        print(f"  Features: {df.shape[1]}")
        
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
        
        # Convert back to DataFrame
        selected_features = X.columns[selection.get_support()]
        X_filtered = pd.DataFrame(X_filtered, columns=selected_features)
        
        # Split data
        print("\nSplitting data into train/test sets (80/20)...")
        X_train, X_test, Y_train, Y_test = train_test_split(
            X_filtered, Y, 
            test_size=TEST_SIZE, 
            random_state=RANDOM_STATE
        )
        
        print(f"  Training samples: {X_train.shape[0]}")
        print(f"  Test samples: {X_test.shape[0]}")
        print(f"  Features: {X_train.shape[1]}")
        
        return X_train, X_test, Y_train, Y_test
        
    except FileNotFoundError:
        print(f"\n✗ Error: File not found: {filename}")
        print("\nPlease ensure you have run Part 3 first.")
        return None, None, None, None
    except Exception as e:
        print(f"\n✗ Error loading data: {e}")
        return None, None, None, None

# ============================================================================
# STEP 2: DEFINE MODELS
# ============================================================================

def get_models():
    """Define all models to be compared"""
    print("\n" + "=" * 80)
    print("STEP 2: Defining models for comparison")
    print("=" * 80)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=RANDOM_STATE),
        'Random Forest': RandomForestRegressor(
            n_estimators=100, 
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE
        ),
        'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=5),
        'Support Vector Machine': SVR(kernel='rbf')
    }
    
    # Try to add XGBoost if available
    try:
        from xgboost import XGBRegressor
        models['XGBoost'] = XGBRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        print("✓ XGBoost is available")
    except ImportError:
        print("⚠️  XGBoost not installed (optional)")
        print("   Install with: pip install xgboost")
    
    print(f"\n✓ Total models to compare: {len(models)}")
    print("\nModels:")
    for i, name in enumerate(models.keys(), 1):
        print(f"  {i}. {name}")
    
    return models

# ============================================================================
# STEP 3: TRAIN AND EVALUATE ALL MODELS
# ============================================================================

def train_and_evaluate_models(models, X_train, X_test, Y_train, Y_test):
    """Train and evaluate all models"""
    print("\n" + "=" * 80)
    print("STEP 3: Training and evaluating all models")
    print("=" * 80)
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n{'-' * 80}")
        print(f"Training: {name}")
        print(f"{'-' * 80}")
        
        try:
            # Train model and measure time
            start_time = time.time()
            model.fit(X_train, Y_train)
            training_time = time.time() - start_time
            
            # Make predictions
            Y_train_pred = model.predict(X_train)
            Y_test_pred = model.predict(X_test)
            
            # Calculate metrics for training set
            train_r2 = r2_score(Y_train, Y_train_pred)
            train_mse = mean_squared_error(Y_train, Y_train_pred)
            train_rmse = np.sqrt(train_mse)
            train_mae = mean_absolute_error(Y_train, Y_train_pred)
            
            # Calculate metrics for test set
            test_r2 = r2_score(Y_test, Y_test_pred)
            test_mse = mean_squared_error(Y_test, Y_test_pred)
            test_rmse = np.sqrt(test_mse)
            test_mae = mean_absolute_error(Y_test, Y_test_pred)
            
            # Store results
            results.append({
                'Model': name,
                'Train_R2': train_r2,
                'Test_R2': test_r2,
                'Train_RMSE': train_rmse,
                'Test_RMSE': test_rmse,
                'Train_MAE': train_mae,
                'Test_MAE': test_mae,
                'Training_Time': training_time
            })
            
            # Store trained model
            trained_models[name] = {
                'model': model,
                'Y_train_pred': Y_train_pred,
                'Y_test_pred': Y_test_pred
            }
            
            # Print results
            print(f"✓ Training complete ({training_time:.2f}s)")
            print(f"\n  Training Set:")
            print(f"    R² Score: {train_r2:.4f}")
            print(f"    RMSE:     {train_rmse:.4f}")
            print(f"    MAE:      {train_mae:.4f}")
            print(f"\n  Test Set:")
            print(f"    R² Score: {test_r2:.4f}")
            print(f"    RMSE:     {test_rmse:.4f}")
            print(f"    MAE:      {test_mae:.4f}")
            
        except Exception as e:
            print(f"✗ Error training {name}: {e}")
            continue
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Sort by Test R² (descending)
    results_df = results_df.sort_values('Test_R2', ascending=False).reset_index(drop=True)
    
    return results_df, trained_models

# ============================================================================
# STEP 4: DISPLAY COMPARISON RESULTS
# ============================================================================

def display_results(results_df):
    """Display comprehensive comparison results"""
    print("\n" + "=" * 80)
    print("STEP 4: Model Comparison Results")
    print("=" * 80)
    
    print("\n" + "=" * 80)
    print("RANKING BY TEST R² SCORE (Higher is Better)")
    print("=" * 80)
    print(results_df[['Model', 'Test_R2', 'Test_RMSE', 'Test_MAE']].to_string(index=False))
    
    print("\n" + "=" * 80)
    print("FULL RESULTS TABLE")
    print("=" * 80)
    print(results_df.to_string(index=False))
    
    # Best model
    best_model = results_df.iloc[0]
    print("\n" + "=" * 80)
    print("🏆 BEST PERFORMING MODEL")
    print("=" * 80)
    print(f"\nModel: {best_model['Model']}")
    print(f"Test R² Score: {best_model['Test_R2']:.4f}")
    print(f"Test RMSE: {best_model['Test_RMSE']:.4f}")
    print(f"Test MAE: {best_model['Test_MAE']:.4f}")
    print(f"Training Time: {best_model['Training_Time']:.2f}s")
    
    # Check for overfitting
    r2_diff = best_model['Train_R2'] - best_model['Test_R2']
    if r2_diff > 0.1:
        print(f"\n⚠️  Warning: Potential overfitting (R² diff: {r2_diff:.4f})")
    else:
        print(f"\n✓ Well-generalized model (R² diff: {r2_diff:.4f})")
    
    return best_model

# ============================================================================
# STEP 5: VISUALIZE COMPARISON
# ============================================================================

def plot_model_comparison(results_df, trained_models, Y_train, Y_test):
    """Create comprehensive visualization of model comparison"""
    print("\n" + "=" * 80)
    print("STEP 5: Creating comparison visualizations")
    print("=" * 80)
    
    # Set style
    sns.set(style='whitegrid')
    
    # Create figure with subplots
    fig = plt.figure(figsize=(18, 12))
    
    # 1. R² Score Comparison (Training vs Test)
    ax1 = plt.subplot(2, 3, 1)
    x = np.arange(len(results_df))
    width = 0.35
    ax1.bar(x - width/2, results_df['Train_R2'], width, label='Training', alpha=0.8)
    ax1.bar(x + width/2, results_df['Test_R2'], width, label='Test', alpha=0.8)
    ax1.set_xlabel('Model', fontweight='bold')
    ax1.set_ylabel('R² Score', fontweight='bold')
    ax1.set_title('R² Score Comparison', fontweight='bold', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(results_df['Model'], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. RMSE Comparison
    ax2 = plt.subplot(2, 3, 2)
    ax2.bar(x - width/2, results_df['Train_RMSE'], width, label='Training', alpha=0.8)
    ax2.bar(x + width/2, results_df['Test_RMSE'], width, label='Test', alpha=0.8)
    ax2.set_xlabel('Model', fontweight='bold')
    ax2.set_ylabel('RMSE', fontweight='bold')
    ax2.set_title('RMSE Comparison (Lower is Better)', fontweight='bold', fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(results_df['Model'], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Training Time Comparison
    ax3 = plt.subplot(2, 3, 3)
    colors = plt.cm.viridis(np.linspace(0, 1, len(results_df)))
    ax3.barh(results_df['Model'], results_df['Training_Time'], color=colors)
    ax3.set_xlabel('Training Time (seconds)', fontweight='bold')
    ax3.set_title('Training Time Comparison', fontweight='bold', fontsize=12)
    ax3.grid(True, alpha=0.3, axis='x')
    
    # 4. Test R² Ranking
    ax4 = plt.subplot(2, 3, 4)
    colors_ranked = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(results_df)))
    ax4.barh(results_df['Model'], results_df['Test_R2'], color=colors_ranked)
    ax4.set_xlabel('Test R² Score', fontweight='bold')
    ax4.set_title('Model Ranking by Test R²', fontweight='bold', fontsize=12)
    ax4.grid(True, alpha=0.3, axis='x')
    ax4.invert_yaxis()
    
    # 5. Best Model - Actual vs Predicted (Test Set)
    ax5 = plt.subplot(2, 3, 5)
    best_model_name = results_df.iloc[0]['Model']
    Y_test_pred = trained_models[best_model_name]['Y_test_pred']
    ax5.scatter(Y_test, Y_test_pred, alpha=0.6, edgecolors='k', s=50)
    ax5.plot([Y_test.min(), Y_test.max()], 
             [Y_test.min(), Y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
    ax5.set_xlabel('Actual pIC50', fontweight='bold')
    ax5.set_ylabel('Predicted pIC50', fontweight='bold')
    ax5.set_title(f'Best Model: {best_model_name}\nTest Set Predictions', 
                  fontweight='bold', fontsize=12)
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    test_r2 = results_df.iloc[0]['Test_R2']
    ax5.text(0.05, 0.95, f'R² = {test_r2:.4f}', 
            transform=ax5.transAxes, 
            fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 6. MAE Comparison
    ax6 = plt.subplot(2, 3, 6)
    ax6.bar(x - width/2, results_df['Train_MAE'], width, label='Training', alpha=0.8)
    ax6.bar(x + width/2, results_df['Test_MAE'], width, label='Test', alpha=0.8)
    ax6.set_xlabel('Model', fontweight='bold')
    ax6.set_ylabel('MAE', fontweight='bold')
    ax6.set_title('MAE Comparison (Lower is Better)', fontweight='bold', fontsize=12)
    ax6.set_xticks(x)
    ax6.set_xticklabels(results_df['Model'], rotation=45, ha='right')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=300, bbox_inches='tight')
    print(f"✓ Comparison plot saved as: {PLOT_FILE}")
    
    plt.show()
    print("✓ Plot displayed")

# ============================================================================
# STEP 6: DETAILED PERFORMANCE ANALYSIS
# ============================================================================

def analyze_performance(results_df):
    """Provide detailed performance analysis"""
    print("\n" + "=" * 80)
    print("STEP 6: Detailed Performance Analysis")
    print("=" * 80)
    
    # Overall statistics
    print("\n📊 Overall Statistics:")
    print(f"  Mean Test R²:  {results_df['Test_R2'].mean():.4f}")
    print(f"  Std Test R²:   {results_df['Test_R2'].std():.4f}")
    print(f"  Best Test R²:  {results_df['Test_R2'].max():.4f}")
    print(f"  Worst Test R²: {results_df['Test_R2'].min():.4f}")
    
    # Overfitting analysis
    print("\n🔍 Overfitting Analysis:")
    results_df['Overfitting'] = results_df['Train_R2'] - results_df['Test_R2']
    for idx, row in results_df.iterrows():
        status = "⚠️  High" if row['Overfitting'] > 0.1 else "✓ Low"
        print(f"  {row['Model']}: {status} ({row['Overfitting']:.4f})")
    
    # Speed vs Performance
    print("\n⚡ Speed vs Performance:")
    results_df['Performance_per_Second'] = results_df['Test_R2'] / results_df['Training_Time']
    best_efficiency = results_df.nlargest(1, 'Performance_per_Second').iloc[0]
    print(f"  Most efficient: {best_efficiency['Model']}")
    print(f"  R²/second: {best_efficiency['Performance_per_Second']:.4f}")
    
    # Recommendations
    print("\n💡 Recommendations:")
    best_overall = results_df.iloc[0]
    print(f"  1. Best Overall Performance: {best_overall['Model']}")
    
    fastest = results_df.nsmallest(1, 'Training_Time').iloc[0]
    print(f"  2. Fastest Training: {fastest['Model']} ({fastest['Training_Time']:.2f}s)")
    
    best_balance = results_df[results_df['Overfitting'] < 0.05].nlargest(1, 'Test_R2')
    if not best_balance.empty:
        balance = best_balance.iloc[0]
        print(f"  3. Best Generalization: {balance['Model']} (overfitting: {balance['Overfitting']:.4f})")

# ============================================================================
# OPTIONAL: LAZYPREDICT COMPARISON
# ============================================================================

def run_lazypredict(X_train, X_test, Y_train, Y_test):
    """Run LazyPredict for automatic model comparison (if available)"""
    print("\n" + "=" * 80)
    print("BONUS: LazyPredict Automatic Model Comparison")
    print("=" * 80)
    
    try:
        from lazypredict.Supervised import LazyRegressor
        
        print("\n✓ LazyPredict is available")
        print("Running automatic comparison of 40+ regression models...")
        print("This may take a few minutes...\n")
        
        reg = LazyRegressor(verbose=0, ignore_warnings=True, custom_metric=None)
        models_train, predictions_train = reg.fit(X_train, X_test, Y_train, Y_test)
        
        print("\n" + "=" * 80)
        print("LazyPredict Results - Top 10 Models")
        print("=" * 80)
        print(models_train.head(10))
        
        # Save results
        models_train.to_csv('lazypredict_results.csv')
        print("\n✓ Full LazyPredict results saved to: lazypredict_results.csv")
        
        return models_train
        
    except ImportError:
        print("\n⚠️  LazyPredict not installed (optional)")
        print("   Install with: pip install lazypredict")
        print("   Note: This provides automatic comparison of 40+ models")
        return None
    except Exception as e:
        print(f"\n✗ Error running LazyPredict: {e}")
        return None

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("\n" + "=" * 80)
    print("COMPUTATIONAL DRUG DISCOVERY - PART 5")
    print("Model Comparison for pIC50 Prediction")
    print("=" * 80)
    print("\nThis script compares multiple ML algorithms:")
    print("  • Linear Regression")
    print("  • Decision Tree")
    print("  • Random Forest")
    print("  • Gradient Boosting")
    print("  • K-Nearest Neighbors")
    print("  • Support Vector Machine")
    print("  • XGBoost (if available)")
    
    # Step 1: Load and prepare data
    X_train, X_test, Y_train, Y_test = load_and_prepare_data(INPUT_FILE)
    if X_train is None:
        return
    
    # Step 2: Define models
    models = get_models()
    
    # Step 3: Train and evaluate all models
    results_df, trained_models = train_and_evaluate_models(
        models, X_train, X_test, Y_train, Y_test
    )
    
    # Save results
    results_df.to_csv(RESULTS_FILE, index=False)
    print(f"\n✓ Results saved to: {RESULTS_FILE}")
    
    # Step 4: Display results
    best_model = display_results(results_df)
    
    # Step 5: Visualize comparison
    plot_model_comparison(results_df, trained_models, Y_train, Y_test)
    
    # Step 6: Detailed analysis
    analyze_performance(results_df)
    
    # Optional: LazyPredict comparison
    print("\n" + "=" * 80)
    print("Would you like to run LazyPredict for extended comparison?")
    print("=" * 80)
    # Uncomment the line below to run LazyPredict automatically
    # lazypredict_results = run_lazypredict(X_train, X_test, Y_train, Y_test)
    
    # Final summary
    print("\n" + "=" * 80)
    print("✓ PART 5 COMPLETE!")
    print("=" * 80)
    
    print(f"\nGenerated files:")
    print(f"  1. {RESULTS_FILE} - Model comparison results")
    print(f"  2. {PLOT_FILE} - Comprehensive comparison plots")
    
    print(f"\n🏆 Best Model: {best_model['Model']}")
    print(f"   Test R²: {best_model['Test_R2']:.4f}")
    print(f"   Test RMSE: {best_model['Test_RMSE']:.4f}")
    
    print(f"\nKey Findings:")
    print(f"  • {len(results_df)} models compared")
    print(f"  • Best R² score: {results_df['Test_R2'].max():.4f}")
    print(f"  • Fastest training: {results_df.nsmallest(1, 'Training_Time').iloc[0]['Model']}")
    
    print(f"\nNext steps:")
    print(f"  • Use the best model for predictions on new compounds")
    print(f"  • Consider hyperparameter tuning for the top models")
    print(f"  • Implement cross-validation for more robust evaluation")
    print(f"  • Try ensemble methods combining multiple models")
    
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()