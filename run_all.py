"""
Master Script: Run All Parts of Computational Drug Discovery Pipeline
This script runs Parts 1-5 sequentially

Usage: python run_all.py
"""

import subprocess
import sys
import time
from pathlib import Path

def run_script(script_name, part_number, description):
    """Run a Python script and handle errors"""
    print("\n" + "=" * 80)
    print(f"RUNNING PART {part_number}: {description}")
    print("=" * 80)
    print(f"Script: {script_name}")
    print("=" * 80 + "\n")
    
    start_time = time.time()
    
    try:
        # Run the script
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )
        
        elapsed_time = time.time() - start_time
        
        print("\n" + "=" * 80)
        print(f"✓ PART {part_number} COMPLETED SUCCESSFULLY!")
        print(f"Time elapsed: {elapsed_time:.2f} seconds")
        print("=" * 80)
        
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed_time = time.time() - start_time
        
        print("\n" + "=" * 80)
        print(f"✗ PART {part_number} FAILED!")
        print(f"Error in: {script_name}")
        print(f"Time elapsed: {elapsed_time:.2f} seconds")
        print("=" * 80)
        
        return False
    except FileNotFoundError:
        print(f"\n✗ Error: Script not found: {script_name}")
        print("Please ensure all part files are in the same directory.")
        return False

def check_dependencies():
    """Check if required packages are installed"""
    print("\n" + "=" * 80)
    print("CHECKING DEPENDENCIES")
    print("=" * 80)
    
    required_packages = {
        'chembl_webresource_client': 'Part 1',
        'pandas': 'All parts',
        'numpy': 'All parts',
        'rdkit': 'Part 2',
        'matplotlib': 'Parts 2, 4, 5',
        'seaborn': 'Parts 2, 4, 5',
        'scipy': 'Parts 2, 4',
        'sklearn': 'Parts 4, 5',
        'padelpy': 'Part 3'
    }
    
    missing_packages = []
    
    for package, used_in in required_packages.items():
        try:
            if package == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package)
            print(f"✓ {package:30s} - Installed (used in {used_in})")
        except ImportError:
            print(f"✗ {package:30s} - NOT INSTALLED (needed for {used_in})")
            missing_packages.append(package)
    
    # Check optional packages
    print("\nOptional packages:")
    optional_packages = {
        'xgboost': 'Part 5 (XGBoost algorithm)',
        'lazypredict': 'Part 5 (extended model comparison)'
    }
    
    for package, description in optional_packages.items():
        try:
            __import__(package)
            print(f"✓ {package:30s} - Installed ({description})")
        except ImportError:
            print(f"⚠ {package:30s} - Not installed ({description})")
    
    if missing_packages:
        print("\n" + "=" * 80)
        print("MISSING REQUIRED PACKAGES!")
        print("=" * 80)
        print("\nPlease install missing packages with:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    print("\n✓ All required dependencies are installed!")
    return True

def main():
    """Main execution function"""
    print("\n" + "=" * 80)
    print("COMPUTATIONAL DRUG DISCOVERY PIPELINE")
    print("Complete Workflow: Parts 1-5")
    print("=" * 80)
    
    # Check dependencies first
    if not check_dependencies():
        print("\nPlease install missing packages before running the pipeline.")
        sys.exit(1)
    
    # Define the pipeline
    pipeline = [
        ("part1_acetylcholinesterase.py", 1, "Bioactivity Data Collection"),
        ("part2_exploratory_data_analysis.py", 2, "Exploratory Data Analysis"),
        ("part3_descriptor_calculation.py", 3, "Descriptor Calculation"),
        ("part4_regression_random_forest.py", 4, "Random Forest Model"),
        ("part5_model_comparison.py", 5, "Model Comparison")
    ]
    
    # Track overall progress
    total_start_time = time.time()
    completed_parts = []
    failed_parts = []
    
    # Run each part
    for script_name, part_num, description in pipeline:
        # Check if script exists
        if not Path(script_name).exists():
            print(f"\n✗ Error: {script_name} not found!")
            print("Please ensure all part files are in the current directory.")
            failed_parts.append(part_num)
            continue
        
        # Run the script
        success = run_script(script_name, part_num, description)
        
        if success:
            completed_parts.append(part_num)
        else:
            failed_parts.append(part_num)
            
            # Ask user if they want to continue
            print("\n" + "=" * 80)
            response = input("Do you want to continue to the next part? (y/n): ").strip().lower()
            if response != 'y':
                print("\nPipeline stopped by user.")
                break
    
    # Final summary
    total_elapsed_time = time.time() - total_start_time
    
    print("\n" + "=" * 80)
    print("PIPELINE SUMMARY")
    print("=" * 80)
    
    print(f"\nTotal time elapsed: {total_elapsed_time:.2f} seconds ({total_elapsed_time/60:.2f} minutes)")
    
    print(f"\n✓ Completed parts: {len(completed_parts)}/5")
    if completed_parts:
        print(f"  Parts: {', '.join(map(str, completed_parts))}")
    
    if failed_parts:
        print(f"\n✗ Failed parts: {len(failed_parts)}")
        print(f"  Parts: {', '.join(map(str, failed_parts))}")
    
    if len(completed_parts) == 5:
        print("\n" + "=" * 80)
        print("🎉 SUCCESS! ALL PARTS COMPLETED!")
        print("=" * 80)
        print("\nYour drug discovery pipeline is complete!")
        print("\nGenerated files:")
        print("  • Bioactivity data (CSV files)")
        print("  • Molecular descriptors")
        print("  • Trained Random Forest model (.pkl)")
        print("  • Model comparison results")
        print("  • Multiple visualization plots")
        print("\nYou can now:")
        print("  1. Use the trained model for predictions")
        print("  2. Analyze the model comparison results")
        print("  3. Explore the visualizations")
        print("  4. Fine-tune the best performing model")
    else:
        print("\n⚠ Pipeline completed with some failures.")
        print("Please check the error messages above and fix any issues.")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user (Ctrl+C).")
        print("You can restart the pipeline by running this script again.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)