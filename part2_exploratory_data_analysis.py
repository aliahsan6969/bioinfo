"""
Computational Drug Discovery - Part 2: Exploratory Data Analysis
Based on CDD_ML_Part_2_Acetylcholinesterase_Exploratory_Data_Analysis.ipynb

This script performs:
1. Lipinski descriptor calculation (MW, LogP, NumHDonors, NumHAcceptors)
2. IC50 to pIC50 conversion
3. Statistical analysis (Mann-Whitney U test)
4. Data visualization

Requirements:
pip install pandas numpy rdkit matplotlib seaborn scipy

Note: If you get NumPy compatibility errors with RDKit, run:
pip install "numpy<2" --force-reinstall
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
sns.set(style='ticks')

def load_data(filename='acetylcholinesterase_03_bioactivity_data_curated.csv'):
    """Load bioactivity data"""
    print("="*60)
    print("Loading bioactivity data...")
    print("="*60)
    
    df = pd.read_csv(filename)
    print(f"\nLoaded {len(df)} compounds")
    print("\nData preview:")
    print(df.head())
    
    return df

def clean_smiles(df):
    """Clean SMILES by selecting longest fragment"""
    print("\n" + "="*60)
    print("Cleaning SMILES strings...")
    print("="*60)
    
    df_no_smiles = df.drop(columns='canonical_smiles')
    
    smiles = []
    for i in df.canonical_smiles.tolist():
        cpd = str(i).split('.')
        cpd_longest = max(cpd, key=len)
        smiles.append(cpd_longest)
    
    smiles_series = pd.Series(smiles, name='canonical_smiles')
    df_clean = pd.concat([df_no_smiles, smiles_series], axis=1)
    
    print("SMILES cleaned successfully")
    return df_clean

def calculate_lipinski_descriptors(smiles_list):
    """Calculate Lipinski descriptors using RDKit"""
    print("\n" + "="*60)
    print("Calculating Lipinski descriptors...")
    print("="*60)
    
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, Lipinski
    except ImportError:
        print("ERROR: RDKit not installed!")
        print("Install with: pip install rdkit")
        print("If you get NumPy errors, also run: pip install 'numpy<2' --force-reinstall")
        return None
    
    moldata = []
    for elem in smiles_list:
        mol = Chem.MolFromSmiles(elem)
        moldata.append(mol)
    
    baseData = np.arange(1, 1)
    i = 0
    
    for mol in moldata:
        desc_MolWt = Descriptors.MolWt(mol)
        desc_MolLogP = Descriptors.MolLogP(mol)
        desc_NumHDonors = Lipinski.NumHDonors(mol)
        desc_NumHAcceptors = Lipinski.NumHAcceptors(mol)
        
        row = np.array([desc_MolWt, desc_MolLogP, desc_NumHDonors, desc_NumHAcceptors])
        
        if i == 0:
            baseData = row
        else:
            baseData = np.vstack([baseData, row])
        i = i + 1
    
    columnNames = ["MW", "LogP", "NumHDonors", "NumHAcceptors"]
    descriptors = pd.DataFrame(data=baseData, columns=columnNames)
    
    print(f"Calculated descriptors for {len(descriptors)} compounds")
    print("\nDescriptor statistics:")
    print(descriptors.describe())
    
    return descriptors

def convert_ic50_to_pic50(df):
    """Convert IC50 values to pIC50"""
    print("\n" + "="*60)
    print("Converting IC50 to pIC50...")
    print("="*60)
    
    # Normalize values (cap at 100,000,000)
    norm = []
    for i in df['standard_value']:
        if i > 100000000:
            i = 100000000
        norm.append(i)
    
    df['standard_value_norm'] = norm
    
    # Calculate pIC50
    pIC50 = []
    for i in df['standard_value_norm']:
        molar = i * (10**-9)  # Convert nM to M
        pIC50.append(-np.log10(molar))
    
    df['pIC50'] = pIC50
    df = df.drop('standard_value_norm', axis=1)
    df = df.drop('standard_value', axis=1)
    
    print("Conversion complete")
    print("\npIC50 statistics:")
    print(df.pIC50.describe())
    
    return df

def create_2class_dataset(df):
    """Remove intermediate class, keep only active and inactive"""
    print("\n" + "="*60)
    print("Creating 2-class dataset (active/inactive only)...")
    print("="*60)
    
    df_2class = df[df['class'] != 'intermediate']
    
    print(f"Dataset size: {len(df_2class)} compounds")
    print("\nClass distribution:")
    print(df_2class['class'].value_counts())
    
    return df_2class

def perform_mannwhitney_test(df_2class, descriptor):
    """Perform Mann-Whitney U test"""
    
    # Separate active and inactive
    active = df_2class[df_2class['class'] == 'active'][descriptor]
    inactive = df_2class[df_2class['class'] == 'inactive'][descriptor]
    
    # Perform test
    stat, p = mannwhitneyu(active, inactive)
    
    # Interpret results
    alpha = 0.05
    if p > alpha:
        interpretation = 'Same distribution (fail to reject H0)'
    else:
        interpretation = 'Different distribution (reject H0)'
    
    results = {
        'Descriptor': descriptor,
        'Statistics': stat,
        'p-value': p,
        'alpha': alpha,
        'Interpretation': interpretation
    }
    
    return results

def create_visualizations(df_2class):
    """Create all exploratory data analysis plots"""
    print("\n" + "="*60)
    print("Creating visualizations...")
    print("="*60)
    
    # 1. Class frequency plot
    plt.figure(figsize=(5.5, 5.5))
    sns.countplot(x='class', data=df_2class, edgecolor='black')
    plt.xlabel('Bioactivity class', fontsize=14, fontweight='bold')
    plt.ylabel('Frequency', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plot_bioactivity_class.pdf')
    plt.savefig('plot_bioactivity_class.png', dpi=300)
    print("✓ Saved: plot_bioactivity_class.pdf/png")
    plt.close()
    
    # 2. MW vs LogP scatter plot
    plt.figure(figsize=(5.5, 5.5))
    sns.scatterplot(x='MW', y='LogP', data=df_2class, hue='class', 
                    size='pIC50', edgecolor='black', alpha=0.7)
    plt.xlabel('MW', fontsize=14, fontweight='bold')
    plt.ylabel('LogP', fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0)
    plt.tight_layout()
    plt.savefig('plot_MW_vs_LogP.pdf')
    plt.savefig('plot_MW_vs_LogP.png', dpi=300)
    print("✓ Saved: plot_MW_vs_LogP.pdf/png")
    plt.close()
    
    # 3-7. Box plots for each descriptor
    descriptors = ['pIC50', 'MW', 'LogP', 'NumHDonors', 'NumHAcceptors']
    
    for desc in descriptors:
        plt.figure(figsize=(5.5, 5.5))
        sns.boxplot(x='class', y=desc, data=df_2class)
        plt.xlabel('Bioactivity class', fontsize=14, fontweight='bold')
        plt.ylabel(desc, fontsize=14, fontweight='bold')
        plt.tight_layout()
        filename = f'plot_{desc}.pdf'
        plt.savefig(filename)
        plt.savefig(filename.replace('.pdf', '.png'), dpi=300)
        print(f"✓ Saved: {filename}")
        plt.close()

def main():
    """Main execution function"""
    print("\n" + "="*60)
    print("COMPUTATIONAL DRUG DISCOVERY - PART 2")
    print("Exploratory Data Analysis")
    print("="*60)
    
    # Step 1: Load data
    df = load_data('acetylcholinesterase_03_bioactivity_data_curated.csv')
    
    # Step 2: Clean SMILES
    df_clean = clean_smiles(df)
    
    # Step 3: Calculate Lipinski descriptors
    df_lipinski = calculate_lipinski_descriptors(df_clean.canonical_smiles)
    
    if df_lipinski is None:
        print("\nERROR: Could not calculate descriptors. Please install RDKit.")
        return
    
    # Step 4: Combine dataframes
    print("\n" + "="*60)
    print("Combining data...")
    print("="*60)
    df_combined = pd.concat([df, df_lipinski], axis=1)
    print("Data combined successfully")
    
    # Step 5: Convert IC50 to pIC50
    df_final = convert_ic50_to_pic50(df_combined)
    
    # Step 6: Save 3-class data
    filename_3class = 'acetylcholinesterase_04_bioactivity_data_3class_pIC50.csv'
    df_final.to_csv(filename_3class, index=False)
    print(f"\n✓ Saved: {filename_3class}")
    
    # Step 7: Create 2-class dataset
    df_2class = create_2class_dataset(df_final)
    
    # Step 8: Save 2-class data
    filename_2class = 'acetylcholinesterase_05_bioactivity_data_2class_pIC50.csv'
    df_2class.to_csv(filename_2class, index=False)
    print(f"✓ Saved: {filename_2class}")
    
    # Step 9: Statistical analysis
    print("\n" + "="*60)
    print("Statistical Analysis (Mann-Whitney U Test)")
    print("="*60)
    
    descriptors = ['pIC50', 'MW', 'LogP', 'NumHDonors', 'NumHAcceptors']
    results_list = []
    
    for desc in descriptors:
        result = perform_mannwhitney_test(df_2class, desc)
        results_list.append(result)
        print(f"\n{desc}:")
        print(f"  Statistics: {result['Statistics']:.3f}")
        print(f"  p-value: {result['p-value']:.6f}")
        print(f"  Interpretation: {result['Interpretation']}")
        
        # Save individual results
        result_df = pd.DataFrame([result])
        result_df.to_csv(f'mannwhitneyu_{desc}.csv', index=False)
    
    # Save combined results
    all_results = pd.DataFrame(results_list)
    all_results.to_csv('mannwhitneyu_all_results.csv', index=False)
    print(f"\n✓ Saved: mannwhitneyu_all_results.csv")
    
    # Step 10: Create visualizations
    create_visualizations(df_2class)
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total compounds processed: {len(df)}")
    print(f"Active compounds: {len(df_2class[df_2class['class']=='active'])}")
    print(f"Inactive compounds: {len(df_2class[df_2class['class']=='inactive'])}")
    print(f"\nStatistically significant differences (p < 0.05):")
    for result in results_list:
        if result['p-value'] < 0.05:
            print(f"  ✓ {result['Descriptor']}")
        else:
            print(f"  ✗ {result['Descriptor']}")
    
    print("\n" + "="*60)
    print("PART 2 COMPLETE!")
    print("="*60)
    print("\nFiles created:")
    print("  1. acetylcholinesterase_04_bioactivity_data_3class_pIC50.csv")
    print("  2. acetylcholinesterase_05_bioactivity_data_2class_pIC50.csv")
    print("  3. mannwhitneyu_all_results.csv")
    print("  4. Multiple visualization plots (PDF and PNG)")
    
    return df_2class

if __name__ == "__main__":
    # Run the main function
    try:
        df_result = main()
    except Exception as e:
        print(f"\n\nERROR: {e}")
        print("\nIf you're getting RDKit/NumPy errors, try:")
        print("  pip uninstall numpy rdkit")
        print("  pip install 'numpy<2'")
        print("  pip install rdkit")