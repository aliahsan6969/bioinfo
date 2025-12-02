"""
Computational Drug Discovery - Part 3: Descriptor Dataset Preparation (PaDELPy Version)
Calculates molecular descriptors using padelpy library
Based on: CDD_ML_Part_3_Acetylcholinesterase_Descriptor_Dataset_Preparation.ipynb
Author: Data Professor (Chanin Nantasenamat)
Converted to standalone Python script for Windows/VS Code

Requirements:
    pip install padelpy pandas

Note: This version uses padelpy, which is easier to install than manual PaDEL setup
"""

import pandas as pd
import os
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input file from Part 2
INPUT_FILE = 'acetylcholinesterase_04_bioactivity_data_3class_pIC50.csv'

# Output files
OUTPUT_MOLECULE_FILE = 'molecule.smi'
OUTPUT_DESCRIPTORS_FILE = 'descriptors_pubchem.csv'
OUTPUT_FINAL_FILE = 'acetylcholinesterase_06_bioactivity_data_3class_pIC50_pubchem_fp.csv'

# ============================================================================
# STEP 1: INSTALL AND IMPORT PADELPY
# ============================================================================

def check_padelpy():
    """Check if padelpy is installed"""
    print("=" * 80)
    print("STEP 1: Checking PaDELPy installation")
    print("=" * 80)
    
    try:
        from padelpy import padeldescriptor
        print("✓ padelpy is installed")
        return True
    except ImportError:
        print("✗ padelpy is not installed")
        print("\nTo install padelpy, run:")
        print("  pip install padelpy")
        print("\nNote: padelpy requires Java to be installed.")
        print("Download Java from: https://www.java.com/download/")
        return False

# ============================================================================
# STEP 2: LOAD AND PREPARE DATA
# ============================================================================

def load_data(filename):
    """Load bioactivity data from CSV"""
    print("\n" + "=" * 80)
    print("STEP 2: Loading bioactivity data")
    print("=" * 80)
    
    try:
        df = pd.read_csv(filename)
        print(f"✓ Loaded {len(df)} compounds from {filename}")
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nDataset shape: {df.shape}")
        print(f"\nFirst few rows:")
        print(df.head())
        
        # Check for required columns
        required_cols = ['canonical_smiles', 'molecule_chembl_id', 'pIC50', 'bioactivity_class']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"\n✗ Warning: Missing columns: {missing_cols}")
        
        return df
        
    except FileNotFoundError:
        print(f"\n✗ Error: File not found: {filename}")
        print("\nPlease ensure you have run Part 2 first to generate this file.")
        print("Expected file: acetylcholinesterase_04_bioactivity_data_3class_pIC50.csv")
        return None
    except Exception as e:
        print(f"\n✗ Error loading data: {e}")
        return None

def prepare_molecule_file(df, output_file):
    """
    Prepare molecule file for PaDEL input
    Format: SMILES<tab>ID (no header)
    """
    print("\n" + "=" * 80)
    print("STEP 3: Preparing molecule file for descriptor calculation")
    print("=" * 80)
    
    # Select canonical_smiles and molecule_chembl_id columns
    mol_data = df[['canonical_smiles', 'molecule_chembl_id']].copy()
    
    # Remove any NaN values
    mol_data = mol_data.dropna()
    
    # Save as tab-separated file without header
    mol_data.to_csv(output_file, sep='\t', index=False, header=False)
    
    print(f"✓ Created {output_file}")
    print(f"✓ Prepared {len(mol_data)} molecules for descriptor calculation")
    print(f"\nSample entries:")
    print(mol_data.head(3))
    
    return mol_data

# ============================================================================
# STEP 4: CALCULATE DESCRIPTORS USING PADELPY
# ============================================================================

def calculate_descriptors_padelpy(mol_file, output_file):
    """
    Calculate molecular descriptors using padelpy
    Uses PubChem fingerprints (881 descriptors)
    """
    print("\n" + "=" * 80)
    print("STEP 4: Calculating molecular descriptors with PaDELPy")
    print("=" * 80)
    
    try:
        from padelpy import padeldescriptor
        
        print("PaDEL Configuration:")
        print("  - Descriptor type: PubChem Fingerprints")
        print("  - Remove salt: Yes")
        print("  - Standardize nitro: Yes")
        print("  - Standardize tautomers: Yes")
        print("  - Detect aromaticity: Yes")
        
        print("\nCalculating descriptors...")
        print("This may take several minutes for large datasets...")
        
        # Calculate PubChem fingerprints
        padeldescriptor(
            mol_dir=mol_file,
            d_file=output_file,
            descriptortypes='PubchemFingerprinter.xml',  # PubChem fingerprints
            detectaromaticity=True,
            standardizenitro=True,
            standardizetautomers=True,
            threads=2,
            removesalt=True,
            log=True,
            fingerprints=True
        )
        
        print("\n✓ Descriptor calculation complete!")
        
        # Verify output
        if os.path.exists(output_file):
            desc_df = pd.read_csv(output_file)
            print(f"✓ Output saved to: {output_file}")
            print(f"\nDescriptor matrix shape: {desc_df.shape}")
            print(f"  - Compounds: {desc_df.shape[0]}")
            print(f"  - Descriptors: {desc_df.shape[1] - 1}")  # -1 for Name column
            print(f"\nFirst few columns:")
            print(desc_df.columns[:10].tolist())
            
            return True
        else:
            print("\n✗ Error: Output file was not created")
            return False
            
    except ImportError:
        print("\n✗ Error: padelpy is not installed")
        print("Install with: pip install padelpy")
        return False
    except Exception as e:
        print(f"\n✗ Error calculating descriptors: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure Java is installed: java -version")
        print("2. Check that molecule.smi file is properly formatted")
        print("3. Try running with elevated permissions")
        return False

# ============================================================================
# STEP 5: COMBINE DESCRIPTORS WITH BIOACTIVITY DATA
# ============================================================================

def combine_data(bioactivity_df, descriptors_file, output_file):
    """
    Combine molecular descriptors with bioactivity data
    """
    print("\n" + "=" * 80)
    print("STEP 5: Combining descriptors with bioactivity data")
    print("=" * 80)
    
    try:
        # Load descriptors
        X = pd.read_csv(descriptors_file)
        print(f"✓ Loaded descriptors: {X.shape}")
        
        # Rename 'Name' column to 'molecule_chembl_id' for merging
        if 'Name' in X.columns:
            X.rename(columns={'Name': 'molecule_chembl_id'}, inplace=True)
        
        # Prepare Y (bioactivity values)
        Y = bioactivity_df[['molecule_chembl_id', 'pIC50', 'bioactivity_class']].copy()
        print(f"✓ Prepared bioactivity data: {Y.shape}")
        
        # Merge X and Y on molecule_chembl_id
        dataset = pd.merge(X, Y, on='molecule_chembl_id', how='inner')
        print(f"\n✓ Combined dataset shape: {dataset.shape}")
        print(f"  - Features: {dataset.shape[1] - 3}")  # -3 for ID, pIC50, class
        print(f"  - Samples: {dataset.shape[0]}")
        
        # Reorder columns (put bioactivity data at the end)
        cols = [col for col in dataset.columns if col not in ['pIC50', 'bioactivity_class']]
        cols.extend(['pIC50', 'bioactivity_class'])
        dataset = dataset[cols]
        
        # Save combined dataset
        dataset.to_csv(output_file, index=False)
        print(f"\n✓ Saved combined dataset to: {output_file}")
        
        # Display summary
        print("\n" + "-" * 80)
        print("DATASET SUMMARY")
        print("-" * 80)
        print(f"Total features: {dataset.shape[1]}")
        print(f"Total samples: {dataset.shape[0]}")
        
        print(f"\nFirst 5 columns:")
        print(f"  {list(dataset.columns[:5])}")
        
        print(f"\nLast 5 columns:")
        print(f"  {list(dataset.columns[-5:])}")
        
        print(f"\nBioactivity class distribution:")
        print(dataset['bioactivity_class'].value_counts())
        
        print(f"\npIC50 statistics:")
        print(dataset['pIC50'].describe())
        
        print(f"\nSample of first compound:")
        print(dataset.iloc[0][['molecule_chembl_id', 'pIC50', 'bioactivity_class']])
        
        return dataset
        
    except Exception as e:
        print(f"\n✗ Error combining data: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================================================
# OPTIONAL: DOWNLOAD XML FILES
# ============================================================================

def download_fingerprint_xml():
    """
    Download fingerprint XML files if needed
    padelpy usually includes these, but just in case
    """
    print("\n" + "=" * 80)
    print("Downloading fingerprint XML files")
    print("=" * 80)
    
    try:
        import urllib.request
        import zipfile
        
        xml_url = "https://github.com/dataprofessor/padel/raw/main/fingerprints_xml.zip"
        zip_path = "fingerprints_xml.zip"
        
        print(f"Downloading from: {xml_url}")
        urllib.request.urlretrieve(xml_url, zip_path)
        print("✓ Download complete")
        
        print("Extracting files...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall('.')
        print("✓ Extraction complete")
        
        os.remove(zip_path)
        print("✓ Cleanup complete")
        
        return True
    except Exception as e:
        print(f"✗ Error downloading XML files: {e}")
        print("This is optional - padelpy should work without this")
        return False

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("\n" + "=" * 80)
    print("COMPUTATIONAL DRUG DISCOVERY - PART 3")
    print("Descriptor Dataset Preparation (PaDELPy Version)")
    print("=" * 80)
    print("\nThis script calculates molecular descriptors using PaDELPy")
    print("Requirements: padelpy, pandas, Java")
    
    # Step 1: Check padelpy installation
    if not check_padelpy():
        return
    
    # Step 2: Load data
    df = load_data(INPUT_FILE)
    if df is None:
        return
    
    # Step 3: Prepare molecule file
    mol_data = prepare_molecule_file(df, OUTPUT_MOLECULE_FILE)
    if mol_data is None:
        return
    
    # Step 4: Calculate descriptors using padelpy
    success = calculate_descriptors_padelpy(OUTPUT_MOLECULE_FILE, OUTPUT_DESCRIPTORS_FILE)
    if not success:
        return
    
    # Step 5: Combine data
    final_dataset = combine_data(df, OUTPUT_DESCRIPTORS_FILE, OUTPUT_FINAL_FILE)
    if final_dataset is None:
        return
    
    print("\n" + "=" * 80)
    print("✓ PART 3 COMPLETE!")
    print("=" * 80)
    print(f"\nGenerated files:")
    print(f"  1. {OUTPUT_MOLECULE_FILE} - SMILES input for PaDEL")
    print(f"  2. {OUTPUT_DESCRIPTORS_FILE} - Molecular descriptors (PubChem fingerprints)")
    print(f"  3. {OUTPUT_FINAL_FILE} - Final dataset for ML (ready for Part 4)")
    
    print(f"\nDataset ready for machine learning!")
    print(f"  - {final_dataset.shape[0]} compounds")
    print(f"  - {final_dataset.shape[1] - 3} molecular descriptors")
    print(f"  - Target variable: pIC50")
    
    print(f"\nNext step: Run Part 4 for Random Forest regression modeling")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()