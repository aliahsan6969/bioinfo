"""
Computational Drug Discovery - Part 1: Bioactivity Data Collection
Based on CDD_ML_Part_1_bioactivity_data.ipynb

This script downloads bioactivity data from ChEMBL Database.
Run this file directly in VS Code on Windows.

Requirements:
pip install chembl_webresource_client pandas numpy
"""

import pandas as pd
from chembl_webresource_client.new_client import new_client
import warnings
warnings.filterwarnings('ignore')

def search_target(target_name='aromatase'):
    """Search for target protein in ChEMBL"""
    print(f"\n{'='*60}")
    print(f"Searching for: {target_name}")
    print('='*60)
    
    target = new_client.target
    target_query = target.search(target_name)
    targets = pd.DataFrame.from_dict(target_query)
    
    print(f"\nFound {len(targets)} targets")
    print("\nTarget search results:")
    print(targets[['target_chembl_id', 'pref_name', 'organism']].head())
    
    return targets

def retrieve_bioactivity_data(target_chembl_id):
    """Retrieve bioactivity data for selected target"""
    print(f"\n{'='*60}")
    print(f"Retrieving bioactivity data for: {target_chembl_id}")
    print('='*60)
    
    activity = new_client.activity
    res = activity.filter(target_chembl_id=target_chembl_id).filter(standard_type="IC50")
    df = pd.DataFrame.from_dict(res)
    
    print(f"\nRetrieved {len(df)} bioactivity data points")
    return df

def handle_missing_data(df):
    """Remove entries with missing standard_value"""
    print(f"\n{'='*60}")
    print("Handling missing data")
    print('='*60)
    
    print(f"Original dataset size: {len(df)}")
    df2 = df[df.standard_value.notna()]
    print(f"After removing missing standard_value: {len(df2)}")
    
    return df2

def label_bioactivity(df):
    """Label compounds as active, inactive, or intermediate"""
    print(f"\n{'='*60}")
    print("Labeling compounds by bioactivity")
    print('='*60)
    
    bioactivity_class = []
    for i in df.standard_value:
        if float(i) >= 10000:
            bioactivity_class.append("inactive")
        elif float(i) <= 1000:
            bioactivity_class.append("active")
        else:
            bioactivity_class.append("intermediate")
    
    return bioactivity_class

def create_final_dataframe(df2, bioactivity_class):
    """Create final preprocessed dataframe"""
    print(f"\n{'='*60}")
    print("Creating final dataframe")
    print('='*60)
    
    # Extract relevant columns
    mol_cid = []
    canonical_smiles = []
    standard_value = []
    
    for i in df2.molecule_chembl_id:
        mol_cid.append(i)
    
    for i in df2.canonical_smiles:
        canonical_smiles.append(i)
    
    for i in df2.standard_value:
        standard_value.append(i)
    
    # Create dataframe
    data_tuples = list(zip(mol_cid, canonical_smiles, bioactivity_class, standard_value))
    df3 = pd.DataFrame(data_tuples, columns=['molecule_chembl_id', 'canonical_smiles', 
                                              'bioactivity_class', 'standard_value'])
    
    print("\nBioactivity class distribution:")
    print(df3.bioactivity_class.value_counts())
    
    return df3

def main():
    """Main execution function"""
    print("\n" + "="*60)
    print("COMPUTATIONAL DRUG DISCOVERY - PART 1")
    print("Bioactivity Data Collection")
    print("="*60)
    
    # Step 1: Search for target protein
    targets = search_target('aromatase')
    
    # Step 2: Select target (using first result - index 0)
    # Change index if you want a different target
    selected_target = targets.target_chembl_id[0]
    print(f"\nSelected target: {selected_target}")
    print(f"Target name: {targets.pref_name[0]}")
    print(f"Organism: {targets.organism[0]}")
    
    # Step 3: Retrieve bioactivity data
    df = retrieve_bioactivity_data(selected_target)
    
    # Step 4: Save raw data
    raw_filename = 'bioactivity_data_raw.csv'
    df.to_csv(raw_filename, index=False)
    print(f"\nRaw data saved to: {raw_filename}")
    
    # Step 5: Handle missing data
    df2 = handle_missing_data(df)
    
    # Step 6: Label compounds
    bioactivity_class = label_bioactivity(df2)
    
    # Step 7: Create final dataframe
    df3 = create_final_dataframe(df2, bioactivity_class)
    
    # Step 8: Save preprocessed data
    preprocessed_filename = 'bioactivity_data_preprocessed.csv'
    df3.to_csv(preprocessed_filename, index=False)
    print(f"\nPreprocessed data saved to: {preprocessed_filename}")
    
    # Display summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Target: {targets.pref_name[0]} ({selected_target})")
    print(f"Total compounds retrieved: {len(df)}")
    print(f"Compounds after preprocessing: {len(df3)}")
    print(f"\nBioactivity distribution:")
    print(df3.bioactivity_class.value_counts())
    
    print("\n" + "="*60)
    print("PART 1 COMPLETE!")
    print("="*60)
    print(f"\nFiles created:")
    print(f"  1. {raw_filename}")
    print(f"  2. {preprocessed_filename}")
    
    return df3

if __name__ == "__main__":
    # Run the main function
    df_final = main()
    
    # Display sample of final data
    print("\n\nSample of final data:")
    print(df_final.head(10))
    print(f"\nFinal dataset shape: {df_final.shape}")