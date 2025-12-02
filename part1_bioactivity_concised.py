"""
Computational Drug Discovery - Part 1: Bioactivity Data Collection
This script downloads bioactivity data for Acetylcholinesterase from ChEMBL Database
"""

import pandas as pd
import numpy as np
from chembl_webresource_client.new_client import new_client
import warnings
warnings.filterwarnings('ignore')

def install_requirements():
    """
    Install required packages. Run this once:
    pip install chembl_webresource_client pandas numpy
    """
    pass

def search_target(target_name='acetylcholinesterase'):
    """Search for target protein in ChEMBL"""
    print(f"Searching for {target_name}...")
    target = new_client.target
    target_query = target.search(target_name)
    targets = pd.DataFrame.from_dict(target_query)
    print(f"Found {len(targets)} targets")
    return targets

def select_target(targets, target_index=0):
    """Select specific target from search results"""
    selected_target = targets.target_chembl_id[target_index]
    print(f"Selected target: {selected_target}")
    return selected_target

def retrieve_bioactivity_data(selected_target):
    """Retrieve bioactivity data for selected target"""
    print("Retrieving bioactivity data...")
    activity = new_client.activity
    res = activity.filter(target_chembl_id=selected_target).filter(standard_type="IC50")
    df = pd.DataFrame.from_dict(res)
    print(f"Retrieved {len(df)} bioactivity data points")
    return df

def preprocess_data(df):
    """Preprocess and clean bioactivity data"""
    print("\nPreprocessing data...")
    
    # Select relevant columns
    if len(df) > 0:
        df2 = df[df.standard_value.notna()]
        df2 = df2[['molecule_chembl_id', 'canonical_smiles', 'standard_value']]
        
        # Remove missing values
        df2_nr = df2.dropna()
        print(f"Data points after removing NaN: {len(df2_nr)}")
        
        return df2_nr
    return df

def label_compounds(df):
    """Label compounds as active, inactive, or intermediate based on IC50 values"""
    print("\nLabeling compounds...")
    
    bioactivity_class = []
    for value in df.standard_value:
        value = float(value)
        
        if value >= 10000:
            bioactivity_class.append("inactive")
        elif value <= 1000:
            bioactivity_class.append("active")
        else:
            bioactivity_class.append("intermediate")
    
    # Add bioactivity class column
    df['bioactivity_class'] = bioactivity_class
    
    # Display class distribution
    print("\nBioactivity class distribution:")
    print(df.bioactivity_class.value_counts())
    
    return df

def save_data(df, filename='bioactivity_data.csv'):
    """Save processed data to CSV"""
    df.to_csv(filename, index=False)
    print(f"\nData saved to {filename}")

def main():
    """Main execution function"""
    print("="*60)
    print("Computational Drug Discovery - Part 1")
    print("Bioactivity Data Collection")
    print("="*60 + "\n")
    
    # Step 1: Search for target
    targets = search_target('acetylcholinesterase')
    print("\nTarget search results:")
    print(targets[['target_chembl_id', 'pref_name', 'organism']].head())
    
    # Step 2: Select target (using first result)
    selected_target = select_target(targets, target_index=0)
    
    # Step 3: Retrieve bioactivity data
    df_bioactivity = retrieve_bioactivity_data(selected_target)
    
    # Step 4: Preprocess data
    df_preprocessed = preprocess_data(df_bioactivity)
    
    # Step 5: Label compounds
    df_labeled = label_compounds(df_preprocessed)
    
    # Step 6: Save to file
    save_data(df_labeled, 'acetylcholinesterase_01_bioactivity_data.csv')
    
    print("\n" + "="*60)
    print("Part 1 Complete!")
    print("="*60)
    
    return df_labeled

if __name__ == "__main__":
    # Run the main function
    df = main()
    
    # Display sample of final data
    print("\nSample of final data:")
    print(df.head())
    print(f"\nFinal dataset shape: {df.shape}")