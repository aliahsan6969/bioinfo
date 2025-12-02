"""
Computational Drug Discovery - Part 1: Acetylcholinesterase Bioactivity Data
Based on CDD_ML_Part_1_Acetylcholinesterase_Bioactivity_Data_Concised.ipynb

This script collects bioactivity data specifically for Acetylcholinesterase.

Requirements:
pip install chembl_webresource_client pandas
"""

import pandas as pd
from chembl_webresource_client.new_client import new_client
import zipfile
import glob

def main():
    print("="*60)
    print("CDD Part 1 - Acetylcholinesterase Bioactivity Data")
    print("="*60)
    
    # Search for acetylcholinesterase
    print("\n1. Searching for acetylcholinesterase...")
    target = new_client.target
    target_query = target.search('acetylcholinesterase')
    targets = pd.DataFrame.from_dict(target_query)
    print(f"Found {len(targets)} targets")
    print("\nTop results:")
    print(targets[['target_chembl_id', 'pref_name', 'organism']].head(10))
    
    # Select target (first entry - Drosophila melanogaster in original)
    selected_target = targets.target_chembl_id[0]
    print(f"\nSelected: {selected_target}")
    print(f"Name: {targets.pref_name[0]}")
    print(f"Organism: {targets.organism[0]}")
    
    # Retrieve bioactivity data
    print("\n2. Retrieving bioactivity data (IC50)...")
    activity = new_client.activity
    res = activity.filter(target_chembl_id=selected_target).filter(standard_type="IC50")
    df = pd.DataFrame.from_dict(res)
    print(f"Retrieved {len(df)} records")
    
    # Display sample
    print("\nSample of raw data:")
    print(df.head(3))
    
    # Save raw data
    filename_raw = 'acetylcholinesterase_01_bioactivity_data_raw.csv'
    df.to_csv(filename_raw, index=False)
    print(f"\nSaved: {filename_raw}")
    
    # Handle missing data
    print("\n3. Handling missing data...")
    df2 = df[df.standard_value.notna()]
    df2 = df2[df.canonical_smiles.notna()]
    print(f"Records with valid data: {len(df2)}")
    
    # Check for unique molecules
    unique_smiles = len(df2.canonical_smiles.unique())
    print(f"Unique molecules: {unique_smiles}")
    
    # Remove duplicates
    df2_nr = df2.drop_duplicates(['canonical_smiles'])
    print(f"After removing duplicates: {len(df2_nr)}")
    
    # Select relevant columns
    print("\n4. Preprocessing data...")
    selection = ['molecule_chembl_id', 'canonical_smiles', 'standard_value']
    df3 = df2_nr[selection]
    
    # Save preprocessed data
    filename_preprocessed = 'acetylcholinesterase_02_bioactivity_data_preprocessed.csv'
    df3.to_csv(filename_preprocessed, index=False)
    print(f"Saved: {filename_preprocessed}")
    
    # Label compounds by bioactivity
    print("\n5. Labeling compounds...")
    df4 = pd.read_csv(filename_preprocessed)
    
    bioactivity_threshold = []
    for i in df4.standard_value:
        if float(i) >= 10000:
            bioactivity_threshold.append("inactive")
        elif float(i) <= 1000:
            bioactivity_threshold.append("active")
        else:
            bioactivity_threshold.append("intermediate")
    
    # Create final curated dataframe
    bioactivity_class = pd.Series(bioactivity_threshold, name='class')
    df5 = pd.concat([df4, bioactivity_class], axis=1)
    
    print("\nBioactivity class distribution:")
    print(df5['class'].value_counts())
    
    # Save curated data
    filename_curated = 'acetylcholinesterase_03_bioactivity_data_curated.csv'
    df5.to_csv(filename_curated, index=False)
    print(f"\nSaved: {filename_curated}")
    
    # Create zip file
    print("\n6. Creating zip archive...")
    csv_files = glob.glob("acetylcholinesterase*.csv")
    with zipfile.ZipFile('acetylcholinesterase.zip', 'w') as z:
        for file in csv_files:
            z.write(file)
            print(f"  Added: {file}")
    print("Saved: acetylcholinesterase.zip")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Target: {targets.pref_name[0]} ({selected_target})")
    print(f"Organism: {targets.organism[0]}")
    print(f"Total records: {len(df)}")
    print(f"Valid records: {len(df2)}")
    print(f"Unique molecules: {len(df5)}")
    print(f"\nBioactivity classes:")
    print(df5['class'].value_counts())
    
    print("\n" + "="*60)
    print("PART 1 COMPLETE!")
    print("="*60)
    print("\nFiles created:")
    print(f"  1. {filename_raw}")
    print(f"  2. {filename_preprocessed}")
    print(f"  3. {filename_curated}")
    print(f"  4. acetylcholinesterase.zip")
    
    print("\nFinal curated data:")
    print(df5)
    
    return df5

if __name__ == "__main__":
    df_final = main()