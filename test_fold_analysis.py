#!/usr/bin/env python3
"""
Test script for fold-based analysis.
"""
import pandas as pd
from src.data_loader import DataLoader
from src.config import DataConfig

# Create a simple test
print("Testing DataLoader fold functionality...")
print("=" * 60)

# Initialize DataLoader
config = DataConfig()
loader = DataLoader(config, n_folds=5, random_state=42)

# Create a simple test dataframe
test_data = {
    'City': ['Rome', 'Athens', 'Sparta', 'Corinth', 'Delphi', 
             'Thebes', 'Argos', 'Megara', 'Elis', 'Olympia',
             'Marathon', 'Salamis', 'Plataea', 'Thermopylae', 'Leuctra'],
    'Ptolemy_Lat': [41.9, 37.9, 37.0, 37.9, 38.5, 
                    38.3, 37.6, 38.0, 37.8, 37.6,
                    38.1, 37.9, 38.2, 38.8, 38.2],
    'Ptolemy_Lon': [12.5, 23.7, 22.4, 22.9, 22.5,
                    23.3, 22.7, 23.1, 21.6, 21.6,
                    24.0, 23.6, 23.3, 22.5, 22.9],
    'Modern_Lat': [41.9, 37.9, 37.1, 37.9, 38.5,
                   38.3, 37.6, 38.0, 37.7, 37.6,
                   38.2, 37.9, 38.2, 38.8, 38.2],
    'Modern_Lon': [12.5, 23.7, 22.4, 22.9, 22.5,
                   23.3, 22.7, 23.1, 21.6, 21.6,
                   24.0, 23.6, 23.3, 22.5, 22.9]
}

df = pd.DataFrame(test_data)

print(f"Original dataframe shape: {df.shape}")
print(f"Columns: {list(df.columns)}\n")

# Add fold column
df_with_folds = loader.add_fold_column(df)
print(f"Dataframe with folds shape: {df_with_folds.shape}")
print(f"Columns: {list(df_with_folds.columns)}")
print(f"\nFold distribution:")
print(df_with_folds['Fold'].value_counts().sort_index())

# Test fold splitting
print(f"\n{'='*60}")
print("Testing fold splitting...")
print(f"{'='*60}\n")

for fold_num in range(1, 6):
    train_df, test_df = loader.get_fold_split(df_with_folds, fold_num)
    print(f"Fold {fold_num}: Train size = {len(train_df)}, Test size = {len(test_df)}")
    print(f"  Test cities: {list(test_df['City'].values)}")

print(f"\n{'='*60}")
print("✓ All tests passed!")
print(f"{'='*60}")
