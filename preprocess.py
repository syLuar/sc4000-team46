"""
Stage 1: Denoise and cache data
Runs once, saves to feather format for fast reloading
"""
import warnings
warnings.simplefilter('ignore')

import numpy as np
import pandas as pd
from tqdm import tqdm
import os

def denoise(df):
    """Denoise data following exact methodology"""
    # Manually encode categorical features
    if 'D_63' in df.columns:
        df['D_63'] = df['D_63'].map({'CR':0, 'XZ':1, 'XM':2, 'CO':3, 'CL':4, 'XL':5}).fillna(-1).astype(np.int8)
    if 'D_64' in df.columns:
        df['D_64'] = df['D_64'].map({'O':0, '-1':1, 'R':2, 'U':3}).fillna(-1).astype(np.int8)
    
    # Denoise numeric features: floor(x*100)
    # Get numeric columns to denoise
    cols_to_denoise = [col for col in df.columns if col not in ['customer_ID', 'S_2', 'D_63', 'D_64']]
    
    print(f"Denoising {len(cols_to_denoise)} numeric columns...")
    # Use vectorized operations for speed
    df[cols_to_denoise] = np.floor(df[cols_to_denoise] * 100)
    
    return df

def process_file(input_path, output_path):
    """Process and cache a single file"""
    print(f"Reading {input_path}...")
    df = pd.read_csv(input_path)
    print(f"Original shape: {df.shape}")
    
    print("Denoising...")
    df = denoise(df)
    
    print(f"Saving to {output_path}...")
    df.to_feather(output_path)
    print(f"Saved! Final shape: {df.shape}\n")
    
    return df.shape

if __name__ == '__main__':
    os.makedirs('cache', exist_ok=True)
    
    # Process train data
    if not os.path.exists('cache/train.feather'):
        print("="*50)
        print("Processing train_data.csv")
        print("="*50)
        process_file('data/train_data.csv', 'cache/train.feather')
    else:
        print("cache/train.feather already exists, skipping...")
    
    # Process test data
    if not os.path.exists('cache/test.feather'):
        print("="*50)
        print("Processing test_data.csv")
        print("="*50)
        process_file('data/test_data.csv', 'cache/test.feather')
    else:
        print("cache/test.feather already exists, skipping...")
    
    print("\n" + "="*50)
    print("Preprocessing complete! Cached files ready.")
    print("="*50)

