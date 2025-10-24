"""
Stage 2: Feature Engineering with caching
Creates manual features following exact methodology
"""
import warnings
warnings.simplefilter('ignore')

import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import gc

CAT_FEATURES = ["B_30", "B_38", "D_114", "D_116", "D_117", "D_120", "D_126", "D_63", "D_64", "D_66", "D_68"]

def one_hot_encoding(df, cols):
    """One-hot encode categorical features"""
    for col in cols:
        if col in df.columns:
            print(f'One-hot encoding: {col}')
            dummies = pd.get_dummies(df[col], prefix=f'oneHot_{col}')
            df = pd.concat([df, dummies], axis=1)
    return df

def create_aggregations(df, lastk=None, prefix=''):
    """Create aggregated features for all data, last3, or last6 rows"""
    
    all_cols = [c for c in df.columns if c not in ['customer_ID', 'S_2']]
    num_features = [col for col in all_cols if col not in CAT_FEATURES]
    
    # Fill NaN in S_ and P_ columns with 0
    for col in [c for c in df.columns if 'S_' in c or 'P_' in c]:
        if col != 'S_2':
            df[col] = df[col].fillna(0)
    
    # Filter to lastk rows if specified
    if lastk is not None:
        prefix = f'last{lastk}_' + prefix
        print(f'Filtering to last {lastk} rows...')
        df['rank'] = df.groupby('customer_ID')['S_2'].rank(ascending=False)
        df = df.loc[df['rank'] <= lastk].reset_index(drop=True)
        df = df.drop(['rank'], axis=1)
        print(f'Shape after filtering: {df.shape}')
    
    features_list = []
    
    # One-hot encode categorical features (for all data and last3)
    if prefix in ['', 'last3_']:
        df = one_hot_encoding(df, CAT_FEATURES)
        one_hot_features = [col for col in df.columns if 'oneHot' in col]
        
        # Categorical aggregations
        print(f"Creating categorical features...")
        if lastk is None:
            cat_agg = df.groupby("customer_ID")[one_hot_features].agg(['mean', 'std', 'sum', 'last'])
        else:
            cat_agg = df.groupby("customer_ID")[one_hot_features].agg(['mean', 'std', 'sum'])
        cat_agg.columns = [f'{prefix}{"_".join(x)}' for x in cat_agg.columns]
        features_list.append(cat_agg)
        
        # Original categorical features
        if lastk is None:
            cat_orig = df.groupby("customer_ID")[CAT_FEATURES].agg(['last', 'nunique'])
        else:
            cat_orig = df.groupby("customer_ID")[CAT_FEATURES].agg(['nunique'])
        cat_orig.columns = [f'{prefix}{"_".join(x)}' for x in cat_orig.columns]
        features_list.append(cat_orig)
        
        # Count
        count_agg = df.groupby("customer_ID")[['S_2']].agg(['count'])
        count_agg.columns = [f'{prefix}{"_".join(x)}' for x in count_agg.columns]
        features_list.append(count_agg)
    
    # Numerical features - raw
    print(f"Creating numerical features...")
    if lastk is None:
        num_agg = df.groupby("customer_ID")[num_features].agg(['mean', 'std', 'min', 'max', 'sum', 'last'])
    else:
        num_agg = df.groupby("customer_ID")[num_features].agg(['mean', 'std', 'min', 'max', 'sum'])
    num_agg.columns = [f'{prefix}{"_".join(x)}' for x in num_agg.columns]
    # Divide by 0.01 (equivalent to multiply by 100)
    for col in num_agg.columns:
        num_agg[col] = num_agg[col] // 0.01
    features_list.append(num_agg)
    
    # Diff features (for all data and last3)
    if prefix in ['', 'last3_']:
        print(f"Creating diff features...")
        diff_num_features = [f'diff_{col}' for col in num_features]
        cids = df['customer_ID'].values
        df_diff = df.groupby('customer_ID')[num_features].diff().add_prefix('diff_')
        df_diff.insert(0, 'customer_ID', cids)
        
        if lastk is None:
            diff_agg = df_diff.groupby("customer_ID")[diff_num_features].agg(['mean', 'std', 'min', 'max', 'sum', 'last'])
        else:
            diff_agg = df_diff.groupby("customer_ID")[diff_num_features].agg(['mean', 'std', 'min', 'max', 'sum'])
        diff_agg.columns = [f'{prefix}{"_".join(x)}' for x in diff_agg.columns]
        for col in diff_agg.columns:
            diff_agg[col] = diff_agg[col] // 0.01
        features_list.append(diff_agg)
    
    # Combine all features
    result = pd.concat(features_list, axis=1).reset_index()
    print(f'Feature shape: {result.shape}')
    
    return result

def create_rank_features(df, prefix='rank_'):
    """Create rank-based features"""
    print(f"Creating {prefix} features...")
    
    all_cols = [c for c in df.columns if c not in ['customer_ID', 'S_2']]
    num_features = [col for col in all_cols if col not in CAT_FEATURES]
    
    cids = df['customer_ID'].values
    
    if prefix == 'rank_':
        # Global rank
        df_rank = df.groupby('customer_ID')[num_features].rank(pct=True).add_prefix('rank_')
    elif prefix == 'ym_rank_':
        # Month-based rank
        df['ym'] = df['S_2'].apply(lambda x: x[:7])
        df_rank = df.groupby('ym')[num_features].rank(pct=True).add_prefix('ym_rank_')
    
    df_rank.insert(0, 'customer_ID', cids)
    rank_features = df_rank.columns.tolist()[1:]
    
    # Aggregate rank features
    rank_agg = df_rank.groupby("customer_ID")[rank_features].agg(['last'])
    rank_agg.columns = [f'{prefix}{"_".join(x)}' for x in rank_agg.columns]
    
    result = rank_agg.reset_index()
    print(f'Rank feature shape: {result.shape}')
    
    return result

if __name__ == '__main__':
    os.makedirs('cache', exist_ok=True)
    
    print("Loading cached feather files...")
    train = pd.read_feather('cache/train.feather')
    test = pd.read_feather('cache/test.feather')
    df = pd.concat([train, test], ignore_index=True)
    del train, test
    gc.collect()
    
    print(f"Combined shape: {df.shape}")
    
    # Configuration matching reference solution
    configs = [
        # All data with raw, diff, rank
        {'lastk': None, 'prefix': '', 'do_rank': True},
        # Last 3 rows with raw, diff
        {'lastk': 3, 'prefix': '', 'do_rank': False},
        # Last 6 rows with raw only
        {'lastk': 6, 'prefix': '', 'do_rank': False},
    ]
    
    for config in configs:
        lastk = config['lastk']
        prefix = config['prefix']
        do_rank = config['do_rank']
        
        suffix = '' if lastk is None else f'_last{lastk}'
        cache_path = f'cache/features{suffix}.feather'
        
        if os.path.exists(cache_path):
            print(f"\n{cache_path} already exists, skipping...")
            continue
        
        print(f"\n{'='*50}")
        print(f"Creating features: lastk={lastk}, prefix={prefix}")
        print(f"{'='*50}")
        
        try:
            df_copy = df.copy()
            features = create_aggregations(df_copy, lastk=lastk, prefix=prefix)
            
            print(f"Saving to {cache_path}...")
            print(f"Features shape: {features.shape}, Memory size: {features.memory_usage(deep=True).sum() / 1024**3:.2f} GB")
            
            features.to_feather(cache_path)
            print(f"Successfully saved to {cache_path}")
            
            del df_copy, features
            gc.collect()
        except Exception as e:
            print(f"[ERROR] Failed to process lastk={lastk}: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    # Create rank features from full data
    if not os.path.exists('cache/features_rank.feather'):
        try:
            print(f"\n{'='*50}")
            print("Creating global rank features")
            print(f"{'='*50}")
            rank_features = create_rank_features(df.copy(), prefix='rank_')
            
            print(f"Saving to cache/features_rank.feather...")
            print(f"Rank features shape: {rank_features.shape}, Memory size: {rank_features.memory_usage(deep=True).sum() / 1024**3:.2f} GB")
            
            rank_features.to_feather('cache/features_rank.feather')
            print("Successfully saved to cache/features_rank.feather")
            del rank_features
            gc.collect()
        except Exception as e:
            print(f"[ERROR] Failed to create rank features: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    if not os.path.exists('cache/features_ym_rank.feather'):
        try:
            print(f"\n{'='*50}")
            print("Creating month-based rank features")
            print(f"{'='*50}")
            ym_rank_features = create_rank_features(df.copy(), prefix='ym_rank_')
            
            print(f"Saving to cache/features_ym_rank.feather...")
            print(f"YM rank features shape: {ym_rank_features.shape}, Memory size: {ym_rank_features.memory_usage(deep=True).sum() / 1024**3:.2f} GB")
            
            ym_rank_features.to_feather('cache/features_ym_rank.feather')
            print("Successfully saved to cache/features_ym_rank.feather")
            del ym_rank_features
            gc.collect()
        except Exception as e:
            print(f"[ERROR] Failed to create month rank features: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    print("\n" + "="*50)
    print("Feature engineering complete! All features cached.")
    print("="*50)

