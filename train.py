"""
Stage 3: Train models using cached features
"""
import warnings
warnings.simplefilter('ignore')

import numpy as np
import pandas as pd
import pickle
import gc
import os
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from models import train_lgb_fold

# Configuration
SEED = 42
N_FOLDS = 5

np.random.seed(SEED)

def amex_metric(y_true, y_pred):
    """
    AMEX competition metric
    Reference: https://www.kaggle.com/competitions/amex-default-prediction/overview/evaluation
    """
    def top_four_percent_captured(y_true, y_pred):
        df = pd.DataFrame({'true': y_true, 'pred': y_pred})
        df = df.sort_values('pred', ascending=False)
        df['weight'] = df['true'].apply(lambda x: 20 if x == 0 else 1)
        four_pct_cutoff = int(0.04 * df['weight'].sum())
        df['weight_cumsum'] = df['weight'].cumsum()
        df_cutoff = df[df['weight_cumsum'] <= four_pct_cutoff]
        return (df_cutoff['true'] == 1).sum() / (df['true'] == 1).sum()
    
    def weighted_gini(y_true, y_pred):
        df = pd.DataFrame({'true': y_true, 'pred': y_pred})
        df = df.sort_values('pred', ascending=False)
        df['weight'] = df['true'].apply(lambda x: 20 if x == 0 else 1)
        df['random'] = (df['weight'] / df['weight'].sum()).cumsum()
        df['cumsum_true'] = (df['true'] * df['weight']).cumsum()
        df['cumsum_true_normalized'] = df['cumsum_true'] / df['cumsum_true'].max()
        return (df['cumsum_true_normalized'] - df['random']).sum()
    
    def normalized_weighted_gini(y_true, y_pred):
        y_true_pred = y_true
        return weighted_gini(y_true, y_pred) / weighted_gini(y_true, y_true_pred)
    
    g = normalized_weighted_gini(y_true, y_pred)
    d = top_four_percent_captured(y_true, y_pred)
    
    return 0.5 * (g + d)

def load_features():
    """Load all cached features"""
    # Check if merged features already exist
    merged_cache_path = 'cache/features_merged.feather'
    if os.path.exists(merged_cache_path):
        print("Loading merged features from cache...")
        try:
            df = pd.read_feather(merged_cache_path)
            print(f"  ✓ Loaded merged features: {df.shape}")
            return df
        except Exception as e:
            print(f"  ✗ Corrupted, will regenerate: {str(e)}")
            os.remove(merged_cache_path)
    
    print("Loading cached features...")
    
    features_list = []
    
    feature_files = [
        ('cache/features.feather', 'all data features'),
        ('cache/features_last3.feather', 'last 3 features'),
        ('cache/features_last6.feather', 'last 6 features'),
        ('cache/features_rank.feather', 'rank features'),
        ('cache/features_ym_rank.feather', 'month rank features'),
    ]
    
    for file_path, description in feature_files:
        if os.path.exists(file_path):
            try:
                print(f"Loading {description}...")
                df = pd.read_feather(file_path)
                features_list.append(df)
                print(f"  ✓ Loaded {df.shape}")
            except Exception as e:
                print(f"  ✗ ERROR: {file_path} is corrupted: {str(e)}")
                print(f"  Please delete it and rerun: rm {file_path}")
                raise
        else:
            print(f"  ⚠ {file_path} not found - skipping")
    
    print("Merging all features (this may take 2-5 minutes)...")
    df = features_list[0]
    for i, feat_df in enumerate(features_list[1:], 1):
        print(f"  Merging {i}/{len(features_list)-1}...")
        df = df.merge(feat_df, on='customer_ID', how='left')
    
    print(f"Total feature shape: {df.shape}")
    
    # Cache merged features for next run
    print(f"Caching merged features to {merged_cache_path}...")
    df.to_feather(merged_cache_path)
    print("  ✓ Cached!")
    
    return df

def main():
    print("="*50)
    print("Loading data and features")
    print("="*50)
    
    # Load labels
    labels_path = 'data/train_labels.csv'
    labels = pd.read_csv(labels_path)
    print(f"Labels: {labels.shape}")
    
    # Load aggregated features
    features = load_features()
    
    # Split train/test
    train_features = features[features['customer_ID'].isin(labels['customer_ID'])].copy()
    test_features = features[~features['customer_ID'].isin(labels['customer_ID'])].copy()
    
    # Merge labels
    train_features = train_features.merge(labels, on='customer_ID', how='left')
    
    print(f"Train features: {train_features.shape}")
    print(f"Test features: {test_features.shape}")
    
    # Prepare data with memory optimization
    feature_cols = [c for c in train_features.columns if c not in ['customer_ID', 'target']]
    
    print("\nExtracting arrays with memory optimization...")
    # Convert to float32 to save memory (halves memory usage)
    print("  Converting to float32...")
    train_features[feature_cols] = train_features[feature_cols].astype(np.float32)
    test_features[feature_cols] = test_features[feature_cols].astype(np.float32)
    
    print("  Extracting train arrays...")
    X = train_features[feature_cols].values
    y = train_features['target'].values
    
    print("  Extracting test arrays...")
    test_ids = test_features['customer_ID'].values
    X_test = test_features[feature_cols].values
    
    # Free memory immediately
    print("  Freeing dataframe memory...")
    del train_features, test_features
    gc.collect()
    
    print(f"\nFeature dimension: {X.shape[1]}")
    print(f"Memory usage - X: {X.nbytes / 1024**3:.2f} GB, y: {y.nbytes / 1024**2:.2f} MB")
    print(f"Data types - X: {X.dtype}, y: {y.dtype}")
    
    # Check for issues
    print("\nData validation:")
    print(f"  NaN in X: {np.isnan(X).sum()}")
    print(f"  Inf in X: {np.isinf(X).sum()}")
    print(f"  NaN in y: {np.isnan(y).sum()}")
    
    # Train 2 LightGBM Models for ensemble
    print("\n" + "="*50)
    print("Training 2 LightGBM Models for Ensemble")
    print("="*50)
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    # MODEL 1: Standard configuration (seed=42)
    print("\n" + "="*50)
    print("MODEL 1: LightGBM DART (seed=42)")
    print("="*50)
    
    oof_lgb1 = np.zeros(len(y))
    test_lgb1 = np.zeros(len(X_test))
    models_lgb1 = []
    
    os.makedirs('models', exist_ok=True)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\nModel 1 - Fold {fold+1}/{N_FOLDS}")
        
        fold_model_path = f'models/lgb_fold{fold}.txt'
        if os.path.exists(fold_model_path):
            print(f"✓ Loading from checkpoint: {fold_model_path}")
            model = lgb.Booster(model_file=fold_model_path)
            models_lgb1.append(model)
            
            X_val = X[val_idx]
            oof_lgb1[val_idx] = model.predict(X_val)
            test_lgb1 += model.predict(X_test) / N_FOLDS
            
            fold_amex = amex_metric(y[val_idx], oof_lgb1[val_idx])
            print(f"Fold {fold+1} AMEX: {fold_amex:.6f} (from checkpoint)")
            continue
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model = train_lgb_fold(X_train, y_train, X_val, y_val, fold_idx=fold, model_name='lgb')
        models_lgb1.append(model)
        
        oof_lgb1[val_idx] = model.predict(X_val)
        test_lgb1 += model.predict(X_test) / N_FOLDS
        
        fold_amex = amex_metric(y_val, oof_lgb1[val_idx])
        print(f"Fold {fold+1} AMEX: {fold_amex:.6f}")
    
    oof_amex_lgb1 = amex_metric(y, oof_lgb1)
    print(f"\nMODEL 1 OOF AMEX: {oof_amex_lgb1:.6f}")
    
    # MODEL 2: Different seed configuration (seed=123)
    print("\n" + "="*50)
    print("MODEL 2: LightGBM DART (seed=123, different bagging)")
    print("="*50)
    
    # Re-create folds with different seed for diversity
    skf2 = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=123)
    
    oof_lgb2 = np.zeros(len(y))
    test_lgb2 = np.zeros(len(X_test))
    models_lgb2 = []
    
    for fold, (train_idx, val_idx) in enumerate(skf2.split(X, y)):
        print(f"\nModel 2 - Fold {fold+1}/{N_FOLDS}")
        
        fold_model_path = f'models/lgb2_fold{fold}.txt'
        if os.path.exists(fold_model_path):
            print(f"✓ Loading from checkpoint: {fold_model_path}")
            model = lgb.Booster(model_file=fold_model_path)
            models_lgb2.append(model)
            
            X_val = X[val_idx]
            oof_lgb2[val_idx] = model.predict(X_val)
            test_lgb2 += model.predict(X_test) / N_FOLDS
            
            fold_amex = amex_metric(y[val_idx], oof_lgb2[val_idx])
            print(f"Fold {fold+1} AMEX: {fold_amex:.6f} (from checkpoint)")
            continue
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Use seed=123 for model 2
        model = train_lgb_fold(X_train, y_train, X_val, y_val, fold_idx=fold, model_name='lgb2', params={'seed': 123})
        models_lgb2.append(model)
        
        oof_lgb2[val_idx] = model.predict(X_val)
        test_lgb2 += model.predict(X_test) / N_FOLDS
        
        fold_amex = amex_metric(y_val, oof_lgb2[val_idx])
        print(f"Fold {fold+1} AMEX: {fold_amex:.6f}")
    
    oof_amex_lgb2 = amex_metric(y, oof_lgb2)
    print(f"\nMODEL 2 OOF AMEX: {oof_amex_lgb2:.6f}")
    
    # ENSEMBLE: Weighted average of both models
    print("\n" + "="*50)
    print("ENSEMBLE: Combining Model 1 + Model 2")
    print("="*50)
    
    WEIGHT1 = 0.45
    WEIGHT2 = 0.55
    
    oof_lgb = WEIGHT1 * oof_lgb1 + WEIGHT2 * oof_lgb2
    test_lgb = WEIGHT1 * test_lgb1 + WEIGHT2 * test_lgb2
    
    oof_amex_lgb = amex_metric(y, oof_lgb)
    print(f"ENSEMBLE OOF AMEX: {oof_amex_lgb:.6f}")
    print(f"Weights: Model1={WEIGHT1:.2f}, Model2={WEIGHT2:.2f}")
    
    models_lgb = models_lgb1  # For saving
    
    # Save LGB model
    with open('models/lgb_all_folds.pkl', 'wb') as f:
        pickle.dump(models_lgb, f)
    print("LightGBM models saved to models/lgb_all_folds.pkl")
    print("Individual fold checkpoints already saved during training")
    
    test_ensemble = test_lgb
    
    # Create submission
    print("\n" + "="*50)
    print("Creating submission")
    print("="*50)
    
    submission = pd.DataFrame({
        'customer_ID': test_ids,
        'prediction': test_ensemble
    })
    submission.to_csv('submission.csv', index=False)
    print("Submission saved to submission.csv")
    
    print("\nTraining complete!")

if __name__ == '__main__':
    import sys
    import traceback
    
    try:
        main()
    except Exception as e:
        print("\n" + "="*70, file=sys.stderr)
        print("FATAL ERROR IN TRAIN.PY", file=sys.stderr)
        print("="*70, file=sys.stderr)
        print(f"\nError: {str(e)}", file=sys.stderr)
        print("\nFull traceback:", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        print("="*70, file=sys.stderr)
        
        # Also print to stdout so it shows up in output log
        print("\n" + "="*70)
        print("FATAL ERROR IN TRAIN.PY")
        print("="*70)
        print(f"\nError: {str(e)}")
        print("\nFull traceback:")
        traceback.print_exc()
        print("="*70)
        
        sys.exit(1)
