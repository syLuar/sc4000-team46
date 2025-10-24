"""
Master pipeline script
Runs all stages with proper caching
"""
import os
import subprocess
import sys

def run_stage(script_name, description):
    """Run a pipeline stage"""
    print("\n" + "="*70)
    print(f"  {description}")
    print("="*70 + "\n")
    
    # Use the same python interpreter that's running this script
    python_exe = sys.executable
    print(f"Using Python: {python_exe}")
    
    result = subprocess.run([python_exe, '-u', script_name], check=False)
    
    if result.returncode != 0:
        print(f"\n[ERROR] Stage failed: {script_name}")
        sys.exit(1)
    
    print(f"\n[SUCCESS] {description} completed!")

def main():
    print("="*70)
    print("  AMEX DEFAULT PREDICTION PIPELINE")
    print("="*70)
    
    # Stage 1: Preprocess and cache
    if not (os.path.exists('cache/train.feather') and os.path.exists('cache/test.feather')):
        run_stage('preprocess.py', 'Stage 1: Denoise and Cache Data')
    else:
        print("\n[SKIP] Stage 1: Cached feather files already exist")
    
    # Stage 2: Feature engineering
    features_exist = (
        os.path.exists('cache/features.feather') and
        os.path.exists('cache/features_last3.feather') and
        os.path.exists('cache/features_last6.feather') and
        os.path.exists('cache/features_rank.feather') and
        os.path.exists('cache/features_ym_rank.feather')
    )
    
    if not features_exist:
        run_stage('features.py', 'Stage 2: Feature Engineering')
    else:
        print("\n[SKIP] Stage 2: All feature files already cached")
    
    # Stage 3: Train models
    run_stage('train.py', 'Stage 3: Train Models and Create Submission')
    
    print("\n" + "="*70)
    print("  PIPELINE COMPLETE!")
    print("="*70)
    print("\nSubmission file: submission.csv")

if __name__ == '__main__':
    main()

