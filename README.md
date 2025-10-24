# SC4000 Team 46 - Amex top 10% solution

Our project achieved a score of 0.79991, which is tied with #402 to #475 on the leaderboard with 4,876 participants. We discuss our project briefly below, and in depth in our report!

## Setup & Running

### 1. Download the Dataset

Download the competition data from Kaggle and save it to a `data/` folder:

```bash
kaggle competitions download -c amex-default-prediction
```

Ensure the downloaded files are placed in a `data/` directory in your project root.

### 2. Download cached features (cache.zip)

Download and place cache.zip in your working directory

### 3. Transfer Files to NTU GPU Cluster

Transfer all project files to the NTU GPU cluster using WinSCP, FileZilla, etc.

### 4. Unzip dataset into /data, cached features into /cache

### 5. Run the Pipeline

Submit the job using SLURM:

```bash
sbatch job.sh
```

The pipeline will automatically:
- Preprocess and denoise the data
- Engineer features with caching
- Train LightGBM models with 5-fold cross-validation
- Generate `submission.csv`

### 6. Expected Output

After successful completion, you'll find:
- **`submission.csv`** - Your final predictions (should match the one in the root directory)
- **Expected Score**: Top 10% on the Kaggle leaderboard

---

## Architecture Overview

This solution uses a **multi-stage feature engineering pipeline** with **LightGBM DART ensemble**:

### Feature Engineering
- **Denoising**: Floor numeric values to 100x scale to reduce noise
- **Aggregations**: Mean, std, min, max, sum, last for all statement rows
- **Temporal Features**: Separate aggregations for last 3 and last 6 rows
- **Diff Features**: First-order differences capture temporal changes
- **Rank Features**: Global and month-based percentile ranks
- **Categorical Encoding**: One-hot encoding with aggregated statistics

### Modeling
- **2 LightGBM DART models** with different seeds for diversity
- **5-fold stratified cross-validation** with early stopping
- **Ensemble**: Weighted average (0.45/0.55) of both models
- **Custom metric**: AMEX competition metric (weighted Gini + top 4% capture rate)

### Key Optimizations
- **Caching**: All intermediate features cached as Feather files for fast reloading
- **Memory efficiency**: Float32 conversion and incremental processing
- **Checkpointing**: Models saved after each fold to resume from failures
