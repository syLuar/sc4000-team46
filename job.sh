#!/bin/bash
# SLURM script for AMEX Default Prediction training

#SBATCH --job-name=AmexTrain
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --mail-type=END
#SBATCH --output=logs/output_%x_%j.out
#SBATCH --error=logs/error_%x_%j.err
#SBATCH --no-requeue
#SBATCH --chdir=/home/UG/luar0003/sc4000-amex

set -euo pipefail
export PYTHONUNBUFFERED=1   # live logs

# Load required modules
module load cuda/12.4

mkdir -p logs

# Preflight: verify dataset exists on this filesystem
if [ ! -d "data" ]; then
  echo "[ERROR] data/ directory not found in $(pwd)"
  echo "        Download the AMEX dataset using Kaggle CLI and extract to data/"
  exit 1
fi

# Create and activate venv, always install requirements
if [ ! -d env ]; then
    python -m venv env
fi
source env/bin/activate
python -m pip install --upgrade pip wheel setuptools
pip install -r requirements.txt

# Log GPU state
nvidia-smi || true

# Run full pipeline with caching
# Explicitly use venv python to ensure all dependencies are available
./env/bin/python -u run_pipeline.py
