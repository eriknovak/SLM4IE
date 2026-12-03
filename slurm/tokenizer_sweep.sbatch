#!/bin/bash
# Run one step of the tokenizer-comparison sweep on a SLURM node, over every run
# in configs/tokenizers/sweep.yaml.
#
# Parameters:
#   $1  the sweep step: train, evaluate or export
#
# The resources below fit train (8 h, 16 cores). evaluate needs about 4 h and
# 8 cores, export 1 h and 4; pass them to sbatch to override. Set
# MLFLOW_TRACKING_URI (and mlflow.enabled in the config) to log train and
# evaluate runs.
#
# Example:
#   sbatch --time=04:00:00 --cpus-per-task=8 slurm/tokenizer_sweep.sbatch evaluate
#
#SBATCH --job-name=slm4ie-tokenizer-sweep          # Name of the job
#SBATCH --account=[account_name]                   # Account name
#SBATCH --output=slurm/logs/%j-tokenizer-sweep.out # Standard output file (%j = job ID)
#SBATCH --error=slurm/logs/%j-tokenizer-sweep.out  # Standard error file (same as output file)
#SBATCH --time=08:00:00                            # Time limit (format: HH:MM:SS)
#SBATCH --partition=cpu                            # Every sweep step is CPU-bound
#SBATCH --cpus-per-task=16                         # Cores for the parallel runs
#SBATCH --nodes=1                                  # Number of nodes to allocate
#SBATCH --ntasks=1                                 # Total number of tasks (processes)
#SBATCH --ntasks-per-node=1                        # Number of tasks per node

set -e # exit on error

# check the step; export runs in one process, so it takes no worker count
step="${1:-}"
case "${step}" in
    train | evaluate) workers=(--max-workers "${SLURM_CPUS_PER_TASK:-1}") ;;
    export) workers=() ;;
    *)
        echo "Unknown step '${step}'; expected train, evaluate or export." >&2
        exit 2
        ;;
esac

echo "# ==============================================="
echo "# Job information"
echo "# ==============================================="
echo "Running on host: $(hostname)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "NODELIST=${SLURM_NODELIST}"
echo "Current working directory: $(pwd)"
echo "Start time: $(date)"
echo ""

echo "# ==============================================="
echo "# Tokenizer sweep: ${step}"
echo "# ==============================================="
echo ""

# the tokenizers group pulls in tokenizers, sentencepiece, transformers and mlflow
uv run --group tokenizers python scripts/sweep_tokenizers.py "${step}" \
    --config configs/tokenizers/sweep.yaml \
    --all "${workers[@]}"
