#!/bin/bash

# ============================================================
# SLURM RESOURCE CONFIGURATION
# ============================================================

# Name of the job displayed in the Slurm job queue.
#SBATCH --job-name=mnist-cpu

# Select the Barnard CPU partition.
#SBATCH --partition=barnard

# Request one compute node (one physical server).
#SBATCH --nodes=1

# Request one task, since we run one Python training process.
#SBATCH --ntasks=1

# Allocate four CPU cores/threads to the Python process e.g. sklearn GRIDSEARCH can use this.
#SBATCH --cpus-per-task=4

# Request 16 GB of system RAM for the training process.
#SBATCH --mem=16G

# Maximum allowed runtime in hours:minutes:seconds.
# CPU training may take longer than GPU training.
#SBATCH --time=02:00:00

# Declare that the job needs access to the Horse filesystem.
#SBATCH --licenses=horse

# Store terminal output and errors in a job-specific log file.
# %x represents the job name and %j represents the job ID.
#SBATCH --output=%x-%j.out


# ============================================================
# JOB EXECUTION
# ============================================================

# Stop executing the script if a command fails.
set -e

# Change to the directory from which the job was submitted.
cd "$SLURM_SUBMIT_DIR"

# Make the locally installed uv executable available.
export PATH="$HOME/.local/bin:$PATH"

# Limit OpenMP threads to the allocated CPU resources.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# Print information about the allocated job and compute node.
echo "Job ID: $SLURM_JOB_ID"
echo "Compute node: $(hostname)"

# Execute the training script using the previously installed
# Python environment, without downloading dependencies.
srun uv run --no-sync --offline python -u -m hpc_example.train_simple_CNN

# Print a message after successful completion.
echo "Training completed successfully."