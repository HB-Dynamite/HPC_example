#!/bin/bash

# ============================================================
# SLURM RESOURCE CONFIGURATION
# ============================================================

# Name of the job displayed in the Slurm job queue.
#SBATCH --job-name=mnist-gpu

# Select the Capella GPU partition.
#SBATCH --partition=capella

# Request one compute node (one physical server).
#SBATCH --nodes=1

# Request one task, since we run one Python training process.
#SBATCH --ntasks=1

# Allocate four CPU cores/threads to the Python process.
# These can be used for data loading and preprocessing.
#SBATCH --cpus-per-task=4

# Request one GPU per allocated compute node.
# GRES stands for Generic RESources.
#SBATCH --gres=gpu:1

# Request 16 GB of system RAM.
# This refers to CPU memory, not GPU memory.
#SBATCH --mem=16G

# Maximum allowed runtime in hours:minutes:seconds.
# Slurm terminates the job if this time limit is exceeded.
#SBATCH --time=00:30:00

# Declare that the job needs access to the Horse filesystem.
# This is where we will store our dataset in an HPC workspace.
#SBATCH --licenses=horse

# Store terminal output and error messages in a log file.
# %x is replaced by the job name.
# %j is replaced by the unique Slurm job ID.
#SBATCH --output=%x-%j.out


# ============================================================
# JOB EXECUTION
# ============================================================

# Stop executing the script if a command fails.
set -e

# Change to the directory from which the job was submitted.
# We assume that sbatch is executed from the project root.
cd "$SLURM_SUBMIT_DIR"

# Add the directory containing uv to the list of directories
# in which Bash searches for executable programs.
export PATH="$HOME/.local/bin:$PATH"

# Limit the number of threads used by OpenMP-based libraries
# to the number of CPU resources requested from Slurm.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# Print information about the allocated job and compute node.
echo "Job ID: $SLURM_JOB_ID"
echo "Compute node: $(hostname)"

# Display information about the allocated NVIDIA GPU,
# including its name, memory and current utilization.
nvidia-smi

# Start the Python training process within the Slurm allocation.
#
# srun: Executes a command using the allocated HPC resources.
# uv run: Executes Python inside our project's environment.
# --no-sync: Do not update or install Python dependencies.
# --offline: Prevent uv from accessing the internet.
# -u: Print Python output immediately, without buffering.
# -m: Execute the specified Python module.

srun uv run --no-sync --offline python -u -m hpc_example.train_simple_CNN

# Print a message after successful completion.
echo "Training completed successfully."