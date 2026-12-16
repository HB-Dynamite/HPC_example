#!/bin/bash

# Stop the script if a command fails.
set -e

# Create the local data directory if it does not exist.
mkdir -p data

# Google Drive ID of the dataset.
FILE_ID="1Q_NtlyLb0ApdeRneYJ4fFmdlf5Hx3r2H"

# Download the dataset using gdown.
# uvx runs gdown without adding it to our project dependencies.
uvx gdown "$FILE_ID" -O data/download.zip

# Extract the downloaded ZIP archive into the data directory.
# -q: Quiet mode.
# -d: Destination directory.
unzip -q data/download.zip -d data/

# Remove the downloaded ZIP archive after successful extraction.
# We only need the extracted files.
rm data/download.zip

echo "Dataset downloaded and extracted successfully."