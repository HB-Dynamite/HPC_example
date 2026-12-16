#!/bin/bash

# Stop the script if a command fails.
set -e

# Read the destination workspace path from the first argument.
WORKSPACE="${1:?Please provide the HPC workspace path}"

# Name of the ZIP archive that we will create.
ARCHIVE="data_upload.zip"

# Remove any previous generated upload archive.
# This prevents outdated files from remaining inside the ZIP.
rm -f "$ARCHIVE"

# Compress the entire data directory into one ZIP archive.
# -r: Recursively include all files and subdirectories.
zip -r "$ARCHIVE" data/

# Transfer the archive to the HPC workspace.
# -a: Archive mode.
# -v: Verbose output.
# -P: Show progress and retain partially transferred files.
rsync -avP "$ARCHIVE" "dataport:$WORKSPACE/"

echo "Dataset uploaded successfully."