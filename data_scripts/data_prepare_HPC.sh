#!/bin/bash
set -eu

workspace=${1:?Please provide the HPC workspace path}
workspace=$(cd "$workspace" && pwd -P)
cd "$(dirname "$0")/.."

# Extract once and make the dataset available after future logins.
unzip -nq "$workspace/data_upload.zip" -d "$workspace"
if [[ ! data -ef "$workspace/data" ]]; then
    ln -sT "$workspace/data" data
fi

echo "Dataset ready."
