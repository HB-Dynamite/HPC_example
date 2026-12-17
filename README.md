# HPC Starter Project: MNIST Object Detection

A small example project for the TU Dresden HPC system. Learn how to access the Systems, transfer a custom dataset, set up a Python environment with uv, and run code using Slurm.

## What are we training?

Our custom MNIST OD dataset contains one digit per 300 × 300 grayscale image, with 10,000 training and 1,000 test images. A small CNN predicts the digit class and its bounding box. This is the object detection example form the exercise of the course AI4AA.

## Prerequisites

- ZIH account
- HPC project membership (email your supervisor for access)
- GitHub account

On your **Linux or macOS computer**, you’ll need these tools.

- Bash and Git
- [uv](https://docs.astral.sh/uv/getting-started/installation/) for running `uvx`
- SSH client and `ssh-copy-id` for connecting to the HPC
- `zip` and `unzip` for packaging and extracting the dataset
- `rsync` for uploading data and downloading results

Check whether `rsync` is installed in your local terminal.

```bash
rsync --version
```

If the command is missing, install `rsync` locally.

| System | Installation command |
| --- | --- |
| Ubuntu or Debian | `sudo apt install rsync` |
| macOS with Homebrew | `brew install rsync` |

## 1. Fork the repository and clone it locally

1. Open [HB-Dynamite/HPC_example](https://github.com/HB-Dynamite/HPC_example) on GitHub and click **Fork**.
2. Select your account, keep the name `HPC_example` and click **Create fork**.
3. On your fork, copy the URL under **Code → HTTPS**. You’ll use it on your computer and again on the HPC.

**Local terminal** — replace `YOUR_GITHUB_USERNAME` with your GitHub username.

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/HPC_example.git
cd HPC_example
```

## 2. Download the data on your computer

Run the following command from the local project folder.

```bash
bash data_scripts/data_download.sh
```

The script downloads the archive from Google Drive, extracts it into `data/` and removes the ZIP. If you already downloaded the archive from OPAL, extract it into `data/` and skip the script.

Check that you have this structure. Open a PNG and the matching TXT file to see how the digit and its bounding box are stored.

```text
data/mnist_detection/
├── train/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## 3. Explore the repository

Open the local `HPC_example` folder in VS Code.

| File | What to look for |
| --- | --- |
| [train_simple_CNN.py](src/hpc_example/train_simple_CNN.py) | Start at `main()`. Find the data path, device selection, training loop and evaluation. |
| [train_CPU.slurm](slurm/train_CPU.slurm) and [train_GPU.slurm](slurm/train_GPU.slurm) | Compare the partitions, time limits and GPU requests. |
| [data_scripts](data_scripts/) | How the dataset is downloaded and transferred |
| [ssh_configs](ssh_configs) | Connection settings for Barnard, Capella and Dataport |
| [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) | Python requirements and dependency versions |

Optionally, run `uv sync --locked` locally to explore the Python environment.

## 4. Connect to the HPC via SSH

### Set up SSH on your computer

You need an active HPC project with access to Barnard (CPU) and Capella (GPU), your ZIH login and the project account name provided by the instructor/supervisor.

**Use the TU Dresden campus network or VPN**.

Open a **local terminal** on your computer. You can also use **Terminal → New Terminal** in VS Code.

If you do not already have an SSH key, generate one.

```bash
ssh-keygen -t ed25519
```

Use `ssh-copy-id` to register your public key on the HPC.

```bash
ssh-copy-id -i ~/.ssh/id_ed25519.pub YOUR_ZIH_LOGIN@login1.barnard.hpc.tu-dresden.de
```

Open or create the **local** SSH configuration file `~/.ssh/config`. Copy the contents of [ssh_configs](ssh_configs) into that file, keeping any existing unrelated entries. Replace `YOUR_ZIH_LOGIN` with your own login.


### Log in to Capella

Keep your local terminal open for file transfers. In a second **local terminal**, run

```bash
ssh capella
```

This terminal is now your **Capella login shell**. Use it for all HPC commands below. Slurm will allocate the compute node when your training job starts.

## 5. Clone your fork on the HPC

In the **Capella login shell**, use the same fork URL as in step 1.

```bash
mkdir -p "$HOME/projects"
cd "$HOME/projects"
git clone https://github.com/YOUR_GITHUB_USERNAME/HPC_example.git
cd HPC_example
git remote -v
```

Check that `origin` points to your fork. Barnard and Capella share your home directory, so you only clone once on the HPC.

## 6. Create a workspace for the dataset

Continue in the **Capella login shell**.

```bash
ws_allocate --filesystem horse mnist_od 100
```

This requests a temporary workspace for 100 days. Copy the absolute path printed by the command, for example `/data/horse/ws/YOUR_ZIH_LOGIN-mnist_od` (your actual path will differ).

Allocate the workspace once. Use the same path in steps 7 and 9. You can look it up with `ws_list` on either cluster.

## 7. Package and upload the dataset

**Local terminal** — return to the local repository from step 1. Replace the example path with the exact path printed by `ws_allocate`.

```bash
bash data_scripts/data_upload_HPC.sh /data/horse/ws/YOUR_ZIH_LOGIN-mnist_od
```

The script uses `zip` to replace `data_upload.zip` with a fresh archive of the entire `data/` folder. It then uses `rsync` and the `dataport` SSH alias to transfer one archive instead of roughly 22,000 files.

## 8. Install dependencies on the HPC

**Capella login shell** — if uv is missing, install it first.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Create the Python 3.14 environment from the committed lockfile and check that the training module imports.

```bash
cd ~/projects/HPC_example
uv sync --locked
uv run --no-sync --offline python -c "import hpc_example.train_simple_CNN"
```

## 9. Prepare the dataset

**Capella login shell** — from the project folder, run

```bash
bash data_scripts/data_prepare_HPC.sh /data/horse/ws/YOUR_ZIH_LOGIN-mnist_od
```

Use the workspace path from step 6. The script extracts the dataset there and creates a link called `data` in your project. Training reads `data/mnist_detection` and saves results in the project’s own `results/` folder.

**On your next login**, run `ssh capella`, then `cd ~/projects/HPC_example` and continue at step 10 while the workspace is active.

If you used the earlier setup with symbolic links, run `[ -L results ] && unlink results` from the HPC project folder once. This leaves your previous results in the workspace.

## 10. Submit a GPU job

**Capella login shell** — submit from the project root. Replace `YOUR_PROJECT` with your project account.

```bash
cd ~/projects/HPC_example
sbatch --account=YOUR_PROJECT slurm/train_GPU.slurm
```

Save the job ID printed by `sbatch`. The job requests one GPU, four CPU cores, 16 GB of RAM and 30 minutes. By default the model trains for 10 epochs with 100 images per batch.

**Run one job at a time and download the results before the next run.** Each job writes the same filenames.

## 11. Monitor training and inspect the results

**Capella login shell** — replace `12345` with your job ID. The log appears when the job starts.

```bash
JOB_ID=12345
squeue -u "$USER"
tail -f "mnist-gpu-$JOB_ID.out"
```

Look for `Training device: cuda`. Press **Ctrl+C** to stop following the log while training continues. To cancel the job, use `scancel "$JOB_ID"`.

After the job finishes, check for `COMPLETED` and exit code `0:0`.

```bash
sacct -j "$JOB_ID" --format=JobID,State,Elapsed,AllocTRES,ExitCode
ls -lh results/
cat results/metrics.json
```

Inspect the losses in `training.csv` and the bounding boxes in `prediction_1.png`. The file `metrics.json` reports classification accuracy, mean intersection over union (IoU), the fraction of invalid boxes and training time. The weights are in `model.pth`.

## 12. Download the results

**Local terminal** — from your local repository, substitute your job ID.

```bash
JOB_ID=12345
mkdir -p "results/$JOB_ID"
rsync -avP dataport:projects/HPC_example/results/ "results/$JOB_ID/"
```

This saves a separate local copy for each job.

## Exercises

1. For a short trial, set `num_epochs = 1` before submission using `nano src/hpc_example/train_simple_CNN.py` in the Capella login shell. Save the results, restore 10 epochs and repeat.
2. Compare CPU and GPU training with identical settings. Run `ssh barnard` from a local terminal, then run `cd ~/projects/HPC_example` and `sbatch --account=YOUR_PROJECT slurm/train_CPU.slurm`. Monitor the job on Barnard using `mnist-cpu-$JOB_ID.out`.
3. Change `batch_size` in `main()` to 32 and then 128. Compare training times and losses. Use a validation split for model selection.
4. Explain which files belong in Git, temporary workspaces and permanent storage.

## References

- [ZIH HPC: SSH login](https://compendium.hpc.tu-dresden.de/access/ssh_login/)
- [ZIH HPC: Open OnDemand](https://compendium.hpc.tu-dresden.de/access/openondemand/)
- [ZIH HPC: data transfer](https://compendium.hpc.tu-dresden.de/data_transfer/dataport_nodes/)
- [ZIH HPC: workspaces](https://compendium.hpc.tu-dresden.de/data_lifecycle/workspaces/)
- [ZIH HPC: working filesystems](https://compendium.hpc.tu-dresden.de/data_lifecycle/working/)
- [ZIH HPC: GPU jobs](https://compendium.hpc.tu-dresden.de/jobs_and_resources/slurm_examples_with_gpu/)
- [uv documentation](https://docs.astral.sh/uv/)
- [PyTorch Dataset and DataLoader](https://pytorch.org/tutorials/beginner/basics/data_tutorial.html)

## Validation status

The full workflow has yet to be tested with a student account on ZIH and the complete dataset.
