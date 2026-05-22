# DX Preprocessing Filter

Monorepo for raw Korean text preprocessing and model benchmark experiments.

## Folders

```text
DX-Preprocessing-Filter/
  runpod-korean-text-benchmark/  # RunPod Serverless worker to deploy
  raw-text-model-benchmark/      # WSL/Jupyter client that calls RunPod
```

Only `runpod-korean-text-benchmark` is deployed to RunPod. The notebook/client folder stays local and stores API keys, CSV inputs, and outputs.

## RunPod GitHub Deployment

In the RunPod console, select this repository and configure:

```text
Repository = DX-Preprocessing-Filter
Branch = main
Dockerfile Path = runpod-korean-text-benchmark/Dockerfile
```

The Dockerfile assumes the build context is the repository root, so it copies only:

```text
runpod-korean-text-benchmark/
```

into the image.

## Local Docker Build

Run from the repository root:

```bash
docker build --platform linux/amd64 \
  -f runpod-korean-text-benchmark/Dockerfile \
  -t your-dockerhub-id/korean-text-benchmark-runpod:v1 \
  .
```

Do not build from inside `runpod-korean-text-benchmark`; the Dockerfile paths are intentionally monorepo-root relative.

## Local CSV Execution

Run from WSL:

```bash
cd /mnt/c/Users/choho/preprocess_filter/raw-text-model-benchmark
cp .env.example .env
nano .env

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/runpod_csv_column_benchmark.ipynb
```

The real `.env`, CSV files, and outputs stay under `raw-text-model-benchmark` and should not be committed.

