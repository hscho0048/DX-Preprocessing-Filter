# Raw Text Model Benchmark Client

This folder is the execution side. Use it from WSL/Jupyter to read a CSV column, send text batches to the deployed RunPod Serverless endpoint, and save clean output files.

The RunPod deployment code lives separately in:

```text
../runpod-korean-text-benchmark/
```

## Setup

From WSL:

```bash
cd /mnt/c/Users/choho/preprocess_filter/raw-text-model-benchmark
cp .env.example .env
nano .env

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/runpod_csv_column_benchmark.ipynb
```

Edit `.env`:

```text
RUNPOD_API_KEY=your_runpod_api_key
ENDPOINT_ID=your_serverless_endpoint_id
CSV_PATH=data/raw_crawled_text.csv
TEXT_COLUMN=text
MODELS=sentiment_whitepeak,spam_youtube,zero_shot_ad
BATCH_SIZE=8
REQUEST_CHUNK_SIZE=100
RUNPOD_MODE=runsync
```

`BATCH_SIZE` is sent to the worker and controls model inference batch size. `REQUEST_CHUNK_SIZE` controls how many CSV rows this client sends to RunPod per API request.

## Input

Put CSV files under:

```text
data/
```

Default input:

```text
data/raw_crawled_text.csv
```

Set the target column with:

```text
TEXT_COLUMN=text
```

## Outputs

Every run writes to one timestamped folder:

```text
outputs/runpod_csv_benchmark/YYYYMMDD_HHMMSS/
```

Files:

```text
run_config.json
raw_responses.json
predictions_flat.csv
```

## Recommended Model Flow

Start small:

```text
MODELS=sentiment_whitepeak,spam_youtube,zero_shot_ad
```

Add emotion:

```text
MODELS=sentiment_whitepeak,emotion_roberta,spam_sms,spam_youtube,zero_shot_ad
```

Test XDAC alone after HF gated access is confirmed on the worker:

```text
MODELS=xdac
```

