# RunPod Korean Text Benchmark

RunPod Serverless deployment folder for the raw Korean text benchmark worker.

The important rule is simple: input text goes directly to models. The code only converts nulls to empty strings and non-string values to strings. It does not strip, clean HTML, remove emoji, count links, use keyword rules, normalize spacing, or create CatBoost/LightGBM features.

The WSL/Jupyter execution client lives separately in:

```text
../raw-text-model-benchmark/
```

## Project Layout

```text
runpod-korean-text-benchmark/
  Dockerfile
  requirements.txt
  handler.py
  rp_handler.py
  config.py
  model_registry.py
  schemas.py
  utils.py
  adapters/
  tests/
```

## RunPod Serverless Worker

## RunPod Account and API Key

Official pages:

- Sign up: https://console.runpod.io/signup
- API key guide: https://docs.runpod.io/get-started/api-keys
- Serverless endpoint requests: https://docs.runpod.io/serverless/endpoints/operation-reference

Recommended setup flow:

1. Create a RunPod account at `https://console.runpod.io/signup`.
2. Verify your email address.
3. Enable two-factor authentication if possible.
4. Open the RunPod console and go to Billing.
5. Add credits before deploying GPU workers. RunPod uses prepaid credits, and active compute/storage consumes that balance.
6. Go to Settings.
7. Expand API Keys.
8. Select Create API Key.
9. Name it something specific, for example `korean-text-benchmark-serverless`.
10. For quick testing, choose All permissions. For tighter security, choose Restricted and grant access only to the Serverless endpoint you create.
11. Select Create.
12. Click the newly generated key and copy it. RunPod does not store the raw key for later viewing, so save it in a password manager or local secret store.

The RunPod API key and endpoint ID are used by the execution client, not by this Docker worker folder. Put them here:

```text
../raw-text-model-benchmark/.env
```

Never commit `.env` files or API keys to git.

Build:

```bash
cd /mnt/c/Users/choho/preprocess_filter
docker build --platform linux/amd64 \
  -f runpod-korean-text-benchmark/Dockerfile \
  -t korean-text-benchmark-runpod:v1 \
  .
```

Do not build from inside `runpod-korean-text-benchmark`; this Dockerfile is written for the monorepo root build context.

Local GPU smoke test:

```bash
docker run --gpus all --rm \
  -e DEVICE="cuda" \
  -e LOAD_XDAC="false" \
  -e LOAD_QWEN="false" \
  -v "$(pwd)/.cache:/runpod-volume" \
  korean-text-benchmark-runpod \
  python tests/local_test.py
```

RunPod environment variables:

```text
HF_TOKEN=your_huggingface_token
HF_HOME=/runpod-volume/huggingface
MODEL_CACHE_DIR=/runpod-volume/models
DEVICE=cuda
LOAD_XDAC=true
LOAD_QWEN=false
MAX_BATCH_SIZE=16
```

Use a RunPod network volume for `/runpod-volume` when possible. Without it, models download again after cold starts.

After deploying this Docker image as a RunPod Serverless Queue Endpoint, copy the endpoint ID from the endpoint Overview tab.

For GitHub-based RunPod deployment, use:

```text
Repository = DX-Preprocessing-Filter
Branch = main
Dockerfile Path = runpod-korean-text-benchmark/Dockerfile
```

## Request Shape

```json
{
  "input": {
    "texts": ["raw text 1", "raw text 2"],
    "models": ["sentiment_whitepeak", "spam_youtube", "zero_shot_ad"],
    "batch_size": 8,
    "include_raw": true
  }
}
```

`models` can also be `["all"]`. By default, Qwen is disabled and XDAC is controlled by `LOAD_XDAC`.

`batch_size` is request-configurable. The worker clamps it to the range `1..MAX_BATCH_SIZE`, so if `MAX_BATCH_SIZE=16` and a request sends `"batch_size": 64`, the worker uses `16`.

Synchronous RunPod request:

```bash
curl -X POST "https://api.runpod.ai/v2/${ENDPOINT_ID}/runsync" \
  -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "texts": [
        "이 제품은 생각보다 괜찮았습니다.",
        "지금 구매하면 무료 쿠폰을 드립니다."
      ],
      "models": ["sentiment_whitepeak", "spam_youtube", "zero_shot_ad"],
      "batch_size": 8,
      "include_raw": true
    }
  }'
```

Windows PowerShell request:

```powershell
$body = @{
  input = @{
    texts = @(
      "이 제품은 생각보다 괜찮았습니다.",
      "지금 구매하면 무료 쿠폰을 드립니다."
    )
    models = @("sentiment_whitepeak", "spam_youtube", "zero_shot_ad")
    batch_size = 8
    include_raw = $true
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Uri "https://api.runpod.ai/v2/$env:ENDPOINT_ID/runsync" `
  -Method Post `
  -Headers @{ Authorization = "Bearer $env:RUNPOD_API_KEY" } `
  -ContentType "application/json" `
  -Body $body
```

For the first RunPod test, use:

```json
{
  "models": ["sentiment_whitepeak", "spam_youtube", "zero_shot_ad"]
}
```

Then test XDAC alone after Hugging Face gated access is confirmed:

```json
{
  "models": ["xdac"]
}
```

## XDAC Notes

XDAC is not loaded through `transformers.pipeline()`. It is downloaded with `snapshot_download()` and loaded through `XDAC_obs.xdac_encrypted.AIUnifiedEngine`.

Treat XDAC as an AI-written text signal, not an advertisement score. AI-written text can be normal, and human-written text can still be advertising.
