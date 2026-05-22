FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/runpod-volume/huggingface
ENV TRANSFORMERS_CACHE=/runpod-volume/huggingface
ENV MODEL_CACHE_DIR=/runpod-volume/models

# Build context is the monorepo root.
COPY runpod-korean-text-benchmark/requirements.txt .
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    -r requirements.txt

COPY runpod-korean-text-benchmark/ .

CMD ["python", "-u", "rp_handler.py"]
