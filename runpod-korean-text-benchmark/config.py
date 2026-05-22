import os


def _env_bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() == "true"


HF_TOKEN = os.getenv("HF_TOKEN")
HF_HOME = os.getenv("HF_HOME", "/runpod-volume/huggingface")
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "/runpod-volume/models")
DEVICE = os.getenv("DEVICE", "cuda")
LOAD_XDAC = _env_bool("LOAD_XDAC", "true")
LOAD_QWEN = _env_bool("LOAD_QWEN", "false")
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "16"))

