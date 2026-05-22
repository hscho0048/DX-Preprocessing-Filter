import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def load_env_file(path: Path) -> None:
    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def parse_models(value: Any) -> List[str]:
    if value is None:
        return ["sentiment_whitepeak", "spam_youtube", "zero_shot_ad"]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def chunk_list(items: List[Any], chunk_size: int) -> Iterable[List[Any]]:
    chunk_size = max(1, int(chunk_size))
    for start in range(0, len(items), chunk_size):
        yield items[start:start + chunk_size]


def normalize_text(value: Any) -> str:
    import pandas as pd

    return "" if pd.isna(value) else str(value)


def build_runpod_payload(
    texts: List[str],
    models: List[str],
    batch_size: int,
    include_raw: bool,
) -> Dict[str, Any]:
    return {
        "input": {
            "texts": texts,
            "models": models,
            "batch_size": int(batch_size),
            "include_raw": bool(include_raw),
        }
    }


def call_runpod_endpoint(
    endpoint_id: str,
    api_key: str,
    payload: Dict[str, Any],
    mode: str = "runsync",
    timeout_sec: float = 900,
) -> Dict[str, Any]:
    import requests

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    base_url = f"https://api.runpod.ai/v2/{endpoint_id}"
    mode = mode.strip().lower()

    if mode == "runsync":
        response = requests.post(
            f"{base_url}/runsync",
            headers=headers,
            json=payload,
            timeout=timeout_sec,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("output", data)

    if mode != "run":
        raise ValueError("RUNPOD_MODE must be 'runsync' or 'run'")

    response = requests.post(
        f"{base_url}/run",
        headers=headers,
        json=payload,
        timeout=timeout_sec,
    )
    response.raise_for_status()
    data = response.json()
    job_id = data.get("id")
    if not job_id:
        return data.get("output", data)

    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        poll = requests.get(
            f"{base_url}/status/{job_id}",
            headers=headers,
            timeout=timeout_sec,
        )
        poll.raise_for_status()
        status_data = poll.json()
        status = str(status_data.get("status", "")).upper()
        if status == "COMPLETED":
            return status_data.get("output", status_data)
        if status in {"FAILED", "CANCELLED", "TIMED_OUT"}:
            raise RuntimeError(f"RunPod job failed: {json.dumps(status_data, ensure_ascii=False)}")
        time.sleep(2)

    raise TimeoutError(f"RunPod job did not finish within {timeout_sec} seconds: {job_id}")


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    return str(value)


def csv_value(value: Any) -> Any:
    value = to_jsonable(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def flatten_result_rows(
    result: Dict[str, Any],
    original_rows: List[Dict[str, Any]],
    global_start_index: int,
) -> List[Dict[str, Any]]:
    flat_rows = []

    for row in result.get("results", []):
        local_index = int(row.get("index", len(flat_rows)))
        global_index = global_start_index + local_index
        flat = dict(original_rows[global_index]) if global_index < len(original_rows) else {}
        flat["benchmark_index"] = global_index
        if row.get("text") is not None:
            flat["benchmark_text"] = row.get("text")

        for model_name, model_output in row.get("outputs", {}).items():
            if isinstance(model_output, dict):
                for key, value in model_output.items():
                    flat[f"{model_name}_{key}"] = csv_value(value)
            else:
                flat[f"{model_name}_raw_text_result"] = str(model_output)

        flat_rows.append(flat)

    return flat_rows


def save_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(to_jsonable(value), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
