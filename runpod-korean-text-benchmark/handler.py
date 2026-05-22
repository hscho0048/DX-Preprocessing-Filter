import os
import traceback
from typing import Any, Dict, List

from adapters.hf_pipeline_adapter import HFPipelineAdapter
from adapters.xdac_adapter import XDACAdapter
from adapters.zero_shot_adapter import ZeroShotAdapter
from config import DEVICE, HF_TOKEN, LOAD_QWEN, LOAD_XDAC, MAX_BATCH_SIZE, MODEL_CACHE_DIR
from model_registry import MODEL_REGISTRY
from utils import (
    clamp_batch_size,
    model_error_payload,
    normalize_hf_output,
    normalize_texts,
    normalize_xdac_output,
    normalize_zero_shot_output,
    resolve_requested_models,
)


class BenchmarkEngine:
    def __init__(self):
        self.adapters: Dict[str, Any] = {}

    def resolve_models(self, requested: List[str]) -> List[str]:
        return resolve_requested_models(
            requested,
            registry=MODEL_REGISTRY,
            load_xdac=LOAD_XDAC,
            load_qwen=LOAD_QWEN,
        )

    def get_adapter(self, model_name: str):
        if model_name in self.adapters:
            return self.adapters[model_name]

        cfg = MODEL_REGISTRY[model_name]
        model_type = cfg["type"]

        if model_type == "hf_pipeline":
            adapter = HFPipelineAdapter(
                model_id=cfg["model_id"],
                task=cfg.get("task", "text-classification"),
                device=DEVICE,
                hf_token=HF_TOKEN,
            )
        elif model_type == "hf_zero_shot":
            adapter = ZeroShotAdapter(
                model_id=cfg["model_id"],
                labels=cfg["labels"],
                device=DEVICE,
                hf_token=HF_TOKEN,
            )
        elif model_type == "xdac_custom":
            adapter = XDACAdapter(
                repo_id=cfg["repo_id"],
                local_dir=os.path.join(MODEL_CACHE_DIR, "XDAC_obs"),
                device=DEVICE,
                xai_enabled=False,
                hf_token=HF_TOKEN,
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        adapter.load()
        self.adapters[model_name] = adapter
        return adapter

    def predict(
        self,
        texts: List[Any],
        model_names: List[str],
        batch_size: int = 8,
        include_raw: bool = False,
    ) -> Dict[str, Any]:
        normalized_texts = normalize_texts(texts)
        selected_models = self.resolve_models(model_names)
        safe_batch_size = clamp_batch_size(batch_size, MAX_BATCH_SIZE)

        result_rows = [
            {
                "index": index,
                "text": text if include_raw else None,
                "outputs": {},
            }
            for index, text in enumerate(normalized_texts)
        ]

        for model_name in selected_models:
            try:
                adapter = self.get_adapter(model_name)
                model_outputs = adapter.predict(normalized_texts, batch_size=safe_batch_size)

                for index, output in enumerate(model_outputs):
                    result_rows[index]["outputs"][model_name] = self.normalize_output(
                        model_name,
                        output,
                    )

            except Exception as error:
                error_payload = model_error_payload(error, traceback.format_exc())
                for row in result_rows:
                    row["outputs"][model_name] = error_payload

        return {
            "status": "success",
            "count": len(normalized_texts),
            "models_used": selected_models,
            "results": result_rows,
        }

    def normalize_output(self, model_name: str, output: Any) -> Dict[str, Any]:
        model_type = MODEL_REGISTRY[model_name]["type"]

        if model_type == "hf_zero_shot":
            return normalize_zero_shot_output(output)
        if model_type == "xdac_custom":
            return normalize_xdac_output(output)
        return normalize_hf_output(output)


ENGINE = BenchmarkEngine()


def _extract_texts(payload: Dict[str, Any]) -> List[Any]:
    if "texts" in payload:
        texts = payload["texts"]
        if isinstance(texts, str):
            return [texts]
        if isinstance(texts, list):
            return texts
        raise ValueError("input.texts must be a string or a list")

    if "text" in payload:
        return [payload["text"]]

    raise ValueError("input.texts must be provided")


def _extract_models(payload: Dict[str, Any]) -> List[str]:
    models = payload.get("models", ["all"])
    if isinstance(models, str):
        return [models]
    if isinstance(models, list):
        return [str(model) for model in models]
    raise ValueError("input.models must be a string or a list of strings")


def run_inference(payload: Dict[str, Any]) -> Dict[str, Any]:
    texts = _extract_texts(payload)
    if len(texts) == 0:
        raise ValueError("input.texts must be a non-empty list")

    return ENGINE.predict(
        texts=texts,
        model_names=_extract_models(payload),
        batch_size=payload.get("batch_size", 8),
        include_raw=bool(payload.get("include_raw", False)),
    )

