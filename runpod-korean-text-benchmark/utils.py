import json
from typing import Any, Dict, Iterable, List, Mapping, Optional


def normalize_texts(texts: Iterable[Any]) -> List[str]:
    return ["" if text is None else str(text) for text in texts]


def clamp_batch_size(batch_size: Any, max_batch_size: int) -> int:
    try:
        value = int(batch_size)
    except (TypeError, ValueError):
        value = 1
    return min(max(1, value), int(max_batch_size))


def resolve_requested_models(
    requested: Optional[List[str]],
    registry: Mapping[str, Dict[str, Any]],
    load_xdac: bool,
    load_qwen: bool,
) -> List[str]:
    requested = requested or ["all"]

    if "all" in requested:
        names = []
        for name, cfg in registry.items():
            if not cfg.get("enabled_by_default", False):
                continue
            if name == "xdac" and not load_xdac:
                continue
            if name == "sentiment_qwen3" and not load_qwen:
                continue
            names.append(name)
        return names

    unknown = [name for name in requested if name not in registry]
    if unknown:
        raise ValueError(f"Unknown model name(s): {', '.join(unknown)}")

    selected = []
    for name in requested:
        if name not in selected:
            selected.append(name)
    return selected


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        try:
            return to_jsonable(value.tolist())
        except Exception:
            pass
    return str(value)


def normalize_hf_output(output: Any) -> Dict[str, Any]:
    output = to_jsonable(output)

    if isinstance(output, list) and output:
        first = output[0]
        if isinstance(first, dict):
            return {
                "label": first.get("label"),
                "score": first.get("score"),
                "raw": output,
            }

    if isinstance(output, dict):
        return {
            "label": output.get("label"),
            "score": output.get("score"),
            "raw": output,
        }

    return {"raw_text_result": str(output)}


def normalize_zero_shot_output(output: Any) -> Dict[str, Any]:
    output = to_jsonable(output)
    if not isinstance(output, dict):
        return {"top_label": None, "top_score": None, "labels": [], "scores": [], "raw": output}

    labels = output.get("labels", [])
    scores = output.get("scores", [])
    return {
        "top_label": labels[0] if labels else None,
        "top_score": scores[0] if scores else None,
        "labels": labels,
        "scores": scores,
        "raw": output,
    }


def normalize_xdac_output(output: Any) -> Dict[str, Any]:
    jsonable = to_jsonable(output)

    if isinstance(jsonable, dict):
        return {
            "ai_generated_score": jsonable.get(
                "ai_generated_score",
                jsonable.get("detection_score", jsonable.get("score")),
            ),
            "detection_label": jsonable.get(
                "detection_label",
                jsonable.get("label", jsonable.get("prediction")),
            ),
            "attribution_top_k": jsonable.get("attribution_top_k", jsonable.get("attribution", [])),
            "raw": jsonable,
        }

    return {
        "ai_generated_score": None,
        "detection_label": None,
        "attribution_top_k": [],
        "raw_text_result": str(jsonable),
    }


def model_error_payload(error: Exception, traceback_text: str) -> Dict[str, Any]:
    return {
        "error": str(error),
        "error_type": type(error).__name__,
        "traceback": traceback_text,
    }


def _csv_value(value: Any) -> Any:
    value = to_jsonable(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def flatten_results_for_csv(
    benchmark_result: Dict[str, Any],
    original_rows: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    flat_rows = []
    original_rows = original_rows or []

    for row in benchmark_result.get("results", []):
        index = int(row.get("index", len(flat_rows)))
        flat = dict(original_rows[index]) if index < len(original_rows) else {}
        flat["benchmark_index"] = index
        if row.get("text") is not None:
            flat["benchmark_text"] = row.get("text")

        outputs = row.get("outputs", {})
        for model_name, model_output in outputs.items():
            if isinstance(model_output, dict):
                for key, value in model_output.items():
                    flat[f"{model_name}_{key}"] = _csv_value(value)
            else:
                flat[f"{model_name}_raw_text_result"] = str(model_output)

        flat_rows.append(flat)

    return flat_rows

