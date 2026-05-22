import json
from pathlib import Path

from handler import run_inference


if __name__ == "__main__":
    payload = json.loads(Path("tests/test_input.json").read_text(encoding="utf-8"))["input"]
    result = run_inference(payload)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))

