import traceback

import runpod

from handler import run_inference


def handler(event):
    try:
        payload = event.get("input", {})
        return run_inference(payload)
    except Exception as error:
        return {
            "status": "error",
            "message": str(error),
            "error_type": type(error).__name__,
            "details": {},
            "traceback": traceback.format_exc(),
        }


runpod.serverless.start({"handler": handler})

