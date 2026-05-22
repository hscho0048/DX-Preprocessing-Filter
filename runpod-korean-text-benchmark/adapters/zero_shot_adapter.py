from typing import Any, List, Optional

import torch
from transformers import pipeline


class ZeroShotAdapter:
    def __init__(
        self,
        model_id: str,
        labels: List[str],
        device: str = "cuda",
        hf_token: Optional[str] = None,
    ):
        self.model_id = model_id
        self.labels = labels
        self.device = device
        self.hf_token = hf_token
        self.pipe = None

    def load(self) -> None:
        device_index = 0 if self.device.startswith("cuda") and torch.cuda.is_available() else -1
        kwargs = {}
        if self.hf_token:
            kwargs["token"] = self.hf_token

        self.pipe = pipeline(
            "zero-shot-classification",
            model=self.model_id,
            tokenizer=self.model_id,
            device=device_index,
            trust_remote_code=True,
            **kwargs,
        )

    def predict(self, texts: List[str], batch_size: int = 8) -> List[Any]:
        if self.pipe is None:
            self.load()

        results = []
        for text in texts:
            results.append(
                self.pipe(
                    text,
                    candidate_labels=self.labels,
                    multi_label=True,
                )
            )
        return results

