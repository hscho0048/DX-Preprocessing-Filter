import os
import sys
from typing import Any, List, Optional

from huggingface_hub import snapshot_download


class XDACAdapter:
    def __init__(
        self,
        repo_id: str = "keepsteady/XDAC_obs",
        local_dir: str = "/runpod-volume/models/XDAC_obs",
        device: str = "cuda",
        xai_enabled: bool = False,
        hf_token: Optional[str] = None,
    ):
        self.repo_id = repo_id
        self.local_dir = local_dir
        self.device = device
        self.xai_enabled = xai_enabled
        self.hf_token = hf_token
        self.engine = None

    def load(self) -> None:
        snapshot_download(
            repo_id=self.repo_id,
            local_dir=self.local_dir,
            local_dir_use_symlinks=False,
            token=self.hf_token,
        )

        parent_dir = os.path.dirname(self.local_dir)
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)

        from XDAC_obs.xdac_encrypted import AIUnifiedEngine, get_xdac_path

        xdac_root_path = get_xdac_path()
        self.engine = AIUnifiedEngine(
            detection_model_path=os.path.join(xdac_root_path, "XDAC-D"),
            attribution_model_path=os.path.join(xdac_root_path, "XDAC-A"),
            device=self.device,
            xai_enabled=self.xai_enabled,
        )

    def predict(self, texts: List[str], batch_size: int = 8) -> List[Any]:
        if self.engine is None:
            self.load()
        return self.engine.predict(texts, batch_size=batch_size)

