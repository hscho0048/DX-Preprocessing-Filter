from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class BenchmarkInput(BaseModel):
    texts: List[Any] = Field(default_factory=list)
    models: List[str] = Field(default_factory=lambda: ["all"])
    batch_size: int = 8
    include_raw: bool = False


class ModelOutput(BaseModel):
    label: Optional[str] = None
    score: Optional[float] = None
    raw: Any = None
    error: Optional[str] = None


class TextResult(BaseModel):
    index: int
    text: Optional[str] = None
    outputs: Dict[str, Any]

