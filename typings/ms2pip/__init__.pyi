from pathlib import Path
from typing import Any

def predict_batch(psms: Any, *, model: str, model_dir: Path, processes: int) -> list[Any]: ...
