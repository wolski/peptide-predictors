from pathlib import Path
from typing import Any

from numpy.typing import NDArray

def load_xgb_models(spec: dict[str, Any], path: Path, threads: int) -> Any: ...
def predict_intensities(
    features: NDArray[Any],
    counts: list[int],
    spec: dict[str, Any],
    path: Path,
    *,
    processes: int,
    xgb_models: Any,
) -> list[dict[str, NDArray[Any]]]: ...
