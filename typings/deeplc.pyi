from typing import Any

from numpy.typing import NDArray

_model_ops: Any

def predict(
    sequences: Any, *, model: Any = ..., predict_kwargs: dict[str, str]
) -> NDArray[Any]: ...
def calibrate(reference: Any, *, model: Any, predict_kwargs: dict[str, str]) -> Any: ...
def predict_and_calibrate(
    sequences: Any,
    *,
    psm_list_reference: Any,
    model: Any = ...,
    calibration: Any = ...,
    predict_kwargs: dict[str, str],
) -> NDArray[Any]: ...
