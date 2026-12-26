from typing import Any

from numpy.typing import NDArray

def ms2pip_compute_features(sequences: list[str]) -> list[NDArray[Any]]: ...
def ms2pip_compute_theoretical_mz(
    sequences: list[str], ions: list[str], mode: str, mass: str
) -> list[dict[str, NDArray[Any]]]: ...
