# Adapted for direct calls from wilhelm-lab/koina
# Commit d17616997e45f6684a41a898c598e85d06130397. Apache 2.0.
# Removed Triton plumbing and pointed data paths to staged local copies.


from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def gen_annotation() -> NDArray[Any]:
    return np.array(
        [
            f"{ion}{pos}+{charge}"
            for pos in range(1, 30)
            for ion in ("y", "b")
            for charge in (1, 2, 3)
        ],
        dtype=object,
    )
