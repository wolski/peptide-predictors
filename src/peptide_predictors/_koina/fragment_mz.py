# Adapted for direct calls from wilhelm-lab/koina
# Commit d17616997e45f6684a41a898c598e85d06130397. Apache 2.0.
# Removed Triton plumbing and pointed data paths to staged local copies.

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pyteomics import proforma

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def assign_fragments_to_array(idx: int, arr: NDArray[Any], frag: NDArray[Any]) -> NDArray[Any]:
    try:
        arr[idx, :, :, : frag.shape[-1]] = frag
        return arr
    except ValueError:
        arr = np.concatenate((arr, np.zeros(shape=arr.shape)), axis=-1)
        arr = assign_fragments_to_array(idx, arr, frag)
    return arr


def get_fragments(
    sequences: Sequence[str], charges: Sequence[int], ion_series: Sequence[str]
) -> NDArray[Any]:
    """Function to calculate all possible fragment mz.

    Args:
        sequences (numpy.array): 1d array of peptide sequences
        charges: Fragment charges. Zero requests the uncharged mass.
        ion_series (numpy.array): 1d array of ion_series to generate i.e. a,b,c,x,y,z

    Returns:
        numpy.array: 4 dimensional array of fragment mz.
        First dimension is equal to the number of sequences.
        Second dimension is the fragment ion series.
        Third dimension is the fragment charge.
        Fourth dimesion is the fragment number.
    """
    arr = np.zeros((len(sequences), len(ion_series), len(charges), 32))
    for idx, seq in enumerate(sequences):
        tmp = proforma.ProForma.parse(seq)
        tmp = np.array([[tmp.fragments(it, c) for c in charges] for it in ion_series])
        arr = assign_fragments_to_array(idx, arr, tmp)
    return arr
