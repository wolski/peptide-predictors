import numpy as np
import pytest

from peptide_predictors._koina.fragment_mz import get_fragments


def test_growth_keeps_earlier_masses() -> None:
    masses = get_fragments(["AA", "A" * 70], [1, 2], ["b", "y"])
    assert masses.shape == (2, 2, 2, 128)
    assert masses[0, 0, 0, 0] == pytest.approx(72.04439)
    assert masses[0, 1, 0, 0] == pytest.approx(90.05495)
    assert masses[1, 0, 0, 0] == masses[0, 0, 0, 0]
    assert np.count_nonzero(masses[1, 1, 1]) == 69
