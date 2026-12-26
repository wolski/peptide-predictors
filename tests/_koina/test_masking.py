import numpy as np

from peptide_predictors._koina.masking import apply_masking, create_masking


def test_length_charge_and_base_peak() -> None:
    mask = create_masking(np.eye(6)[:3], [2, 4, 30])
    assert np.isfinite(mask).sum(axis=1).tolist() == [2, 12, 174]
    values = np.full(mask.shape, 2.0)
    values[:, 0] = -1
    out = apply_masking(values, mask)
    assert np.all(out[:, 0] > 0)
    assert np.all(np.nanmax(out, axis=1) == 1)
    assert np.isnan(out[0, 1])
