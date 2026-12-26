from collections import defaultdict

import numpy as np

from peptide_predictors._koina.altimeter import FragmentFilter


def test_ion_series_limits() -> None:
    ions = FragmentFilter()
    mz = np.zeros(ions.dicsz)
    seq = "ACMPK"
    mods = defaultdict(int, {1: 4, 2: 35})
    off = ions.filter(seq, mods, 3, mz, False, False, False, False, 1, [""], 0, 1000)
    assert off.all()
    outside = ions.filter(seq, mods, 3, mz, True, True, True, True, 1, ["", "H2O"], 2000, 3000)
    assert outside.all()
    keep = ~ions.filter(seq, mods, 3, mz, True, True, False, True, 2, ["", "H2O"], 0, 1000)
    assert keep.any()
    assert all(s.startswith(("b", "y")) for s in ions.ion_names[keep])
    assert "b1" not in ions.ion_names[keep]
