from peptide_predictors._koina import rt


def test_residue_alphabet() -> None:
    assert set("ACDEFGHIKLMNPQRSTVWY") <= rt.amino_acids.keys()
    assert rt.amino_acid_unimod_map["M-35"] != rt.amino_acids["M"]
    assert rt.n_terminal_mod_map[""] != rt.n_terminal_mod_map["1"]
