from peptide_predictors._koina.ions import gen_annotation


def test_prosit_channel_order() -> None:
    labels = gen_annotation().tolist()
    assert len(set(labels)) == 174
    assert labels[:6] == ["y1+1", "y1+2", "y1+3", "b1+1", "b1+2", "b1+3"]
    assert labels[-1] == "b29+3"
