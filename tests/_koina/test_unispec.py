import numpy as np
import pytest

from peptide_predictors._koina.unispec import NCE2eV, UniSpecMath


@pytest.mark.parametrize(
    ("instrument", "charges"),
    [("Lumos", range(1, 9)), ("Elite", range(2, 6)), ("Velos", range(2, 5)), ("QE", range(2, 6))],
)
def test_conversion(instrument: str, charges: range) -> None:
    for charge in charges:
        assert 0 < NCE2eV(30, 300, charge, instrument) < NCE2eV(30, 900, charge, instrument)
    with pytest.raises(RuntimeError, match="Charge"):
        NCE2eV(30, 300, 0, instrument)


def test_energy_units() -> None:
    assert NCE2eV(27, 500, 2, "none") == 27
    assert NCE2eV(30, 500, 2, "QE") == pytest.approx(32.7)
    with pytest.raises(RuntimeError, match="instrument"):
        NCE2eV(20, 500, 1, "invalid")


def test_losses_and_isotopes() -> None:
    m = UniSpecMath()

    def mass(ion: str) -> float:
        return m.calcmass("AMCPK", 2, [(1, 35), (2, 4)], ion)

    assert mass("b3-2H2O") == pytest.approx(mass("b3") - 2 * m.mass["H2O"])
    assert mass("b3-H2O+CO") == pytest.approx(mass("b3") - m.mass["H2O"] + m.mass["CO"])
    assert mass("b3-NH2-CO-CH2SH") < mass("b3")
    assert mass("Int1>2-H2O+i") > mass("Int1>2-H2O")
    assert mass("a3") < mass("b3")
    info = ("AMCPK", [(1, 35), (2, 4)], 2, 30.0, 29.0)
    labels = ["Int1>2", "Int3>2", "y5", "p-H3PO4", "y1-CH3SOH", "b1-CH2SH", "IPA"]
    assert m.filter_fake(info, np.full(7, 100.0), labels).tolist() == [
        True,
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    assert (
        m.filter_fake(("AAAA", [], 2, 30.0, 29.0), np.full(7, 100.0), labels).tolist()[-3:]
        == [False] * 3
    )
    scores = np.ones((1, len(m.dictionary)))
    _, peaks, _ = m.ToSpec(scores, [info], top=3, rm_fake=False)
    assert peaks.tolist() == [[1.0, 1.0, 1.0]]


def test_unmodified_and_unknown_ion() -> None:
    m = UniSpecMath()
    assert not m.calcmass("AAAA", 2, [], "z2")
    with pytest.raises(ValueError, match="invalid literal"):
        m.calcmass("AAAA", 2, [], "TMT")
    assert m.inptsr(("AAAA", [], 2, 30.0, 29.0)) is not None
