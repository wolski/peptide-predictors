# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""Energy response contracts using numeric fixtures and stub adapters only."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from peptide_predictors import _adapter, evaluate_intensity, workflow
from peptide_predictors.config import DEFAULT_GRID, CollisionEnergy, Fragments, PredictionConfig
from peptide_predictors.energy import EnergyPredictor, SplineFit, align, fitter
from peptide_predictors.pioneer import Pioneer
from peptide_predictors.registry import MODELS

if TYPE_CHECKING:
    from collections.abc import Callable

    from peptide_predictors.core import Peptide


@pytest.mark.parametrize(
    "cfg",
    [
        {"mode": "spline", "grid": [20, 20, 30, 40]},
        {"mode": "spline", "grid": [20, 30, 25, 40]},
        {"mode": "spline", "grid": [20, 30, 40]},
        {"mode": "spline", "nce": 30},
        {"mode": "fixed", "reference_nce": 30},
        {"mode": "spline", "reference_nce": 43},
    ],
)
def test_invalid_energy(cfg: Any) -> None:
    with pytest.raises(ValueError, match="validation error"):
        PredictionConfig.model_validate({"collision_energy": cfg})


def test_energy_domain_and_selection() -> None:
    with pytest.raises(ValueError, match="requires an ms2"):
        PredictionConfig.model_validate(
            {"predictors": {"rt": {"model": "deeplc"}}, "collision_energy": {"mode": "spline"}}
        )
    with pytest.raises(ValueError, match="outside the range"):
        PredictionConfig.model_validate(
            {
                "predictors": {"ms2": {"model": "altimeter"}},
                "collision_energy": {"mode": "spline", "grid": [5, 20, 35, 40]},
            }
        )
    config = PredictionConfig.model_validate(
        {
            "predictors": {"ms2": {"model": "alphapeptdeep"}},
            "collision_energy": {"mode": "spline", "reference_nce": 28, "grid": [22, 25, 30, 40]},
        }
    )
    assert config.instrument.nce == 28
    with pytest.raises(ValueError, match="cover"):
        Pioneer().configure(config)
    assert (
        PredictionConfig.model_validate(
            {"collision_energy": {"mode": "fixed", "nce": 27}}
        ).instrument.nce
        == 27
    )
    assert len([name for name, v in MODELS.items() if "ms2" in v["tasks"]]) == 13
    for name, spec in MODELS.items():
        if "ms2" not in spec["tasks"]:
            continue
        active = EnergyPredictor(_adapter("ms2", name), CollisionEnergy(mode="spline"))
        assert active.info["kind"] == {"ms2pip-hcd2021": "fixed", "altimeter": "native"}.get(
            name, "fitted"
        )
        assert (
            EnergyPredictor(
                _adapter("ms2", name), CollisionEnergy(mode="fixed"), pioneer=True
            ).info["kind"]
            == "fixed"
        )
        raw = _adapter("splines", name)
        assert raw.name == name
        if "library_sampling" in spec:
            candidate = spec["library_sampling"]["four_point_candidate"]
            assert active.info["grid"] == raw.info["grid"] == candidate
            assert len(active.settings.energies) == 4
            eight = list(range(20, 42, 3))
            assert list(_adapter("splines", name, grid=eight).strategy.fit.grid) == eight


@pytest.mark.parametrize("grid", [DEFAULT_GRID, tuple(float(e) for e in range(20, 42, 3))])
def test_nonnegative_least_squares(grid: tuple[float, ...]) -> None:
    fit = fitter(grid)
    assert fit is fitter(grid)
    np.testing.assert_array_equal(
        fit.knots, np.load(Path(__file__).with_name("reference.npz"))["alt_knots"]
    )
    expected = np.array([[0.5, 0.1, 0.6, 0.4], [0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(fit.fit(expected @ fit.design.T), expected, atol=1e-6)
    # First-order optimality on active and inactive columns of the constrained fit.
    y = np.random.default_rng(24).random((120, len(grid)))
    coef = fit.fit(y)
    gradient = (coef @ fit.design.T - y) @ fit.design
    assert coef.min() == 0
    assert gradient.min() > -1e-6
    assert np.max(np.abs(coef * gradient)) < 1e-6
    with pytest.raises(ValueError, match="finite nonnegative"):
        fit.fit([[1.0, np.nan] * (len(grid) // 2)])
    with pytest.raises(ValueError, match="independent"):
        SplineFit((20.0, 20.000001, 20.000002, 40.0))


def test_explicit_python_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    import peptide_predictors as pp

    run = Mock(return_value=pa.table({}))
    monkeypatch.setattr(pp, "run", run)
    eight = list(range(20, 42, 3))
    pp.predict_splines(pa.table({}), model="unispec", grid=eight)
    assert run.call_args.args[1].info["grid"] == eight
    with pytest.raises(ValueError, match="fitted MS2"):
        pp.predict_splines(pa.table({}), model="altimeter", grid=eight)


def test_raw_and_pioneer_defaults() -> None:
    model = _adapter("ms2", "altimeter")
    assert EnergyPredictor(model, CollisionEnergy(), pioneer=True).info["kind"] == "native"
    raw = _adapter("splines", "prosit-2020-hcd")
    row = {"charge": 2}
    raw.validate(workflow.core.Peptide.parse("AAAA"), row)
    assert row["nce"] == 30
    knots = pa.array([[6.0, 13.0, 22.0, 25.0, 33.0, 39.0, 48.0, 55.0]])
    with pytest.raises(ValueError, match="shared knots"):
        evaluate_intensity(
            pa.Table.from_pydict({"knots": knots, "coefficients": [[1.0, 0.0, 0.0, 1.0]]}), 56
        )


def test_identity_alignment() -> None:
    a = pa.Table.from_pydict({"id": [4, 4], "annotation": ["b1", "y1"], "mz": [11.0, 33.0]})
    assert align(a, a.take([1, 0])).equals(a)
    for b in [a.slice(1), a.take([0, 0]), a.set_column(2, "mz", pa.array([11.0, 44.0]))]:
        with pytest.raises(ValueError, match="changed across energies"):
            align(a, b)
    fixed = a.append_column("intensity", pa.array([1.0, 0.0]))
    for e in (21, 30, 40):
        np.testing.assert_array_equal(evaluate_intensity(fixed, e), [1.0, 0.0])


def test_area_and_reference_are_distinct() -> None:
    a = pa.Table.from_pydict(
        {
            "id": [1, 1],
            "mz": [100.0, 200.0],
            "annotation": ["b1", "y1"],
            "intensity": pa.array([1.0, 0.1], type=pa.float32()),
            "energy_score": pa.array([0.2, 0.7], type=pa.float32()),
        }
    )
    chosen = workflow.select_fragments(a, Fragments(top_n=1, normalization="base_peak"))
    assert chosen["annotation"][0].as_py() == "y1"
    assert chosen["intensity"][0].as_py() == pytest.approx(0.1)


def test_workflow_fits_once_and_reorders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[float] = []
    fit = fitter(DEFAULT_GRID)
    coefficients = np.array([[0.1, 0.6, 0.9, 0.5], [0.9, 0.8, 0.6, 0.3]])
    adapter = _adapter("ms2", "alphapeptdeep")

    def batch(
        infer: Callable[..., Any], peptides: list[Peptide], rows: list[dict[str, Any]], ids: Any
    ) -> pa.Table:
        e = rows[0]["nce"]
        calls.append(e)
        i = DEFAULT_GRID.index(e)
        n = len(rows)
        result = pa.Table.from_pydict(
            {
                "id": ids.take(np.repeat(np.arange(n), 2)),
                "annotation": ["y1", "b1"] * n,
                "mz": [10.0, 13.0] * n,
                "nce": [e] * n * 2,
                "intensity": np.tile(coefficients @ fit.design[i], n).astype(np.float32),
            }
        )
        return result.take(np.arange(2 * n)[::-1]) if i % 2 else result

    adapter.open = Mock(return_value=nullcontext())
    adapter.predict = batch
    monkeypatch.setattr(workflow, "_adapter", Mock(return_value=adapter))
    monkeypatch.setattr(workflow, "verify", Mock(return_value=(tmp_path, {})))
    source = tmp_path / "input.parquet"
    pq.write_table(
        pa.Table.from_pydict(
            {
                "id": [3, 5],
                "charge": [2, 2],
                "peptidoform": ["PEPTIDE", "AAAA"],
                "nce": [30.0, 27.0],
            }
        ),
        source,
    )
    cfg = PredictionConfig.model_validate(
        {
            "collision_energy": {"mode": "spline"},
            "predictors": {"ms2": {"model": adapter.name}},
            "fragments": {"top_n": 2},
            "output": {"directory": str(tmp_path / "out")},
        }
    )
    report = workflow.predict(source, cfg)
    assert calls == list(DEFAULT_GRID)
    table = pq.read_table(tmp_path / "out" / "ms2.parquet")
    assert table["id"].to_pylist() == [3, 3, 5, 5]
    assert table["nce"].to_pylist() == [30, 30, 27, 27]
    assert "energy_score" in table.column_names
    assert json.loads(table.schema.metadata[b"collision_energy"]) == report["collision_energy"]
    for i in range(len(table)):
        row = table.slice(i, 1)
        np.testing.assert_allclose(
            evaluate_intensity(row, row["nce"][0].as_py()),
            np.asarray(row["intensity"]),
            atol=1.0e-6,
        )
    with pytest.raises(ValueError, match="outside fitted range"):
        evaluate_intensity(table, 42)
    assert evaluate_intensity(table.slice(0, 0), 30).size == 0
    with pytest.raises(ValueError, match="reference NCE"):
        EnergyPredictor(adapter, cfg.collision_energy).validate(
            workflow.core.Peptide.parse("AAAA"), {"nce": 45, "charge": 2, "instrument": "Lumos"}
        )
