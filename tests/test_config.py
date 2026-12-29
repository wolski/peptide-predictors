from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from peptide_predictors import registry
from peptide_predictors.config import PredictionConfig, Preset, load_config, preset


def test_partial_json_and_schema() -> None:
    cfg = load_config('{"predictors":{"rt":{"model":"chronologer"}}}')
    assert cfg.predictors.enabled() == {"rt": "chronologer"}
    assert not cfg.fragments.top_n
    assert cfg.runtime.batch_size is None
    assert load_config(cfg.model_dump_json()) == cfg
    assert load_config("{}").predictors.enabled() == {
        "rt": "deeplc",
        "ms2": "altimeter",
        "im": "im2deep",
    }
    schema = PredictionConfig.model_json_schema()
    assert not schema["additionalProperties"]
    for task in ["rt", "ms2", "im"]:
        choices = schema["$defs"][task.upper()]["properties"]["model"]["enum"]
        assert choices == [k for k, v in registry.MODELS.items() if task in v["tasks"]]
        for name in choices:
            item = {"predictors": {task: {"model": name}}}
            assert load_config(json.dumps(item)).predictors.enabled() == {task: name}


@pytest.mark.parametrize(
    ("name", "instrument"), [("astral", "Astral"), ("orbitrap", "Lumos"), ("timstof", "timsTOF")]
)
def test_preset(name: Preset, instrument: str) -> None:
    cfg = preset(name)
    assert cfg.instrument.name == instrument
    assert cfg == load_config(cfg.model_dump_json())
    assert cfg.fragments.top_n == 12
    assert cfg.peptides.min_length == 7
    assert cfg.instrument.nce == (35 if name == "timstof" else 30)
    assert cfg.predictors.enabled()["ms2"] == "alphapeptdeep"


@pytest.mark.parametrize(
    "patch",
    [
        {"schema_version": 2},
        {"schema_version": True},
        {"runtime": {"offline": False}},
        {"runtime": {"offline": 1}},
        {"runtime": {"batch_size": "64"}},
        {"runtime": {"threads": 0}},
        {"instrument": {"nce": float("nan")}},
        {"instrument": {"name": "other"}},
        {"output": {"directory": " "}},
        {"peptides": {"min_mass_da": 1000, "max_mass_da": 999}},
        {"precursors": {"charges": [2, 2]}},
        {"precursors": {"charges": []}},
        {"precursors": {"min_mass": 39}},
        {"predictors": {}},
        {"predictors": {"im": {"model": "deeplc"}}},
        {"predictors": {"rt": {"model": "chronologer", "calibration": "rt.parquet"}}},
        {"predictors": {"rt": {"model": "deeplc"}}, "fragments": {"top_n": 9}},
        {"predictors": {"ms2": {"model": "altimeter"}}, "instrument": {"nce": 55}},
        {"predictors": {"ms2": {"model": "unispec"}}, "instrument": {"name": "Astral"}},
        {
            "predictors": {"ms2": {"model": "unispec"}},
            "instrument": {"name": "Velos"},
            "precursors": {"charges": [1]},
        },
        {"predictors": {"ms2": {"model": "prosit-2020-hcd"}}, "peptides": {"max_length": 31}},
        {"predictors": {"ms2": {"model": "ms2pip-hcd2021"}}, "fragments": {"charges": [2]}},
        {"instrument": {"fragmentation": "CID"}},
        {"fragments": {"ion_types": ["a"]}},
        {
            "predictors": {"ms2": {"model": "alphapeptdeep"}},
            "fragments": {"neutral_losses": ["H2O"]},
        },
        {"fragments": {"min_fragments": 5, "top_n": 4}},
        {"fragments": {"min_relative_intensity": 1.1}},
        {"fragments": {"ion_types": ["y", "y"]}},
    ],
)
def test_invalid(patch: Any) -> None:
    with pytest.raises(ValidationError):
        load_config(json.dumps(patch))


def test_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_config('{"fragments":{"top_n":2,"top_n":5}}')
