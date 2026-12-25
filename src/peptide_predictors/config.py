"""Versioned settings shared by the Python API, CLI and standalone editor."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from .alpha import INSTRUMENTS
from .registry import MODELS
from .torch_models import UniSpec

Preset = Literal["orbitrap", "astral", "timstof"]
PathText = Annotated[str, Field(min_length=1, pattern=r"\S")]
Charges = Annotated[list[PositiveInt], Field(min_length=1, json_schema_extra={"uniqueItems": True})]
Mass = Annotated[float, Field(gt=0)]


def _duplicates(values: list[Any]) -> bool:
    return len(values) != len(set(values))


class Settings(BaseModel):
    """Reject typos, type coercion and nonfinite numbers at every level."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        """Check inclusive intervals and selections."""
        for field, value in self.model_dump().items():
            if field.startswith("min_") and value is not None:
                upper = field.replace("min_", "max_", 1)
                limit = getattr(self, upper, None)
                if limit is not None and value > limit:
                    raise ValueError(f"{field} cannot exceed {upper}")
            if isinstance(value, list) and _duplicates(cast(list[Any], value)):
                raise ValueError(f"duplicate entries in {field}")
        return self


class Peptides(Settings):
    """Selection on modified peptide sequences."""

    min_length: PositiveInt | None = Field(default=None, description="Minimum residue count.")
    max_length: PositiveInt | None = Field(default=None, description="Maximum residue count.")
    min_mass_da: Mass | None = Field(
        default=None,
        description="Minimum neutral monoisotopic mass in Da, including modifications.",
    )
    max_mass_da: Mass | None = Field(
        default=None,
        description="Maximum neutral monoisotopic mass in Da, including modifications.",
    )


class Window(Settings):
    """Optional inclusive m/z window."""

    min_mz: Mass | None = Field(default=None, description="Inclusive lower m/z limit.")
    max_mz: Mass | None = Field(default=None, description="Inclusive upper m/z limit.")
    charges: Charges | None = Field(default=None, description="Allowed positive charge states.")


class Instrument(Settings):
    """Defaults for missing input columns. Per-row values take precedence."""

    name: str = Field(
        default="Lumos",
        json_schema_extra={"enum": list(INSTRUMENTS)},
        description="Instrument used by conditioned models.",
    )
    fragmentation: Literal["HCD", "CID"] = "HCD"
    nce: float = Field(
        default=30.0,
        gt=0,
        lt=100,
        description="Normalized collision energy in percent. Ignored for fixed-energy models.",
    )

    @field_validator("name")
    @classmethod
    def known_instrument(cls, name: str) -> str:
        """Validate against the names used by the local adapters."""
        if name not in INSTRUMENTS:
            raise ValueError(f"unknown instrument {name}")
        return name


def _choices(task: str) -> dict[str, Any]:
    return {"enum": [k for k, v in MODELS.items() if task in v["tasks"]]}


DEFAULT_GRID = (20.0, 23.0, 26.0, 29.0, 32.0, 35.0, 38.0, 41.0)


class CollisionEnergy(Settings):
    """Fixed by default, except for native Altimeter in Pioneer."""

    mode: Literal["auto", "fixed", "spline"] = "auto"
    grid: list[Annotated[float, Field(gt=0, lt=100)]] | None = Field(
        default=None, min_length=4, json_schema_extra={"uniqueItems": True}
    )
    ranking: Literal["area", "reference"] = "area"
    nce: float | None = Field(default=None, gt=0, lt=100)
    reference_nce: float | None = Field(default=None, gt=0, lt=100)

    @property
    def energies(self) -> tuple[float, ...]:
        return tuple(self.grid or DEFAULT_GRID)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.mode != "spline" and (self.grid is not None or self.reference_nce is not None):
            raise ValueError("grid and reference_nce require spline mode")
        if self.nce is not None and self.mode != "fixed":
            raise ValueError("collision_energy.nce requires fixed mode")
        if self.grid and self.grid != sorted(self.grid):
            raise ValueError("energy grid must be strictly increasing")
        return self


class RT(Settings):
    """Retention prediction in native units or calibrated minutes."""

    model: str = Field(json_schema_extra=_choices("rt"))
    calibration: PathText | None = Field(
        default=None, description="DeepLC reference Parquet with peptidoform and rt_minutes."
    )


class MS2(Settings):
    """Annotated fragment spectra."""

    model: str = Field(json_schema_extra=_choices("ms2"))


class IM(Settings):
    """Collision cross section and inverse mobility."""

    model: str = Field(json_schema_extra=_choices("im"))


class Predictors(Settings):
    """When provided, only named tasks are enabled."""

    rt: RT | None = None
    ms2: MS2 | None = None
    im: IM | None = None

    def enabled(self) -> dict[str, str]:
        """Return task and model pairs in execution order."""
        return {
            key: value.model
            for key, value in (("rt", self.rt), ("ms2", self.ms2), ("im", self.im))
            if value is not None
        }


class Fragments(Window):
    """Select fragments within each precursor before ranking."""

    ion_types: list[Literal["a", "b", "y", "p", "I", "Int"]] | None = Field(
        default=None,
        min_length=1,
        json_schema_extra={"uniqueItems": True},
        description="Allowed series, precursor, immonium or internal ions.",
    )
    neutral_losses: list[Literal["H2O", "NH3"]] | None = Field(
        default=None,
        json_schema_extra={"uniqueItems": True},
        description="Allowed losses in addition to intact ions. An empty list keeps intact ions only.",
    )
    min_relative_intensity: float | None = Field(
        default=None, ge=0, le=1, description="Fraction of the strongest eligible peak."
    )
    min_fragments: PositiveInt | None = Field(
        default=None, description="Drop precursors below this count from all tasks."
    )
    top_n: PositiveInt | None = Field(
        default=None, description="Keep the strongest eligible peaks per precursor."
    )
    normalization: Literal["native", "base_peak"] = "native"


class Runtime(Settings):
    """Offline execution on the local CPU."""

    device: Literal["cpu"] = "cpu"
    offline: Literal[True] = True
    batch_size: PositiveInt = 128
    threads: PositiveInt | None = Field(
        default=None,
        description="Leave blank for measured per-model defaults. All requests use at most half the available cores, with a minimum of one.",
    )
    sort_by_length: Literal["auto", "always", "never"] = "auto"

    @field_validator("offline", mode="before")
    @classmethod
    def require_offline(cls, value: object) -> object:
        """Require a JSON boolean, including for literal fields."""
        if value is not True:
            raise ValueError("offline must be true")
        return value


class Output(Settings):
    """A new directory for each run."""

    directory: PathText = "results"
    format: Literal["parquet"] = "parquet"


def capabilities(name: str, task: str, instrument: str) -> dict[str, Any]:
    """Summarize constraints for validation and the editor without importing ML runtimes."""
    spec = MODELS.get(name)
    if not spec or task not in spec["tasks"]:
        raise ValueError(f"unknown model {name!r} for {task}")
    length = 30
    if name in {"deeplc", "im2deep", "alphapeptdeep"}:
        length = 60
    elif name in {"chronologer", "prosit-2026-metamorpheus"}:
        length = 50
    elif name in {"unispec", "altimeter"}:
        length = 40
    elif name == "ms2pip-hcd2021":
        length = 100
    limits: dict[str, Any] = {"length": [4 if name == "ms2pip-hcd2021" else 2, length]}
    if task == "rt":
        return limits
    limits["charges"] = list(range(1, 7))
    if task == "im":
        return limits
    limits.update(ions=["b", "y"], max_z=3, losses=[], methods=["HCD"], nce=[0, 100])
    if name == "unispec":
        limits.update(
            instruments=[k for k in INSTRUMENTS if k.upper() in UniSpec.allowed],
            charges=list(UniSpec.allowed.get(instrument.upper(), ())),
            ions=["a", "b", "y", "p", "I", "Int"],
            max_z=5,
            losses=["H2O", "NH3"],
        )
    elif name == "altimeter":
        limits.update(
            charges=list(range(1, 8)),
            nce=[6, 55],
            ions=["b", "y", "p", "I"],
            max_z=7,
            losses=["H2O", "NH3"],
        )
    elif name == "ms2pip-hcd2021":
        limits.update(max_z=1, nce=None)
    elif name == "alphapeptdeep":
        limits.update(max_z=2, instruments=list(INSTRUMENTS))
    elif spec.get("adapter") == "prosit-ptm" or name == "prosit-2026-metamorpheus":
        limits["methods"] = ["HCD", "CID"]
        if spec.get("encoder") == "lactylation":
            limits["instruments"] = ["Lumos", "Astral", "Eclipse"]
    return limits


def _defaults() -> Predictors:
    return Predictors(rt=RT(model="deeplc"), ms2=MS2(model="alphapeptdeep"), im=IM(model="im2deep"))


class LibraryOptions(Settings):
    """Settings used by FASTA library builds only."""

    prepare_for: list[Literal["diann", "mumdia", "pioneer"]] = Field(
        default=[], json_schema_extra={"uniqueItems": True}
    )
    fast: bool = False


class PredictionConfig(Settings):
    """Offline peptide prediction from a precursor table. Omitted filters are disabled."""

    library: LibraryOptions = Field(default_factory=LibraryOptions)

    schema_version: Literal[1] = 1
    peptides: Peptides = Field(default_factory=Peptides)
    precursors: Window = Field(default_factory=Window)
    instrument: Instrument = Field(default_factory=Instrument)
    collision_energy: CollisionEnergy = Field(default_factory=CollisionEnergy)
    predictors: Predictors = Field(
        default_factory=_defaults, json_schema_extra={"default": _defaults().model_dump()}
    )
    fragments: Fragments = Field(default_factory=Fragments)
    runtime: Runtime = Field(default_factory=Runtime)
    output: Output = Field(default_factory=Output)

    @field_validator("schema_version", mode="before")
    @classmethod
    def check_version(cls, value: object) -> object:
        """Disallow booleans and floating point version numbers."""
        if type(value) is not int:
            raise ValueError("schema_version must be an integer")
        return value

    @model_validator(mode="after")
    def compatible(self) -> Self:
        """Reject incompatible requests before opening files."""
        tasks = self.predictors.enabled()
        if not tasks:
            raise ValueError("enable at least one predictor")
        if self.predictors.rt and self.predictors.rt.calibration and tasks["rt"] != "deeplc":
            raise ValueError("calibration requires deeplc")
        if "ms2" not in tasks and self.fragments != Fragments():
            raise ValueError("fragment settings require an ms2 model")
        energy = self.collision_energy
        if "ms2" not in tasks and energy != CollisionEnergy():
            raise ValueError("collision energy requires an ms2 model")
        self.instrument.nce = energy.nce or energy.reference_nce or self.instrument.nce
        for task, model in tasks.items():
            limits = capabilities(model, task, self.instrument.name)
            low, high = limits["length"]
            for length in (self.peptides.min_length, self.peptides.max_length):
                if length is not None and not low <= length <= high:
                    raise ValueError(f"{model} requires lengths {low}-{high}")
            if "instruments" in limits and self.instrument.name not in limits["instruments"]:
                raise ValueError(f"unsupported instrument for {model}")
            if "charges" in limits and set(self.precursors.charges or []) - set(limits["charges"]):
                raise ValueError(f"unsupported precursor charge for {model}")
            if task == "ms2":
                self._check_ms2(model, limits)
        return self

    def _check_ms2(self, model: str, limits: dict[str, Any]) -> None:
        f = self.fragments
        if self.instrument.fragmentation not in limits["methods"]:
            raise ValueError(f"unsupported fragmentation for {model}")
        if (nce := limits["nce"]) and not nce[0] < self.instrument.nce < nce[1]:
            raise ValueError(f"nce must be strictly between {nce[0]} and {nce[1]} for {model}")
        if self.collision_energy.mode == "spline" and nce:
            grid = self.collision_energy.energies
            if not nce[0] < grid[0] < grid[-1] < nce[1]:
                raise ValueError(f"energy grid outside the range for {model}")
            if not grid[0] <= self.instrument.nce <= grid[-1]:
                raise ValueError("reference NCE must be inside the energy grid")
        if set(f.ion_types or []) - set(limits["ions"]):
            raise ValueError(f"unsupported ion_types for {model}")
        if set(f.neutral_losses or []) - set(limits["losses"]):
            raise ValueError(f"unsupported neutral_losses for {model}")
        if max(f.charges or [1]) > limits["max_z"]:
            raise ValueError(f"unsupported fragment charge for {model}")
        if f.top_n and f.min_fragments and f.top_n < f.min_fragments:
            raise ValueError("top_n cannot be smaller than min_fragments")


def preset(name: Preset) -> PredictionConfig:
    """Return an editable starting point with optional acquisition limits."""
    instrument = {"orbitrap": "Lumos", "astral": "Astral", "timstof": "timsTOF"}[name]
    return PredictionConfig(
        instrument=Instrument(name=instrument),
        peptides=Peptides(min_length=7, max_length=50),
        precursors=Window(min_mz=390, max_mz=1010, charges=[2, 3, 4]),
        fragments=Fragments(
            min_mz=150,
            max_mz=2020,
            ion_types=["b", "y"],
            charges=[1, 2],
            top_n=12,
            min_fragments=4,
            min_relative_intensity=0.01,
        ),
    )


def load_config(text: str) -> PredictionConfig:
    """Read strict JSON, including duplicate-key detection at every depth."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    return PredictionConfig.model_validate(json.loads(text, object_pairs_hook=unique))
