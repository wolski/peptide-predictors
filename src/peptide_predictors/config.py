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
                    msg = f"{field} cannot exceed {upper}"
                    raise ValueError(msg)
            if isinstance(value, list) and _duplicates(cast("list[Any]", value)):
                msg = f"duplicate entries in {field}"
                raise ValueError(msg)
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
            msg = f"unknown instrument {name}"
            raise ValueError(msg)
        return name


def _choices(task: str) -> dict[str, Any]:
    return {"enum": [k for k, v in MODELS.items() if task in v["tasks"]]}


DEFAULT_GRID = (20.0, 26.0, 32.0, 41.0)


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
        """Use the configured sampling grid or the default set of energies."""
        return tuple(self.grid or DEFAULT_GRID)

    def fit_grid(self, model: str) -> list[float]:
        """Use the model's four sampling energies unless the caller supplies a grid."""
        return list(self.grid or MODELS[model]["library_sampling"]["grid"])

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Check that grid and energy options agree with the selected mode."""
        if self.mode != "spline" and (self.grid is not None or self.reference_nce is not None):
            msg = "grid and reference_nce require spline mode"
            raise ValueError(msg)
        if self.nce is not None and self.mode != "fixed":
            msg = "collision_energy.nce requires fixed mode"
            raise ValueError(msg)
        if self.grid and self.grid != sorted(self.grid):
            msg = "energy grid must be strictly increasing"
            raise ValueError(msg)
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
        description=(
            "Allowed losses in addition to intact ions. An empty list keeps intact ions only."
        ),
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
    batch_size: PositiveInt | None = Field(
        default=None,
        description="Automatic uses per-model library batches or 128 for standalone prediction.",
    )
    threads: PositiveInt | None = Field(
        default=None,
        description=(
            "Leave blank for measured per-model defaults. "
            "All requests use at most half the available cores, with a minimum of one."
        ),
    )
    sort_by_length: Literal["auto", "always", "never"] = "auto"

    @field_validator("offline", mode="before")
    @classmethod
    def require_offline(cls, value: object) -> object:
        """Require a JSON boolean, including for literal fields."""
        if value is not True:
            msg = "offline must be true"
            raise ValueError(msg)
        return value


class Output(Settings):
    """A new directory for each run."""

    directory: PathText = "results"
    format: Literal["parquet"] = "parquet"


_LENGTHS = {
    "deeplc": (2, 60),
    "im2deep": (2, 60),
    "alphapeptdeep": (2, 60),
    "chronologer": (2, 50),
    "prosit-2026-metamorpheus": (2, 50),
    "unispec": (2, 40),
    "altimeter": (2, 40),
    "ms2pip-hcd2021": (4, 100),
}


def capabilities(name: str, task: str, instrument: str) -> dict[str, Any]:
    """Summarize constraints for validation and the editor without importing ML runtimes."""
    spec = MODELS.get(name)
    if not spec or task not in spec["tasks"]:
        msg = f"unknown model {name!r} for {task}. Choose from {', '.join(_choices(task)['enum'])}"
        raise ValueError(msg)
    limits: dict[str, Any] = {"length": list(_LENGTHS.get(name, (2, 30)))}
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
    return Predictors(rt=RT(model="deeplc"), ms2=MS2(model="altimeter"), im=IM(model="im2deep"))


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
            msg = "schema_version must be an integer"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def compatible(self) -> Self:
        """Reject incompatible requests before opening files."""
        tasks = self.predictors.enabled()
        if not tasks:
            msg = "enable at least one predictor"
            raise ValueError(msg)
        if self.predictors.rt and self.predictors.rt.calibration and tasks["rt"] != "deeplc":
            msg = "calibration requires deeplc"
            raise ValueError(msg)
        if "ms2" not in tasks and self.fragments != Fragments():
            msg = "fragment settings require an ms2 model"
            raise ValueError(msg)
        energy = self.collision_energy
        if "ms2" not in tasks and energy != CollisionEnergy():
            msg = "collision energy requires an ms2 model"
            raise ValueError(msg)
        self.instrument.nce = energy.nce or energy.reference_nce or self.instrument.nce
        for task, model in tasks.items():
            limits = capabilities(model, task, self.instrument.name)
            self._check_model(task, model, limits)
        return self

    def _check_model(self, task: str, model: str, limits: dict[str, Any]) -> None:
        low, high = limits["length"]
        for length in (self.peptides.min_length, self.peptides.max_length):
            if length is not None and not low <= length <= high:
                msg = f"{model} requires lengths {low}-{high}"
                raise ValueError(msg)
        if "instruments" in limits and self.instrument.name not in limits["instruments"]:
            msg = f"unsupported instrument for {model}"
            raise ValueError(msg)
        if "charges" in limits and set(self.precursors.charges or []) - set(limits["charges"]):
            msg = f"unsupported precursor charge for {model}"
            raise ValueError(msg)
        if task == "ms2":
            self._check_ms2(model, limits)

    def _check_ms2(self, model: str, limits: dict[str, Any]) -> None:
        f = self.fragments
        if self.instrument.fragmentation not in limits["methods"]:
            msg = f"unsupported fragmentation for {model}"
            raise ValueError(msg)
        if (nce := limits["nce"]) and not nce[0] < self.instrument.nce < nce[1]:
            msg = f"nce must be strictly between {nce[0]} and {nce[1]} for {model}"
            raise ValueError(msg)
        if self.collision_energy.mode == "spline" and nce:
            grid = self.collision_energy.energies
            if not nce[0] < grid[0] < grid[-1] < nce[1]:
                msg = f"energy grid outside the range for {model}"
                raise ValueError(msg)
            if not grid[0] <= self.instrument.nce <= grid[-1]:
                msg = "reference NCE must be inside the energy grid"
                raise ValueError(msg)
        if set(f.ion_types or []) - set(limits["ions"]):
            msg = f"unsupported ion_types for {model}"
            raise ValueError(msg)
        if set(f.neutral_losses or []) - set(limits["losses"]):
            msg = f"unsupported neutral_losses for {model}"
            raise ValueError(msg)
        if max(f.charges or [1]) > limits["max_z"]:
            msg = f"unsupported fragment charge for {model}"
            raise ValueError(msg)
        if f.top_n and f.min_fragments and f.top_n < f.min_fragments:
            msg = "top_n cannot be smaller than min_fragments"
            raise ValueError(msg)


def preset(name: Preset) -> PredictionConfig:
    """Return an editable starting point with optional acquisition limits."""
    # AlphaPeptDeep is conditioned on the instrument, unlike the default Altimeter.
    instrument, nce = {
        "orbitrap": ("Lumos", 30.0),
        "astral": ("Astral", 30.0),
        "timstof": ("timsTOF", 35.0),
    }[name]
    return PredictionConfig(
        predictors=Predictors(
            rt=RT(model="deeplc"), ms2=MS2(model="alphapeptdeep"), im=IM(model="im2deep")
        ),
        instrument=Instrument(name=instrument, nce=nce),
        peptides=Peptides(min_length=7, max_length=30),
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
            msg = "duplicate JSON key"
            raise ValueError(msg)
        return obj

    return PredictionConfig.model_validate(json.loads(text, object_pairs_hook=unique))
