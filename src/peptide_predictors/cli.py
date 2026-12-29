"""Command-line interface for local peptide predictions and weight management."""

# NumPy and Arrow stubs contain partially typed method signatures.
# pyright: reportUnknownMemberType=false
from __future__ import annotations

import json
import sys
import webbrowser
from collections.abc import Sequence
from contextlib import redirect_stdout
from pathlib import Path
from typing import Literal
from zipfile import BadZipFile

import cyclopts
import pyarrow.parquet as pq
from loguru import logger

from . import _adapter, core, stages  # pyright: ignore[reportPrivateUsage]
from .config import PredictionConfig, Preset, load_config
from .config import preset as make_preset
from .library import export, library, repack
from .registry import MODELS, install, verify
from .ui import write_editor
from .workflow import predict as run_config

app = cyclopts.App(name="peptide-predictors", help="Predict peptide properties on a local CPU.")
config_app = cyclopts.App(name="config", help="Create, edit and validate JSON settings.")
app.command(config_app)
app.command(library)
app.command(export)
app.command(repack)
app.command(stages.prepare)
app.command(stages.fit)
app.command(stages.assemble)


@config_app.command
def init(*, preset: Preset | None = None) -> None:
    """Print a complete configuration. Presets add illustrative selection limits."""
    cfg = make_preset(preset) if preset else PredictionConfig()
    print(cfg.model_dump_json(indent=2))


@config_app.command
def schema() -> None:
    """Print JSON Schema for the current configuration version."""
    print(json.dumps(PredictionConfig.model_json_schema(), indent=2))


@config_app.command
def validate(file: Path, *, resolved: bool = False) -> None:
    """Validate JSON and model compatibility without requiring local weights."""
    cfg = load_config(file.read_text(encoding="utf-8"))
    print(cfg.model_dump_json(indent=2) if resolved else "Configuration valid")


@config_app.command
def ui(*, output: Path | None = None, model_dir: Path | None = None, open: bool = True) -> None:
    """Create a standalone editor. Use --no-open to only print the HTML path."""
    path = write_editor(output, model_dir)
    print(path)
    if open and not webbrowser.open(path.as_uri()):
        logger.warning("Open the printed path in your browser.")


@app.command
def predict(
    input: Path, *, config: Path, model_dir: Path | None = None, dry_run: bool = False
) -> None:
    """Run configured tasks. --dry-run validates inputs and weights without inference."""
    cfg = load_config(config.read_text(encoding="utf-8"))
    # AlphaPeptDeep installs a root logging handler on stdout during import.
    # Keep adapter diagnostics separate from the machine-readable run manifest.
    with redirect_stdout(sys.stderr):
        report = run_config(input, cfg, model_dir=model_dir, dry_run=dry_run)
    print(json.dumps(report, indent=2))


@app.command
def models(
    action: Literal["list", "verify", "download"],
    *names: str,
    all: bool = False,
    source: Path | None = None,
    model_dir: Path | None = None,
) -> None:
    """List, verify or explicitly download models. Use --source for an offline pack."""
    if action == "download" and not (names or all):
        msg = "download requires model names or --all"
        raise ValueError(msg)
    if names and all:
        msg = "choose model names or --all"
        raise ValueError(msg)
    if source is not None and action != "download":
        msg = "--source is only valid with download"
        raise ValueError(msg)
    if invalid := set(names) - MODELS.keys():
        raise ValueError("unknown model: " + ", ".join(sorted(invalid)))
    failures: list[str] = []
    print(
        "model", "tasks", "version", "extra", "validation", "license", "source", "weights", sep="\t"
    )
    for name in names or MODELS:
        spec = MODELS[name]
        try:
            path = (
                install(name, model_dir, source)
                if action == "download"
                else verify(name, model_dir)[0]
            )
            status = f"verified {path}"
        except (OSError, ValueError, ImportError, KeyError, BadZipFile) as exc:
            status = str(exc)
            failures.append(name)
        print(
            name,
            ",".join(spec["tasks"]),
            spec["version"],
            spec["extra"],
            spec["validation"],
            spec["license"],
            spec["source"],
            status,
            sep="\t",
        )
    if failures and action != "list":
        raise ValueError("model checks failed for " + ", ".join(failures))


def _single(
    task: str,
    source: Path,
    output: Path,
    model: str,
    model_dir: Path | None,
    batch_size: int,
    calibration: Path | None = None,
) -> None:
    if output.exists():
        msg = f"output already exists: {output}"
        raise FileExistsError(msg)
    reference = pq.ParquetFile(calibration).read() if calibration else None
    adapter = _adapter(task, model, reference)
    result = core.run(pq.ParquetFile(source).read(), adapter, model_dir, batch_size, task=task)
    with output.open("xb") as handle:
        pq.write_table(result, handle)


@app.command
def rt(
    input: Path,
    output: Path,
    *,
    model: str | None = None,
    model_dir: Path | None = None,
    batch_size: int | None = None,
    calibration: Path | None = None,
    prepared: bool = False,
) -> None:
    """Predict retention from a Parquet file or a --prepared target directory."""
    if prepared:
        stages.predict_property("rt", input, output, model, model_dir, batch_size, calibration)
    else:
        _single(
            "rt",
            input,
            output,
            model or "chronologer",
            model_dir,
            128 if batch_size is None else batch_size,
            calibration,
        )


@app.command
def ms2(  # noqa: PLR0913
    input: Path,
    output: Path,
    *,
    model: str | None = None,
    model_dir: Path | None = None,
    batch_size: int | None = None,
    prepared: bool = False,
    resume: bool = False,
    layout: Path | None = None,
    nce: float | None = None,
    replace_nce: float | None = None,
) -> None:
    """Predict spectra or --prepared library samples. Use --layout and --nce to redo one CE."""
    if prepared:
        stages.ms2(
            input,
            output,
            model,
            model_dir,
            batch_size,
            resume=resume,
            layout=layout,
            nce=nce,
            replace_nce=replace_nce,
        )
    else:
        if not model or resume or layout or nce is not None or replace_nce is not None:
            msg = "single-file MS2 requires --model and no prepared-stage options"
            raise ValueError(msg)
        _single("ms2", input, output, model, model_dir, 128 if batch_size is None else batch_size)


@app.command
def splines(
    input: Path,
    output: Path,
    *,
    model: str = "altimeter",
    model_dir: Path | None = None,
    batch_size: int = 128,
) -> None:
    """Write native or fitted MS2 splines, or constant intensities for MS²PIP."""
    _single("splines", input, output, model, model_dir, batch_size)


@app.command
def im(
    input: Path,
    output: Path,
    *,
    model: str | None = None,
    model_dir: Path | None = None,
    batch_size: int | None = None,
    prepared: bool = False,
) -> None:
    """Predict CCS and inverse mobility from a Parquet file or --prepared directory."""
    if prepared:
        stages.predict_property("im", input, output, model, model_dir, batch_size)
    else:
        _single(
            "im",
            input,
            output,
            model or "im2deep",
            model_dir,
            128 if batch_size is None else batch_size,
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command with clean JSON on stdout and diagnostics on stderr."""
    logger.remove()
    logger.add(sys.stderr, format="{message}", level="INFO")
    try:
        app(sys.argv[1:] if argv is None else argv, result_action="return_value")
    except (OSError, ImportError, ValueError, BadZipFile) as error:
        logger.error(str(error))
        raise SystemExit(2) from error
    return 0


if __name__ == "__main__":
    sys.exit(main())
