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
from typing import Any, Literal, cast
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
) -> dict[str, Any]:
    """Run configured tasks.

    Args:
        input: Precursor Parquet file.
        config: JSON settings from "config init" or "config ui".
        model_dir: Verified local model pack (default $PEPTIDE_MODELS or ./models).
        dry_run: Validate inputs and weights without inference.
    """
    cfg = load_config(config.read_text(encoding="utf-8"))
    # AlphaPeptDeep installs a root logging handler on stdout during import.
    # Keep adapter diagnostics separate from the machine-readable run manifest.
    with redirect_stdout(sys.stderr):
        return run_config(input, cfg, model_dir=model_dir, dry_run=dry_run)


@app.command
def models(
    action: Literal["list", "verify", "download"],
    *names: str,
    all: bool = False,
    source: Path | None = None,
    model_dir: Path | None = None,
) -> None:
    """List, verify or explicitly download models.

    Args:
        action: List the catalogue, verify installed weights or download them.
        names: Model names. All models when omitted, except for download.
        all: Download every model.
        source: Directory with an offline model pack to install from.
        model_dir: Model directory (default $PEPTIDE_MODELS or ./models).
    """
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
) -> dict[str, Any] | None:
    """Predict retention from a Parquet file or a --prepared target directory.

    Args:
        input: Peptide Parquet file, or the output directory of "prepare" with --prepared.
        output: New Parquet file, or a new stage directory with --prepared.
        model: Retention model (default chronologer, or the prepared model with --prepared).
        model_dir: Model directory (default $PEPTIDE_MODELS or ./models).
        batch_size: Rows per batch (default 128, or the library batch size with --prepared).
        calibration: DeepLC reference Parquet with peptidoform and rt_minutes.
        prepared: Read and write library stage directories instead of single files.
    """
    if prepared:
        return stages.predict_property(
            "rt", input, output, model, model_dir, batch_size, calibration
        )
    _single(
        "rt",
        input,
        output,
        model or "chronologer",
        model_dir,
        128 if batch_size is None else batch_size,
        calibration,
    )
    return None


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
) -> dict[str, Any] | None:
    """Predict spectra or --prepared library samples. Use --layout and --nce to redo one CE.

    Args:
        input: Precursor Parquet file, or the output directory of "prepare" with --prepared.
        output: New Parquet file, or a new stage directory with --prepared.
        model: Fragment model. Required for a single file.
        model_dir: Model directory (default $PEPTIDE_MODELS or ./models).
        batch_size: Rows per batch (default 128, or the library batch size with --prepared).
        prepared: Read and write library stage directories instead of single files.
        resume: Continue an interrupted --prepared stage in the same output directory.
        layout: Finished --prepared samples whose fragment layout a replacement must match.
        nce: Collision energy of the replacement sample.
        replace_nce: Sampled energy to replace, if it differs from --nce.
    """
    if prepared:
        return stages.ms2(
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
    if not model or resume or layout or nce is not None or replace_nce is not None:
        msg = "single-file MS2 requires --model and no prepared-stage options"
        raise ValueError(msg)
    _single("ms2", input, output, model, model_dir, 128 if batch_size is None else batch_size)
    return None


@app.command
def splines(
    input: Path,
    output: Path,
    *,
    model: str = "altimeter",
    model_dir: Path | None = None,
    batch_size: int = 128,
) -> None:
    """Write native or fitted MS2 splines, or constant intensities for MS²PIP.

    Args:
        input: Precursor Parquet file.
        output: New Parquet file.
        model: Fragment model.
        model_dir: Model directory (default $PEPTIDE_MODELS or ./models).
        batch_size: Rows per batch.
    """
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
) -> dict[str, Any] | None:
    """Predict CCS and inverse mobility from a Parquet file or --prepared directory.

    Args:
        input: Precursor Parquet file, or the output directory of "prepare" with --prepared.
        output: New Parquet file, or a new stage directory with --prepared.
        model: Mobility model (default im2deep, or the prepared model with --prepared).
        model_dir: Model directory (default $PEPTIDE_MODELS or ./models).
        batch_size: Rows per batch (default 128, or the library batch size with --prepared).
        prepared: Read and write library stage directories instead of single files.
    """
    if prepared:
        return stages.predict_property("im", input, output, model, model_dir, batch_size)
    _single(
        "im",
        input,
        output,
        model or "im2deep",
        model_dir,
        128 if batch_size is None else batch_size,
    )
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command with clean JSON on stdout and diagnostics on stderr."""
    logger.remove()
    logger.add(sys.stderr, format="{message}", level="INFO")
    try:
        report = app(sys.argv[1:] if argv is None else argv, result_action="return_value")
    except (OSError, ImportError, ValueError, BadZipFile) as error:
        logger.error(str(error))
        raise SystemExit(2) from error
    if not isinstance(report, dict):
        return 0
    print(json.dumps(report, indent=2))
    problems = cast("dict[str, Any]", report).get("problems", [])
    for problem in problems:
        logger.error(problem)
    return 2 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
