# Adapted for peptide-predictors from fgcz/fgcz_python_project_template (Apache-2.0).
"""Build and inspect the predictor package without installing from PyPI."""

from __future__ import annotations

import configparser
import subprocess
import tempfile
import zipfile
from pathlib import Path

_ENTRY_POINT = "peptide_predictors.cli:main"


def _verify_wheel(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        required = {
            "peptide_predictors/__init__.py",
            "peptide_predictors/cli.py",
            "peptide_predictors/stages.py",
            "peptide_predictors/allocation.py",
            "peptide_predictors/chemistry.py",
            "peptide_predictors/artifacts.py",
            "peptide_predictors/prepared.py",
            "peptide_predictors/properties.py",
            "peptide_predictors/ce.py",
            "peptide_predictors/compact.py",
            "peptide_predictors/checkpoint.py",
            "peptide_predictors/library.py",
            "peptide_predictors/export_selection.py",
            "peptide_predictors/mumdia.py",
            "peptide_predictors/editor.html",
            "peptide_predictors/editor.css",
            "peptide_predictors/editor.js",
            "peptide_predictors/pioneer.jl",
            "peptide_predictors/weights.json",
            "peptide_predictors/_koina/LICENSE",
            "peptide_predictors/_koina/data/ptm.json",
            "peptide_predictors/py.typed",
        }
        if missing := required - names:
            raise RuntimeError(f"Wheel is missing package files: {sorted(missing)}")

        entry_point_files = [name for name in names if name.endswith(".dist-info/entry_points.txt")]
        if len(entry_point_files) != 1:
            raise RuntimeError(f"Expected one entry_points.txt, found {entry_point_files}")

        parser = configparser.ConfigParser()
        parser.read_string(archive.read(entry_point_files[0]).decode())
        actual = parser["console_scripts"].get("peptide-predictors")
        if actual != _ENTRY_POINT:
            raise RuntimeError(f"Unexpected peptide-predictors entry point: {actual!r}")


def main() -> None:
    """Build an sdist and wheel, then inspect the wheel's public contract."""
    with tempfile.TemporaryDirectory(prefix="peptide-predictors-package-") as temp_dir:
        output_dir = Path(temp_dir)
        subprocess.run(["uv", "build", "--out-dir", str(output_dir)], check=True)
        wheels = list(output_dir.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected one wheel, found {wheels}")
        _verify_wheel(wheels[0])
        print(f"Package smoke passed: {wheels[0].name}")


if __name__ == "__main__":
    main()
