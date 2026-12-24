"""Local Parquet command line."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from . import _MS2, _RT, _SPLINES, predict_ms2, predict_rt, predict_splines


def main():
    parser = argparse.ArgumentParser(description="Predict on the CPU using local weights only.")
    commands = parser.add_subparsers(required=True)
    for name, call, models in (
        ("rt", predict_rt, _RT),
        ("ms2", predict_ms2, _MS2),
        ("splines", predict_splines, _SPLINES),
    ):
        cmd = commands.add_parser(name, help=call.__doc__)
        cmd.set_defaults(call=call)
        cmd.add_argument("input", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.add_argument(
            "--model", choices=tuple(models), required=len(models) > 1, default=next(iter(models))
        )
        cmd.add_argument("--model-dir", type=Path, default=Path("models"))
        cmd.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        data = pq.ParquetFile(args.input).read()
        result = args.call(
            data, model=args.model, model_dir=args.model_dir, batch_size=args.batch_size
        )
        with args.output.open("xb") as handle:
            pq.write_table(result, handle)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
