"""Local Parquet command line and explicit weight management."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import pyarrow.parquet as pq

from . import predict_im, predict_ms2, predict_rt, predict_splines
from .registry import MODELS, install, verify


def _models(args):
    selected = args.names or list(MODELS)
    failures = []
    print(
        "model", "tasks", "version", "extra", "validation", "license", "source", "weights", sep="\t"
    )
    for name in selected:
        spec = MODELS[name]
        try:
            if args.action == "download":
                path = install(name, args.model_dir, args.source)
            else:
                path, _ = verify(name, args.model_dir)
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
    if failures and args.action != "list":
        raise ValueError("model checks failed for " + ", ".join(failures))


def main():
    parser = argparse.ArgumentParser(description="Predict on the CPU using local weights only.")
    commands = parser.add_subparsers(required=True)
    manage = commands.add_parser("models", help="List, verify or explicitly install weights.")
    manage.set_defaults(call=_models)
    manage.add_argument("action", choices=("list", "verify", "download"))
    manage.add_argument("names", nargs="*")
    manage.add_argument("--all", action="store_true")
    manage.add_argument(
        "--source", type=Path, help="Use a local pack instead of accessing the network."
    )
    manage.add_argument("--model-dir", type=Path)
    for name, call, default in (
        ("rt", predict_rt, "chronologer"),
        ("ms2", predict_ms2, None),
        ("splines", predict_splines, "altimeter"),
        ("im", predict_im, "im2deep"),
    ):
        cmd = commands.add_parser(name, help=call.__doc__)
        cmd.set_defaults(call=call)
        cmd.add_argument("input", type=Path)
        cmd.add_argument("output", type=Path)
        models = [k for k, v in MODELS.items() if name in v["tasks"]]
        cmd.add_argument("--model", choices=models, required=default is None, default=default)
        cmd.add_argument("--model-dir", type=Path)
        cmd.add_argument("--batch-size", type=int, default=128)
        if name == "rt":
            cmd.add_argument(
                "--calibration", type=Path, help="Parquet with peptidoform and rt_minutes."
            )
    args = parser.parse_args()
    try:
        if args.call is _models:
            if args.action == "download" and not (args.names or args.all):
                parser.error("download requires model names or --all")
            if args.names and args.all:
                parser.error("choose model names or --all")
            if args.source is not None and args.action != "download":
                parser.error("--source is only valid with download")
            if invalid := set(args.names) - MODELS.keys():
                parser.error("unknown model: " + ", ".join(sorted(invalid)))
            return _models(args)
        if args.output.exists():
            parser.error(f"output already exists: {args.output}")
        data = pq.ParquetFile(args.input).read()
        kwargs = {}
        if getattr(args, "calibration", None):
            kwargs["calibration"] = pq.ParquetFile(args.calibration).read()
        result = args.call(
            data, model=args.model, model_dir=args.model_dir, batch_size=args.batch_size, **kwargs
        )
        with args.output.open("xb") as handle:
            pq.write_table(result, handle)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
