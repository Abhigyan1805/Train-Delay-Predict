"""Command line interface: ``python -m train_delay <command>``."""

from __future__ import annotations

import argparse
from pathlib import Path

from train_delay import synthetic, train
from train_delay.data import TARGET, load, validate
from train_delay.evaluate import regression_metrics
from train_delay.predict import predict_file

DEFAULT_DATA = "data/sample_synthetic.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train-delay", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-data", help="write a small synthetic CSV")
    gen.add_argument("--out", default=DEFAULT_DATA)
    gen.add_argument("--rows", type=int, default=600)
    gen.add_argument("--seed", type=int, default=0)

    val = sub.add_parser("validate", help="check a CSV against the schema")
    val.add_argument("csv")

    tr = sub.add_parser("train", help="train and compare models, write metrics and plots")
    tr.add_argument("--data", default=DEFAULT_DATA)
    tr.add_argument("--out-dir", default="reports")
    tr.add_argument("--model", default="models/model.joblib")
    tr.add_argument("--n-jobs", type=int, default=2)
    tr.add_argument("--max-rows", type=int, default=None)

    pr = sub.add_parser("predict", help="predict NEXT_DELAY for a CSV with a saved model")
    pr.add_argument("--model", default="models/model.joblib")
    pr.add_argument("--data", required=True)
    pr.add_argument("--out", default="predictions.csv")

    ev = sub.add_parser("evaluate", help="score a saved model on a CSV that has NEXT_DELAY")
    ev.add_argument("--model", default="models/model.joblib")
    ev.add_argument("--data", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate-data":
        path = synthetic.write(args.out, args.rows, args.seed)
        print(f"wrote {path} (synthetic data)")
    elif args.command == "validate":
        for message in validate(load(args.csv, require_target=False), require_target=False):
            print(f"warning: {message}")
        print("schema ok")
    elif args.command == "train":
        train.run(args.data, args.out_dir, args.model, args.n_jobs, args.max_rows)
    elif args.command == "predict":
        out = predict_file(args.model, args.data)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index=False)
        print(f"wrote {len(out)} predictions to {args.out}")
    elif args.command == "evaluate":
        out = predict_file(args.model, args.data)
        if TARGET not in out:
            raise SystemExit(f"{args.data} has no {TARGET} column")
        for key, value in regression_metrics(out[TARGET], out["PREDICTED_NEXT_DELAY"]).items():
            print(f"{key}: {value:.3f}")
    return 0
