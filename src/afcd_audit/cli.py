"""Command-line interface: afcd-audit {check-data,run,train,predict}."""

from __future__ import annotations

import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd

from . import metrics as M
from .benchmark import CONFIGS, run_all
from .data import load_dataset, sha256
from .evaluate import make_splits, oof_proba
from .model_io import load_model, save_model, suggest

DEFAULT_DATA = "data/raw/AFCD Release 3 - Nutrient profiles.xlsx"


def _cmd_check(args) -> int:
    ds = load_dataset(args.data)
    info = {
        **ds.summary,
        "n_subcategories": int(ds.subcategory.nunique()),
        "sha256": sha256(args.data),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_run(args) -> int:
    run_all(
        args.data,
        args.out,
        n_repeats=args.repeats,
        n_boot=args.boot,
        seed=args.seed,
        noise_seeds=args.noise_seeds,
    )
    return 0


def _cmd_train(args) -> int:
    cfg = {c.name: c for c in CONFIGS}.get(args.model)
    if cfg is None:
        print(
            f"Unknown model '{args.model}'. Choose from: {', '.join(c.name for c in CONFIGS)}",
            file=sys.stderr,
        )
        return 2
    ds = load_dataset(args.data)
    classes = np.array(sorted(ds.y.unique()))
    y = np.searchsorted(classes, ds.y.to_numpy())

    splits = make_splits("random", y, ds.subcategory.to_numpy(), 5, args.seed)
    proba = oof_proba(lambda: cfg.build(args.seed), ds.X, y, splits, len(classes))
    correct, conf = proba.argmax(axis=1) == y, proba.max(axis=1)
    threshold = M.threshold_at_accuracy(correct, conf, args.target_accuracy)

    pipeline = cfg.build(args.seed).fit(ds.X, y)
    meta = {
        "model": cfg.name,
        "data_sha256": sha256(args.data),
        "n_train": len(y),
        "review_threshold": threshold,
        "review_target_accuracy": args.target_accuracy,
        "oof_coverage_at_threshold": float((conf >= threshold).mean()),
    }
    save_model(args.out, pipeline, classes, ds.X.columns, meta)
    print(json.dumps(meta, indent=2))
    return 0


def _cmd_predict(args) -> int:
    artifact = load_model(args.model)
    df = pd.read_csv(args.input)
    names = df[args.name_column] if args.name_column in df.columns else None
    out = suggest(artifact, df.drop(columns=[args.name_column], errors="ignore"), top_k=args.top_k)
    if names is not None:
        out.insert(0, args.name_column, names)
    out.to_csv(args.output, index=False)
    print(
        f"Wrote {len(out)} suggestions to {args.output}; "
        f"{int(out['needs_review'].sum())} flagged for review"
    )
    return 0


def main(argv=None) -> int:
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.model_selection")
    parser = argparse.ArgumentParser(prog="afcd-audit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "check-data", help="validate the workbook and print its summary and checksum"
    )
    p.add_argument("--data", default=DEFAULT_DATA)
    p.set_defaults(func=_cmd_check)

    p = sub.add_parser("run", help="benchmark, audit validation and report generation")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--out", default="reports")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise-seeds", type=int, default=3)
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("train", help="fit a model on all data and save it with provenance")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--model", default="Logistic regression C=0.1")
    p.add_argument("--out", default="models/model.joblib")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target-accuracy", type=float, default=0.95)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("predict", help="suggest food groups for foods described in a CSV")
    p.add_argument("--model", default="models/model.joblib")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="suggestions.csv")
    p.add_argument("--name-column", default="Food Name")
    p.add_argument("--top-k", type=int, default=3)
    p.set_defaults(func=_cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
