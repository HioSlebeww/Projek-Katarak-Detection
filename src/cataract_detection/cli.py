"""Command-line entry point. Outputs machine-readable JSON on success."""

import argparse
import json
import sys

import yaml

from .config import load_config
from .pipeline import evaluate, predict, train


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GLCM + Random Forest research baseline")
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train", help="Train only on train_dir, never valid_dir")
    trainer.add_argument("--config", default="config.yaml")
    evaluator = commands.add_parser("evaluate", help="Evaluate a trusted local model")
    evaluator.add_argument("--model", required=True, help="Trusted joblib file ONLY")
    evaluator.add_argument(
        "--data-dir", required=True, help="Labeled normal/ and cataract/ directories"
    )
    evaluator.add_argument("--output", default="reports/evaluation.json")
    predictor = commands.add_parser("predict", help="Predict one image (not a medical diagnosis)")
    predictor.add_argument("image")
    predictor.add_argument("--model", required=True, help="Trusted joblib file ONLY")
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            result = train(load_config(args.config))
        elif args.command == "evaluate":
            result = evaluate(args.model, args.data_dir, args.output)
        else:
            result = predict(args.model, args.image)
    except (OSError, ValueError, EOFError, yaml.YAMLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
