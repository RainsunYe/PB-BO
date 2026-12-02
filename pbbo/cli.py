"""Commands for the PB-BO pipeline."""

import argparse
import math
from pathlib import Path

from .data import FeatureData
from .training import evaluate, train

ROOT = Path(__file__).resolve().parent.parent


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def nonnegative(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="PB-BO CLI")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train a four-stage PPA surrogate")
    prediction = commands.add_parser("evaluate", help="Evaluate PPA predictions on held-out designs")
    bo = commands.add_parser("search", help="Run offline multi-objective Bayesian optimization")
    training.add_argument("--data", type=Path, required=True, help="Feature pack for surrogate training")
    offline_features = ROOT / "data/offline_bo/embedding"
    released_checkpoint = ROOT / "data/checkpoints/pretrained/model.pt"
    for command in (prediction, bo):
        command.add_argument("--data", type=Path, default=offline_features)
    for command in (training, prediction, bo):
        checkpoint = ROOT / "runs/model.pt" if command is training else released_checkpoint
        command.add_argument("--checkpoint", type=Path, default=checkpoint)
        command.add_argument("--device", default="auto")
        command.add_argument("--batch-size", type=positive, default=64 if command is training else 256)
    training.add_argument("--epochs", type=positive, nargs=4, default=(2, 10, 10, 5))
    training.add_argument("--gp-steps", type=positive, default=200)
    training.add_argument("--latent-dim", type=positive, default=8)
    training.add_argument("--validation-size", type=nonnegative, default=0)
    training.add_argument("--labeled-limit", type=positive)
    training.add_argument("--seed", type=int, default=172)
    training.add_argument("--alignment-weight", type=float, default=0.1)
    training.add_argument("--temperature", type=float, default=0.1)
    prediction.add_argument("--unseen-designs-only", action="store_true",
                            help="Exclude checkpoint selection and alignment configurations")
    bo.add_argument("--csv", type=Path, help="Parameter table. Defaults to the feature pack's parameters.csv.")
    bo.add_argument("--hpm", type=Path, default=ROOT / "data/raw/offlineset/structured_stats.json")
    bo.add_argument("--output", type=Path, default=ROOT / "runs/search.json")
    bo.add_argument("--seed", type=int, default=172)
    bo.add_argument("--initial", type=positive, default=10)
    bo.add_argument("--budget", type=nonnegative, default=50)
    bo.add_argument("--shortlist", type=positive, default=12)
    bo.add_argument("--candidate-pool-size", type=positive,
                    help="Uniformly sample up to this many unevaluated configurations every round")
    bo.add_argument("--per-round", type=positive, default=3)
    bo.add_argument("--gp-steps", type=positive, default=200)
    bo.add_argument("--surrogate-update", choices=("heads", "gp-only"), default="heads",
                    help="Update MLP prediction heads and GPs each round (default: heads) or refit GPs only")
    bo.add_argument("--reference", type=float, nargs=3, default=(0.7, 625.0, 2500000.0),
                    metavar=("IPC", "POWER", "AREA"))
    bo.add_argument("--llm", action="store_true", help="Enable the configured bottleneck-aware LLM endpoint")
    bo.add_argument("--llm-config", type=Path, help="Use an OpenAI-compatible provider from a gateway YAML")
    bo.add_argument("--llm-provider", help="Select a provider from --llm-config; defaults to active_provider")
    args = parser.parse_args(argv)
    if args.command == "train":
        if (not math.isfinite(args.temperature) or not math.isfinite(args.alignment_weight)
                or args.temperature <= 0 or args.alignment_weight < 0):
            parser.error("temperature must be positive and alignment weight must be nonnegative")
        train(FeatureData(args.data), args)
    elif args.command == "evaluate":
        evaluate(FeatureData(args.data), args)
    else:
        if args.llm_provider and args.llm_config is None:
            parser.error("--llm-provider requires --llm-config")
        args.llm = args.llm or args.llm_config is not None
        if args.per_round > args.shortlist:
            parser.error("--per-round cannot exceed --shortlist")
        if args.candidate_pool_size is not None and args.candidate_pool_size < args.shortlist:
            parser.error("--candidate-pool-size cannot be smaller than --shortlist")
        if args.csv is None:
            tables = (args.data / "parameters.csv", args.data.parent / "parameters.csv")
            args.csv = next((table for table in tables if table.is_file()), ROOT / "dataset/offline.csv")
        from .search import search
        search(FeatureData(args.data), args)


if __name__ == "__main__":
    main()
