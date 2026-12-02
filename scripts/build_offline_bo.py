#!/usr/bin/env python3
"""Build PB-BO datasets from parameter, PPA, RTL AST, and hierarchy assets."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

# Support both direct script execution and the package entry point.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "scripts"

from pbbo.schema import PARAM_ORDER

from .ast_features import build_ast_artifacts
from .bert_features import BOTTLENECK_DIM, build_bert_embeddings
from .hierarchy_features import build_hierarchy_artifacts
from .offline_data import (
    build_pareto_artifacts,
    build_tabular_artifacts,
    derive_value_vocab,
    install_static_features,
    load_records,
    load_workspace_records,
    select_workspace_records,
    sha256_file,
    verify_cached_parameter_values,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "configs" / "build_offline_bo.json",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--base-model")
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--label-dir", type=Path, action="append",
                        help="Override workspace label sources. May be repeated.")
    parser.add_argument("--workspace-size", type=int,
                        help="Number of workspace RTL designs, including all measured designs.")
    parser.add_argument("--wl-basis", type=Path,
                        help="Reuse the WL prototypes saved in a system_wl_embeddings.pt.")
    parser.add_argument("--value-vocab", type=Path,
                        help="Reuse the exact legal-value vocabulary from a training feature pack.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reuse-bert", type=Path,
                        help="Reuse embeddings with adjacent config_id_map.json, value_data.pt, and value_vocab.json.")
    parser.add_argument("--run-dir", type=Path)
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    return (PROJECT_ROOT / value).resolve()


def configure_logging(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("build_offline_bo")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(run_dir / "log.txt")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def _reuse_bert(source: Path, records: list[dict[str, str]]) -> torch.Tensor:
    ids = [int(record["config_id"]) for record in records]
    source_ids = [int(value) for value in json.loads(source.with_name("config_id_map.json").read_text())]
    positions = {config_id: i for i, config_id in enumerate(source_ids)}
    vectors = torch.load(source, map_location="cpu", weights_only=True)
    expected_shape = (len(source_ids), len(PARAM_ORDER), BOTTLENECK_DIM)
    if len(positions) != len(source_ids) or vectors.shape != expected_shape:
        raise ValueError(f"{source}: BERT tensor and configuration IDs are inconsistent")
    if not set(ids).issubset(positions):
        raise ValueError(f"{source}: BERT cache does not cover all requested configurations")
    source_rows = [positions[config_id] for config_id in ids]
    cache_values_path = source.with_name("value_data.pt")
    if not cache_values_path.is_file():
        raise ValueError(f"{source}: BERT cache reuse requires adjacent value_data.pt")
    cache_values = torch.load(cache_values_path, map_location="cpu", weights_only=True)
    cache_vocab_path = source.with_name("value_vocab.json")
    cache_vocab = json.loads(cache_vocab_path.read_text())
    verify_cached_parameter_values(cache_values, source_rows, records, cache_vocab)
    embeddings = vectors[source_rows]
    if not embeddings.isfinite().all():
        raise ValueError(f"{source}: BERT cache contains non-finite values")
    return embeddings


def _text_provenance(base_model: str, adapter_dir: Path, prompt_path: Path) -> dict:
    local_model = Path(base_model)
    model_files = (
        sorted(path for path in local_model.iterdir() if path.is_file()
               and path.suffix in {".json", ".txt", ".safetensors", ".bin"})
        if local_model.is_dir() else []
    )
    adapter_files = sorted(
        path for path in adapter_dir.iterdir() if path.is_file()
        and (path.name == "adapter_config.json" or path.suffix in {".bin", ".safetensors"})
    )
    return {
        "pooling": "final_adapter_down_cls",
        "base_model": {path.name: sha256_file(path) for path in model_files}
        if model_files else base_model,
        "adapter": {path.name: sha256_file(path) for path in adapter_files},
        "prompt_sha256": sha256_file(prompt_path),
    }


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text())
    output_dir = (args.output_dir or resolve_path(config["output_dir"])).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    limit = args.limit if args.limit is not None else config.get("limit")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    run_dir = args.run_dir or PROJECT_ROOT / "runs" / f"{timestamp}_build_offline_bo"
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.config, run_dir / "config.json")
    logger = configure_logging(run_dir)

    seed = int(config["seed"])
    ast_dir = resolve_path(config["ast_dir"]) if config.get("ast_dir") else None
    hier_dir = resolve_path(config["hierarchy_dir"]) if config.get("hierarchy_dir") else None
    static_dir = resolve_path(config["static_features_dir"]) if config.get("static_features_dir") else None
    wl_basis = args.wl_basis or (
        resolve_path(config["wl_basis"]) if config.get("wl_basis") else None
    )
    if hier_dir is not None and ast_dir is None:
        raise ValueError("Raw hierarchy construction requires ast_dir")
    if wl_basis is not None and hier_dir is None:
        raise ValueError("A saved WL basis requires a raw hierarchy directory")

    if config.get("workspace_config_dir"):
        input_path = resolve_path(config["workspace_config_dir"])
        label_dirs = args.label_dir or [resolve_path(p) for p in config.get("workspace_label_dirs", [])]
        all_records = load_workspace_records(input_path, label_dirs)
        workspace_size = (
            args.workspace_size if args.workspace_size is not None else config.get("workspace_size")
        )
        if workspace_size is not None:
            all_records = select_workspace_records(all_records, int(workspace_size), seed)
    else:
        if args.label_dir or args.workspace_size is not None:
            raise ValueError("--label-dir and --workspace-size require a workspace input")
        input_path = resolve_path(config["input_csv"])
        label_dirs = []
        all_records = load_records(input_path)
        workspace_size = None

    vocab_path = args.value_vocab or (
        resolve_path(config["value_vocab"]) if config.get("value_vocab") else None
    )
    vocab = json.loads(vocab_path.read_text()) if vocab_path else derive_value_vocab(all_records)
    records = all_records[:limit]
    all_ids = [int(record["config_id"]) for record in all_records]

    bert_config = config["bert"]
    base_model = args.base_model or bert_config["base_model"]
    local_model = resolve_path(base_model)
    if local_model.exists():
        base_model = str(local_model)
    adapter_dir = args.adapter_dir or resolve_path(bert_config["adapter_dir"])
    prompt_path = resolve_path(bert_config["prompt_path"])
    resolved_config = {
        "input": str(input_path),
        "workspace_label_dirs": [str(p.resolve()) for p in label_dirs],
        "workspace_size": workspace_size,
        "output_dir": str(output_dir),
        "ast_dir": str(ast_dir) if ast_dir else None,
        "hierarchy_dir": str(hier_dir) if hier_dir else None,
        "static_features_dir": str(static_dir) if static_dir else None,
        "wl_basis": str(wl_basis.resolve()) if wl_basis else None,
        "value_vocab": str(vocab_path.resolve()) if vocab_path else None,
        "limit": limit,
        "seed": seed,
        "bert": dict(bert_config, base_model=base_model, adapter_dir=str(adapter_dir.resolve()),
                     prompt_path=str(prompt_path), reuse=str(args.reuse_bert) if args.reuse_bert else None),
    }
    (run_dir / "resolved_config.json").write_text(json.dumps(resolved_config, indent=2) + "\n")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / output_dir.name
        embedding_dir = staging / "embedding"
        logger.info("Building tabular artifacts for %d configurations", len(records))
        tabular = build_tabular_artifacts(records, embedding_dir, vocab)
        config_ids = tabular["config_ids"]
        with (staging / "parameters.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = ["config_id", *PARAM_ORDER]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)

        if hier_dir is not None:
            logger.info("Building the normalized WL hierarchy representations")
            build_hierarchy_artifacts(hier_dir, embedding_dir, all_ids, config_ids, seed, wl_basis)
        elif static_dir is not None:
            logger.info("Selecting released AST and hierarchy features by configuration ID")
            install_static_features(static_dir, embedding_dir, config_ids)
        else:
            raise ValueError("Set hierarchy_dir or static_features_dir")

        if ast_dir is not None:
            logger.info("Building the minimum-RTL AST library and paper attention mask")
            build_ast_artifacts(ast_dir, embedding_dir, len(records))

        if args.reuse_bert:
            logger.info("Selecting cached BERT rows from %s", args.reuse_bert)
            bert = _reuse_bert(args.reuse_bert, records)
            source_metadata = args.reuse_bert.with_name("feature_metadata.json")
            text_provenance = (
                json.loads(source_metadata.read_text()).get("text_encoder")
                if source_metadata.is_file() else None
            )
        else:
            logger.info("Building BERT adapter embeddings")
            bert = build_bert_embeddings(
                records, base_model, adapter_dir, prompt_path, bert_config["device"], seed,
                batch_size=int(bert_config.get("batch_size", 32)),
            )
            text_provenance = _text_provenance(base_model, adapter_dir, prompt_path)
        torch.save(bert, embedding_dir / "bert_embeddings.pt")
        feature_metadata = {
            "parameter_order": PARAM_ORDER,
            "value_vocab": vocab,
            "parameters_csv": "../parameters.csv",
        }
        if text_provenance is not None:
            feature_metadata["text_encoder"] = text_provenance
        (embedding_dir / "feature_metadata.json").write_text(
            json.dumps(feature_metadata, indent=2) + "\n"
        )

        logger.info("Calculating Pareto metrics on configurations with measured PPA")
        pareto_metrics = build_pareto_artifacts(
            tabular["ppa_targets"], config_ids, staging, tabular["ppa_mask"],
        )
        metrics = {
            "seed": seed,
            "num_configs": len(records),
            "num_labeled_configs": int(tabular["ppa_mask"].sum()),
            **pareto_metrics,
        }
        staging.replace(output_dir)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    logger.info("Done: %s", output_dir)


if __name__ == "__main__":
    main()
