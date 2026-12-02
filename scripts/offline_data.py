"""Core data transformations for the PB-BO offline dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
import random
import shutil
from pathlib import Path
from typing import Any

import torch

from pbbo.schema import BENCHMARKS, PARAM_ORDER, validate_value_vocab


TARGET_COLUMNS = [*(f"ipc_{name}" for name in BENCHMARKS), "power_w", "area_um2"]

STATIC_FILES = [
    "local_hierarchy_embeddings.pt",
    "module_graphs.pkl",
    "param_ast_mask.pt",
    "system_wl_embeddings.pt",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        records = list(reader)

    required = {
        "config_id", "power_w", "area_um2", *PARAM_ORDER,
        *(f"ipc_{name}" for name in BENCHMARKS),
    }
    missing = sorted(required - set(reader.fieldnames or []))
    if missing:
        raise ValueError(
            f"{csv_path} is missing required columns: {', '.join(missing)}. "
            "Use the complete dataset/offline.csv distributed with PB-BO."
        )
    if not records:
        raise ValueError(f"No records found in {csv_path}")

    config_ids = [int(record["config_id"]) for record in records]
    if len(config_ids) != len(set(config_ids)):
        raise ValueError("config_id values must be unique")
    if config_ids != sorted(config_ids):
        raise ValueError("offline.csv must be sorted by config_id")
    return records


def load_workspace_records(
    config_dir: Path,
    label_dirs: list[Path],
) -> list[dict[str, str]]:
    """Join workspace parameter and PPA sources by configuration ID."""
    ids = [int(item) for item in json.loads((config_dir / "valid_config_ids.json").read_text())]
    config_params = json.loads((config_dir / "config_params.json").read_text())
    if len(ids) != len(set(ids)):
        raise ValueError(f"{config_dir}: duplicate IDs in valid_config_ids.json")

    labels = {"perf": {}, "power": {}, "area": {}}
    for directory in label_dirs:
        for name, filename, field in (
            ("perf", "performance.json", "benchmarks"),
            ("power", "power.json", "total_power_mw"),
            ("area", "area.json", "total_cell_area"),
        ):
            path = directory / filename
            for record in json.loads(path.read_text()):
                config_id = int(record["config_id"])
                value = record.get(field)
                if config_id in labels[name] and labels[name][config_id] != value:
                    raise ValueError(f"{path}: conflicting {name} for config {config_id}")
                labels[name][config_id] = value

    records = []
    for config_id in sorted(ids):
        params = config_params[str(config_id)]
        bench = labels["perf"].get(config_id) or {}
        power = labels["power"].get(config_id)
        area = labels["area"].get(config_id)
        records.append({
            "config_id": str(config_id),
            **{param: str(params[param]) for param in PARAM_ORDER},
            **{
                f"ipc_{benchmark}": _optional_scalar(bench.get(benchmark, {}).get("ipc"))
                for benchmark in BENCHMARKS
            },
            "power_w": _optional_scalar(float(power) / 1000.0 if power is not None else None),
            "area_um2": _optional_scalar(area),
        })
    if not records:
        raise ValueError(f"{config_dir}: no configurations found")
    return records


def _optional_scalar(value: float | None) -> str:
    return "" if value is None else str(value)


def select_workspace_records(
    records: list[dict[str, str]], count: int, seed: int,
) -> list[dict[str, str]]:
    """Retain measured designs and sample additional alignment configurations."""
    labeled, unlabeled = [], []
    for record in records:
        is_measured = all(record[column] not in (None, "") for column in TARGET_COLUMNS)
        (labeled if is_measured else unlabeled).append(record)
    if not max(1, len(labeled)) <= count <= len(records):
        raise ValueError(f"workspace_size must be between {max(1, len(labeled))} and {len(records)}")
    selected = random.Random(seed).sample(unlabeled, count - len(labeled))
    return sorted(labeled + selected, key=lambda record: int(record["config_id"]))


def derive_value_vocab(records: list[dict[str, str]]) -> dict[str, Any]:
    param_values = {
        param: sorted({int(record[param]) for record in records})
        for param in PARAM_ORDER
    }
    param_offsets: dict[str, int] = {}
    offset = 0
    for param in PARAM_ORDER:
        param_offsets[param] = offset
        offset += len(param_values[param])
    return {
        "param_order": PARAM_ORDER,
        "param_values": param_values,
        "param_offsets": param_offsets,
        "total_unique_ids": offset,
    }


def build_value_data(
    records: list[dict[str, str]],
    vocab: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    vocab = vocab if vocab is not None else derive_value_vocab(records)
    validate_value_vocab(vocab)
    param_values = vocab["param_values"]
    param_offsets = vocab["param_offsets"]
    value_to_id = {
        param: {
            value: index + param_offsets[param]
            for index, value in enumerate(param_values[param])
        }
        for param in PARAM_ORDER
    }

    num_records = len(records)
    num_params = len(PARAM_ORDER)
    discrete_ids = torch.zeros(num_records, num_params, dtype=torch.long)
    norm_scalars = torch.zeros(num_records, num_params, 1, dtype=torch.float32)
    log2_scalars = torch.zeros(num_records, num_params, 1, dtype=torch.float32)

    for row_index, record in enumerate(records):
        for param_index, param in enumerate(PARAM_ORDER):
            value = int(record[param])
            values = param_values[param]
            if value not in value_to_id[param]:
                raise ValueError(f"Config {record['config_id']}: {param}={value} is outside the value vocabulary")
            discrete_ids[row_index, param_index] = value_to_id[param][value]
            if values[-1] > values[0]:
                norm_scalars[row_index, param_index, 0] = (
                    (value - values[0]) / (values[-1] - values[0])
                )
            log2_scalars[row_index, param_index, 0] = (
                math.log2(value) if value > 0 else 0.0
            )
    return {
        "discrete_ids": discrete_ids,
        "norm_scalars": norm_scalars,
        "log2_scalars": log2_scalars,
    }


def verify_cached_parameter_values(
    cached: dict[str, torch.Tensor], indices: list[int], records: list[dict[str, str]],
    vocab: dict[str, Any],
) -> None:
    """Confirm a reused text-cache ID still denotes the same parameter values."""
    expected = build_value_data(records, vocab)["discrete_ids"]
    actual = cached["discrete_ids"][indices]
    if actual.shape != expected.shape:
        raise ValueError("BERT cache has invalid parameter tensor dimensions")
    valid = actual == expected
    if not valid.all():
        row, column = (~valid).nonzero()[0].tolist()
        raise ValueError(f"BERT cache parameter mismatch for config {records[row]['config_id']}, "
                         f"{PARAM_ORDER[column]}; rebuild its text embeddings")


def _build_targets_and_mask(
    records: list[dict[str, str]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    values = torch.zeros(len(records), len(TARGET_COLUMNS), dtype=torch.float32)
    mask = torch.zeros(len(records), dtype=torch.bool)
    for i, record in enumerate(records):
        row = [record[name] for name in TARGET_COLUMNS]
        parsed = [float(value) if value not in (None, "") else None for value in row]
        if any(value is not None and (not math.isfinite(value) or value <= 0) for value in parsed):
            raise ValueError(f"Config {record['config_id']}: PPA must be finite and positive")
        if all(value is not None for value in parsed):
            parsed[-2] *= 1000.0
            values[i] = torch.tensor(parsed)
            mask[i] = True
    return {
        "perf": values[:, :-2].contiguous(),
        "power": values[:, -2:-1].contiguous(),
        "area": values[:, -1:].contiguous(),
    }, mask


def build_tabular_artifacts(
    records: list[dict[str, str]], output_dir: Path, vocab: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_ids = [int(record["config_id"]) for record in records]
    ppa_targets, ppa_mask = _build_targets_and_mask(records)
    vocab = vocab if vocab is not None else derive_value_vocab(records)

    with (output_dir / "config_id_map.json").open("w") as stream:
        json.dump(config_ids, stream)
    torch.save(build_value_data(records, vocab), output_dir / "value_data.pt")
    (output_dir / "value_vocab.json").write_text(json.dumps(vocab, indent=2) + "\n")
    torch.save(ppa_targets, output_dir / "ppa_targets.pt")
    torch.save(ppa_mask, output_dir / "ppa_mask.pt")
    return {"config_ids": config_ids, "ppa_targets": ppa_targets, "ppa_mask": ppa_mask}


def install_static_features(
    static_dir: Path, output_dir: Path, config_ids: list[int],
) -> None:
    missing = [name for name in STATIC_FILES if not (static_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing static feature assets in {static_dir}: {', '.join(missing)}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    wl = torch.load(static_dir / "system_wl_embeddings.pt", map_location="cpu", weights_only=True)
    source_ids = wl["config_ids"].tolist()
    positions = {config_id: i for i, config_id in enumerate(source_ids)}
    if len(positions) != len(source_ids) or not set(config_ids).issubset(positions):
        raise ValueError(f"{static_dir}: cached structural features do not cover the requested configuration IDs")
    selected = [positions[config_id] for config_id in config_ids]

    local_hierarchy = torch.load(
        static_dir / "local_hierarchy_embeddings.pt", map_location="cpu", weights_only=True,
    )
    with (static_dir / "module_graphs.pkl").open("rb") as stream:
        module_graphs = pickle.load(stream)
    if not len(source_ids) == len(local_hierarchy) == len(module_graphs) == len(wl["embeddings"]):
        raise ValueError(f"{static_dir}: cached structural features have inconsistent row counts")
    torch.save(local_hierarchy[selected], output_dir / "local_hierarchy_embeddings.pt")
    with (output_dir / "module_graphs.pkl").open("wb") as stream:
        pickle.dump([module_graphs[i] for i in selected], stream, protocol=pickle.HIGHEST_PROTOCOL)

    shutil.copy2(static_dir / "param_ast_mask.pt", output_dir / "param_ast_mask.pt")

    wl_tiny = dict(wl)
    wl_tiny["embeddings"] = wl["embeddings"][selected]
    wl_tiny["config_ids"] = wl["config_ids"][selected]
    torch.save(wl_tiny, output_dir / "system_wl_embeddings.pt")


def build_pareto_artifacts(
    ppa_targets: dict[str, torch.Tensor],
    config_ids: list[int],
    output_dir: Path,
    ppa_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    from botorch.utils.multi_objective.hypervolume import Hypervolume
    from botorch.utils.multi_objective.pareto import is_non_dominated

    output_dir.mkdir(parents=True, exist_ok=True)
    ipc = ppa_targets["perf"].mean(dim=1)
    power_vec = ppa_targets["power"].squeeze(-1)
    area_vec = ppa_targets["area"].squeeze(-1)
    objectives = torch.stack([ipc, -power_vec, -area_vec], dim=1)
    if ppa_mask is None:
        ppa_mask = torch.ones(len(config_ids), dtype=torch.bool)
    if not ppa_mask.any():
        return {"pareto_size": 0, "hypervolume": 0.0}
    is_pareto = torch.zeros_like(ppa_mask)
    is_pareto[ppa_mask] = is_non_dominated(objectives[ppa_mask].double())
    pareto_indices = is_pareto.nonzero(as_tuple=True)[0].tolist()

    pareto_configs = []
    for index in pareto_indices:
        pareto_configs.append({
            "index": index,
            "config_id": config_ids[index],
            "ipc_mean": round(ipc[index].item(), 6),
            "power_mW": round(power_vec[index].item(), 6),
            "area_um2": round(area_vec[index].item(), 6),
        })
    pareto_configs.sort(
        key=lambda item: (
            -item["ipc_mean"], item["power_mW"], item["area_um2"]
        )
    )
    pareto_ppa = [
        [item["ipc_mean"], item["power_mW"], item["area_um2"]]
        for item in pareto_configs
    ]
    pareto_ids = [str(item["config_id"]) for item in pareto_configs]

    front = objectives[pareto_indices].double()
    direction = front.new_tensor([1, -1, -1])
    measured = objectives[ppa_mask].double()
    center = measured.mean(dim=0)
    scale = measured.std(dim=0, unbiased=False)
    scale = torch.where(scale > 0, scale, 1.0)
    norm_reference = -1.1 * ((measured - center) / scale).abs().amax(dim=0)
    normalized_front = (front - center) / scale
    ref_point_raw = ((norm_reference * scale + center) * direction).tolist()
    ideal_point_raw = (measured.amax(dim=0) * direction).tolist()
    hv_value = float(Hypervolume(ref_point=norm_reference).compute(normalized_front))

    json_payload = {
        "total_configs": len(config_ids),
        "labeled_configs": int(ppa_mask.sum()),
        "pareto_size": len(pareto_indices),
        "pareto_ids": pareto_ids,
        "pareto_ppa": pareto_ppa,
        "hypervolume": hv_value,
        "normalization": "zscore",
        "ref_point": ref_point_raw,
        "ideal_point": ideal_point_raw,
        "ref_point_norm": (-norm_reference).tolist(),
        "objectives": ["ipc_mean", "power_mW", "area_um2"],
        "num_configs": len(config_ids),
        "num_pareto": len(pareto_indices),
        "pareto_front": pareto_configs,
    }
    with (output_dir / "pareto_front.json").open("w") as stream:
        json.dump(json_payload, stream, indent=2)

    return {"pareto_size": len(pareto_indices), "hypervolume": hv_value}
