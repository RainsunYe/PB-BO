"""Deterministic global and local normalized WL prototype features."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import norm


WL_ITERATIONS = 3
WL_DIM = 64
SUBTREE_ORDER = (
    "BoomMSHRFile", "NBDTLB", "BoomBankedDataArray", "IssueUnitCollapsing",
    "TLB", "ICache", "IssueUnitCollapsing_2", "IssueUnitCollapsing_1",
    "BoomCore", "frontend", "FpPipeline", "BoomTile",
)
PARAM_TO_SUBTREE = {
    "DCacheMSHR": "BoomMSHRFile",
    "DCacheTLB": "NBDTLB",
    "DCacheWay": "BoomBankedDataArray",
    "FpNumEntries": "IssueUnitCollapsing",
    "ICacheTLB": "TLB",
    "ICacheWay": "ICache",
    "IntNumEntries": "IssueUnitCollapsing_2",
    "MemNumEntries": "IssueUnitCollapsing_1",
    "numDCacheBanks": "BoomBankedDataArray",
    "decodeWidth": "BoomCore",
    "fetchWidth": "frontend",
    "ICacheFetchBytes": "frontend",
    "FpIssueWidth": "FpPipeline",
    "IntIssueWidth": "BoomCore",
    "MemIssueWidth": "BoomTile",
}
# FIRRTL can rename an instantiated module's type. Match the instance role
# inside its parent module, so integer, memory and FP issue units stay distinct.
INSTANCE_ROLES = {
    ("BoomTile", "frontend"): "frontend",
    ("BoomTile", "core"): "BoomCore",
    ("BoomNonBlockingDCache", "mshrs"): "BoomMSHRFile",
    ("BoomNonBlockingDCache", "data"): "BoomBankedDataArray",
    ("LSU", "dtlb"): "NBDTLB",
    ("BoomFrontend", "tlb"): "TLB",
    ("BoomFrontend", "icache"): "ICache",
    ("FpPipeline", "fp_issue_unit"): "IssueUnitCollapsing",
    ("BoomCore", "int_issue_unit"): "IssueUnitCollapsing_2",
    ("BoomCore", "mem_issue_unit"): "IssueUnitCollapsing_1",
}
WL_BASIS_VERSION = 1


def _walk(root, parent=None):
    yield root, parent
    for child in root["instances"]:
        yield from _walk(child, root)


def _load_boom_tile(path: Path):
    tree = json.loads(path.read_text(encoding="utf-8"))
    tiles = [node for node, _ in _walk(tree) if node["module_name"] == "BoomTile"]
    if len(tiles) != 1:
        raise ValueError(f"{path}: expected one BoomTile root, found {len(tiles)}")
    return tiles[0]


def _local_roots(tile):
    roots = {"BoomTile": tile}
    for node, parent in _walk(tile):
        if parent is None:
            continue
        label = INSTANCE_ROLES.get((parent["module_name"], node["instance_name"]))
        if node["module_name"] == "FpPipeline" and parent["module_name"] == "BoomCore":
            label = "FpPipeline"
        if label not in SUBTREE_ORDER:
            continue
        if label in roots:
            raise ValueError(f"Multiple local hierarchy roots for {label}")
        roots[label] = node
    return roots


@lru_cache(maxsize=65536)
def _color(iteration: int, own: str, neighbors: tuple[str, ...]) -> str:
    payload = "|".join((own, *neighbors)).encode("ascii")
    return f"{iteration}:{hashlib.sha256(payload).hexdigest()}"


def wl_histogram(root, iterations: int = WL_ITERATIONS) -> Counter:
    """Return level-tagged WL subtree counts with deterministic shared colors."""
    adjacency: list[list[int]] = []

    def visit(node, parent_index=None):
        node_index = len(adjacency)
        adjacency.append([])
        if parent_index is not None:
            adjacency[node_index].append(parent_index)
            adjacency[parent_index].append(node_index)
        for child in node["instances"]:
            visit(child, node_index)

    visit(root)
    labels = ["root"] + ["node"] * (len(adjacency) - 1)
    histogram = Counter(labels)
    for iteration in range(1, iterations + 1):
        labels = [
            _color(iteration, label, tuple(sorted(labels[j] for j in adjacency[i])))
            for i, label in enumerate(labels)
        ]
        histogram.update(labels)
    return histogram


def _histogram_matrix(histograms, vocabulary):
    row_ptr = [0]
    columns = []
    values = []
    for histogram in histograms:
        for color, count in histogram.items():
            index = vocabulary.get(color)
            if index is not None:
                columns.append(index)
                values.append(count)
        row_ptr.append(len(values))
    return csr_matrix(
        (np.asarray(values, dtype=np.float64), columns, row_ptr),
        shape=(len(histograms), len(vocabulary)),
    )


def normalized_similarities(histograms, landmark_histograms) -> torch.Tensor:
    """Compute exact normalized WL similarities to a fixed set of landmarks."""
    vocabulary = {
        color: i for i, color in enumerate(
            sorted({color for histogram in landmark_histograms for color in histogram})
        )
    }
    landmark_matrix = _histogram_matrix(landmark_histograms, vocabulary)
    rows = _histogram_matrix(histograms, vocabulary)
    products = (rows @ landmark_matrix.T).toarray()
    # A row can contain colors absent from the landmark vocabulary. Its
    # self-kernel still includes those counts.
    row_norm = np.sqrt([sum(count ** 2 for count in hist.values()) for hist in histograms])
    denom = row_norm[:, None] * norm(landmark_matrix, axis=1)[None, :]
    similarities = np.divide(products, denom, out=products, where=denom > 0)
    return torch.from_numpy(similarities.clip(0.0, 1.0).astype(np.float32))


def build_hierarchy_artifacts(
    hierarchy_dir: Path,
    output_dir: Path,
    design_ids: list[int],
    row_ids: list[int],
    seed: int,
    basis_path: Path | None = None,
) -> None:
    """Fit on legal config hierarchies or reuse a saved coordinate system."""
    if basis_path is None:
        if len(design_ids) < WL_DIM:
            raise ValueError(f"Need at least {WL_DIM} legal hierarchies to sample prototypes")
        prototype_ids = random.Random(seed).sample(design_ids, WL_DIM)
        reference_ids = design_ids
    else:
        basis = torch.load(basis_path, map_location="cpu", weights_only=True)
        prototype_ids = basis["prototype_config_ids"].tolist()
        basis_has_histograms = "prototype_histograms" in basis
        if basis_has_histograms and (
            basis.get("basis_version") != WL_BASIS_VERSION
            or tuple(basis["subtree_order"]) != SUBTREE_ORDER
        ):
            raise ValueError(f"{basis_path}: incompatible local WL basis")
        if (
            len(prototype_ids) != WL_DIM
            or len(set(prototype_ids)) != WL_DIM
            or basis["num_iterations"] != WL_ITERATIONS
            or basis["initial_label_mode"] != "topology_only"
            or basis.get("max_depth") is not None
        ):
            raise ValueError(f"{basis_path}: incompatible global WL basis")
        reference_ids = row_ids if basis_has_histograms else sorted(set(design_ids + prototype_ids))

    output_positions = {config_id: i for i, config_id in enumerate(row_ids)}
    global_histograms: dict[int, Counter] = {}
    local_histograms: list[list[Counter]] = [
        [Counter() for _ in SUBTREE_ORDER] for _ in row_ids
    ]
    observed_local_variants = [set() for _ in SUBTREE_ORDER]

    for config_id in reference_ids:
        tile = _load_boom_tile(hierarchy_dir / f"config_{config_id}.json")
        global_histograms[config_id] = wl_histogram(tile)
        roots = _local_roots(tile)
        position = output_positions.get(config_id)
        for i, subtree in enumerate(SUBTREE_ORDER):
            if subtree not in roots:
                continue
            histogram = (
                global_histograms[config_id] if subtree == "BoomTile"
                else wl_histogram(roots[subtree])
            )
            if len(observed_local_variants[i]) < 2:
                observed_local_variants[i].add(frozenset(histogram.items()))
            if position is not None:
                local_histograms[position][i] = histogram

    if basis_path is not None and basis_has_histograms:
        landmark_histograms = basis["prototype_histograms"]
        active_local = basis["active_local_subtrees"].bool()
    else:
        landmark_histograms = [dict(global_histograms[config_id]) for config_id in prototype_ids]
        active_local = torch.tensor([len(variants) > 1 for variants in observed_local_variants])

    global_features = normalized_similarities(
        [global_histograms[config_id] for config_id in row_ids], landmark_histograms
    )
    local_features = normalized_similarities(
        [hist for row in local_histograms for hist in row], landmark_histograms
    ).view(len(row_ids), len(SUBTREE_ORDER), WL_DIM)
    local_features[:, ~active_local] = 0.0

    torch.save(local_features, output_dir / "local_hierarchy_embeddings.pt")
    torch.save({
        "embeddings": global_features,
        "config_ids": torch.tensor(row_ids, dtype=torch.long),
        "prototype_config_ids": torch.tensor(prototype_ids, dtype=torch.long),
        "prototype_histograms": landmark_histograms,
        "num_iterations": WL_ITERATIONS,
        "initial_label_mode": "topology_only",
        "max_depth": None,
        "basis_version": WL_BASIS_VERSION,
        "feature_schema": "normalized_wl_prototypes_v1",
        "subtree_order": SUBTREE_ORDER,
        "active_local_subtrees": active_local,
        "param_to_subtree": PARAM_TO_SUBTREE,
    }, output_dir / "system_wl_embeddings.pt")
