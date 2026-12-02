"""Minimum-configuration RTL AST templates and the paper's attention prior."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from pbbo.schema import PARAM_ORDER


MODULE_ORDER = (
    "BoomCore", "BoomFrontend", "BoomMSHRFile", "BoomNonBlockingDCache",
    "BoomRAS", "BranchMaskGenerationLogic", "FetchBuffer", "FpPipeline",
    "ITLB", "IssueUnitCollapsing", "LSU", "NBDTLB", "RenameStage", "Rob",
)

# Reviewed parameter-to-module associations from the paper's design-space table.
PARAMETER_MODULES = {
    "fetchWidth": ("BoomCore", "BoomFrontend", "FetchBuffer"),
    "numFetchBufferEntries": ("FetchBuffer",),
    "numRasEntries": ("BoomFrontend", "BoomRAS"),
    "maxBrCount": ("BranchMaskGenerationLogic",),
    "ICacheWay": ("ITLB",),
    "ICacheFetchBytes": ("BoomCore", "BoomFrontend", "FetchBuffer"),
    "ICacheTLB": ("ITLB",),
    "decodeWidth": ("BoomCore", "FetchBuffer", "LSU", "RenameStage", "Rob"),
    "numRobEntries": ("Rob",),
    "numIntPhysRegisters": ("RenameStage",),
    "numFpPhysRegisters": ("FpPipeline", "RenameStage"),
    "numLdqEntries": ("LSU",),
    "numStqEntries": ("LSU",),
    "numDCacheBanks": ("BoomNonBlockingDCache",),
    "DCacheWay": ("BoomMSHRFile", "BoomNonBlockingDCache"),
    "DCacheMSHR": ("BoomMSHRFile",),
    "DCacheTLB": ("NBDTLB",),
    "MemIssueWidth": (
        "BoomMSHRFile", "BoomNonBlockingDCache", "FpPipeline", "ITLB",
        "IssueUnitCollapsing", "LSU", "NBDTLB", "Rob",
    ),
    "MemNumEntries": ("IssueUnitCollapsing",),
    "MemDispatchWidth": ("BoomCore", "IssueUnitCollapsing"),
    "IntIssueWidth": ("IssueUnitCollapsing",),
    "IntNumEntries": ("IssueUnitCollapsing",),
    "IntDispatchWidth": ("BoomCore", "IssueUnitCollapsing"),
    "FpIssueWidth": ("FpPipeline", "IssueUnitCollapsing"),
    "FpNumEntries": ("IssueUnitCollapsing",),
    "FpDispatchWidth": ("BoomCore", "FpPipeline", "IssueUnitCollapsing"),
}
PORT_TYPES = (
    "Decl", "Identifier", "IntConst", "Lvalue", "Pointer", "Rvalue", "Sens", "SensList",
)
OPERATOR_TYPES = (
    "Always", "And", "Assign", "Block", "Concat", "Cond", "Eq", "IfStatement",
    "Lor", "Minus", "ModuleDef", "NonblockingSubstitution", "NotEq", "Or",
    "Partselect", "Plus", "Repeat", "Times", "Uand", "Unot", "Uor",
)
BUNDLE_FEATURES = (
    "signal_count", "total_width", "avg_width", "max_width", "min_width", "field_count",
)


def paper_attention_mask() -> torch.Tensor:
    return torch.tensor([
        [0.0 if module in PARAMETER_MODULES[param] else -torch.inf for module in MODULE_ORDER]
        for param in PARAM_ORDER
    ], dtype=torch.float32)


def _node_features(nodes, vocabulary):
    features = np.zeros((max(1, len(nodes)), len(vocabulary)), dtype=np.float32)
    for index, node in enumerate(nodes):
        features[index, vocabulary[node["ast_type"]]] = 1.0
    return features


def _bundle_matrix(nodes):
    rows = [[node[field] for field in BUNDLE_FEATURES] for node in nodes]
    matrix = np.asarray(rows, dtype=np.float32).reshape(-1, len(BUNDLE_FEATURES))
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Bundle signal counts and widths must be finite and nonnegative")
    return matrix


def _convert_graph(graph, bundle_mean, bundle_scale):
    port_vocab = {name: i for i, name in enumerate(PORT_TYPES)}
    op_vocab = {name: i for i, name in enumerate(OPERATOR_TYPES)}
    nodes = {"op": [], "port": [], "bundle": []}
    node_indices = {}
    for node in graph["nodes"]:
        if node["type"] == "bundle":
            category = "bundle"
        elif node["type"] == "ast" and node["ast_type"] in port_vocab:
            category = "port"
        elif node["type"] == "ast" and node["ast_type"] in op_vocab:
            category = "op"
        else:
            raise ValueError(f"{graph['module']}: unsupported AST node {node}")
        if node["id"] in node_indices:
            raise ValueError(f"{graph['module']}: duplicate node {node['id']}")
        node_indices[node["id"]] = (category, len(nodes[category]))
        nodes[category].append(node)

    edges = {
        "op_to_op": [], "op_to_port": [], "port_to_port": [],
        "port_to_bundle": [], "op_to_bundle": [],
    }
    for edge in graph["edges"]:
        source_type, source = node_indices[edge["src"]]
        target_type, target = node_indices[edge["dst"]]
        if edge["etype"] == "child":
            # HGCN message passing uses both directions. Put cross-type edges
            # in its canonical op-to-port relation without discarding a link.
            if (source_type, target_type) == ("port", "op"):
                source_type, target_type = target_type, source_type
                source, target = target, source
            relation = f"{source_type}_to_{target_type}"
            if "bundle" in relation:
                raise ValueError(f"{graph['module']}: invalid parent-child relation {edge}")
        elif edge["etype"] == "in_bundle" and target_type == "bundle" and source_type != "bundle":
            relation = f"{source_type}_to_bundle"
        else:
            raise ValueError(f"{graph['module']}: unsupported AST relation {edge}")
        edges[relation].append((source, target))

    bundle = _bundle_matrix(nodes["bundle"])
    if len(bundle):
        bundle = (np.log1p(bundle) - bundle_mean) / bundle_scale
    else:
        bundle = np.zeros((1, len(BUNDLE_FEATURES)), dtype=np.float32)

    return {
        "op_features": _node_features(nodes["op"], op_vocab),
        "port_features": _node_features(nodes["port"], port_vocab),
        "bundle_features": bundle,
        **{name: np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T
           for name, pairs in edges.items()},
    }


def build_ast_artifacts(ast_dir: Path, output_dir: Path, row_count: int) -> None:
    graphs = []
    for module in MODULE_ORDER:
        path = ast_dir / f"{module}_ast" / "out_graph" / "extracted_hetero_graph.json"
        graph = json.loads(path.read_text(encoding="utf-8"))
        if graph["module"] != module:
            raise ValueError(f"{path}: expected module {module}")
        graphs.append(graph)
    all_bundle_nodes = [
        node for graph in graphs for node in graph["nodes"] if node["type"] == "bundle"
    ]
    bundles = np.log1p(_bundle_matrix(all_bundle_nodes))
    bundle_mean = bundles.mean(axis=0)
    bundle_scale = bundles.std(axis=0)
    bundle_scale[bundle_scale < 1e-6] = 1.0
    templates = [_convert_graph(graph, bundle_mean, bundle_scale) for graph in graphs]

    # Pickle retains shared references to a single template library.
    with (output_dir / "module_graphs.pkl").open("wb") as stream:
        pickle.dump([templates] * row_count, stream, protocol=pickle.HIGHEST_PROTOCOL)
    torch.save(paper_attention_mask(), output_dir / "param_ast_mask.pt")
    metadata = {
        "module_order": MODULE_ORDER,
        "param_order": PARAM_ORDER,
        "param_to_modules": PARAMETER_MODULES,
        "operator_types": OPERATOR_TYPES,
        "port_types": PORT_TYPES,
        "bundle_features": BUNDLE_FEATURES,
        "bundle_transform": "log1p_then_zscore",
        "bundle_mean": bundle_mean.tolist(),
        "bundle_scale": bundle_scale.tolist(),
    }
    (output_dir / "ast_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
