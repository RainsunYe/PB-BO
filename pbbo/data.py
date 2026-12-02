"""Read the paper's fixed multimodal inputs and masked PPA targets."""

import hashlib
import json
import pickle
from pathlib import Path

import torch

from .schema import PARAM_ORDER, validate_value_tensors

NODE_FEATURES = ("op_features", "port_features", "bundle_features")
RELATIONS = {
    "op_to_op": (0, 0),
    "op_to_port": (0, 1),
    "op_to_bundle": (0, 2),
    "port_to_port": (1, 1),
    "port_to_bundle": (1, 2),
}
# Column order of the released [configuration, subtree, WL prototype] tensor.
LOCAL_COLUMNS = (9, -1, -1, -1, 5, 9, 4, 8, -1, -1, -1, -1, -1,
                 2, 2, 0, 1, 11, 7, -1, 8, 6, -1, 10, 3, -1)


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fixed_ast(path, count):
    # The builder and the released artifact use trusted local NumPy pickles.
    with path.open("rb") as stream:
        graphs = pickle.load(stream)
    if len(graphs) == 14 and all(isinstance(graph, dict) for graph in graphs):
        return graphs
    if len(graphs) == count and len(graphs[0]) == 14:
        return graphs[0]
    raise ValueError(f"{path} must contain the 14 shared minimum-RTL templates")


class FeatureData:
    def __init__(self, path):
        self.path = path = Path(path)
        self.ids = json.loads((path / "config_id_map.json").read_text())
        n = len(self.ids)
        if not n or len(set(map(str, self.ids))) != n:
            raise ValueError(f"{path} must contain unique configuration IDs")

        text = load_tensor(path / "bert_embeddings.pt").float()
        values = load_tensor(path / "value_data.pt")
        if values["discrete_ids"].dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError(f"{path}: discrete parameter IDs must be integers")
        provenance = path / "feature_metadata.json"
        metadata = json.loads(provenance.read_text()) if provenance.is_file() else {}
        if metadata.get("parameter_order", PARAM_ORDER) != PARAM_ORDER:
            raise ValueError(f"{path}: feature metadata uses a different parameter order")
        vocabulary_path = path / "value_vocab.json"
        recorded_vocab = metadata.get("value_vocab")
        self.value_basis = json.loads(vocabulary_path.read_text()) if vocabulary_path.is_file() else recorded_vocab
        if recorded_vocab is not None and self.value_basis != recorded_vocab:
            raise ValueError(f"{path}: feature metadata and value vocabulary disagree")
        if self.value_basis is not None:
            validate_value_tensors(values, self.value_basis)
        wl = load_tensor(path / "system_wl_embeddings.pt")
        global_wl = wl["embeddings"] if isinstance(wl, dict) else wl
        if isinstance(wl, dict) and "config_ids" in wl:
            if list(map(str, wl["config_ids"].tolist())) != list(map(str, self.ids)):
                raise ValueError(f"Hierarchy and configuration IDs disagree in {path}")
        local_wl = load_tensor(path / "local_hierarchy_embeddings.pt").float()
        if local_wl.shape == (n, 12, 64):
            columns = LOCAL_COLUMNS
            if isinstance(wl, dict) and "param_to_subtree" in wl:
                subtrees = list(wl["subtree_order"])
                mapping = wl["param_to_subtree"]
                columns = tuple(subtrees.index(mapping[name]) if name in mapping else -1
                                for name in PARAM_ORDER)
            local_wl = local_wl[:, columns, :]
            local_wl[:, [index < 0 for index in columns]] = 0

        self.inputs = {
            "text": text, "value_id": values["discrete_ids"].long(),
            "value": torch.cat([values["norm_scalars"], values["log2_scalars"]], dim=-1).float(),
            "local_wl": local_wl, "global_wl": global_wl.float(),
        }
        dimensions = {"text": (n, 26, 128), "value_id": (n, 26), "value": (n, 26, 2),
                      "local_wl": (n, 26, 64), "global_wl": (n, 64)}
        for name, shape in dimensions.items():
            tensor = self.inputs[name]
            if tensor.shape != shape or not torch.isfinite(tensor).all():
                raise ValueError(f"{path}: expected finite {name} features of shape {shape}")

        self.graphs = fixed_ast(path / "module_graphs.pkl", n)
        mask = load_tensor(path / "param_ast_mask.pt")
        self.mask = mask if mask.dtype == torch.bool else mask == 0
        if self.mask.shape != (26, 14) or not self.mask.any(dim=1).all():
            raise ValueError("Every parameter must have at least one of the 14 AST modules")

        digest = hashlib.sha256(self.mask.numpy().tobytes())
        for graph in self.graphs:
            for name in (*NODE_FEATURES, *RELATIONS.keys()):
                if name in graph:
                    tensor = torch.as_tensor(graph[name])
                    digest.update(str((name, tuple(tensor.shape))).encode())
                    digest.update(tensor.contiguous().numpy().tobytes())
        self.signature = {
            "ast": digest.hexdigest(),
            "wl_prototypes": wl["prototype_config_ids"].tolist()
            if isinstance(wl, dict) and "prototype_config_ids" in wl else None,
            "wl_iterations": wl.get("num_iterations") if isinstance(wl, dict) else None,
            "wl_schema": wl.get("feature_schema") if isinstance(wl, dict) else None,
        }
        if isinstance(wl, dict) and "prototype_histograms" in wl:
            basis = {k: wl[k] for k in ("prototype_histograms", "subtree_order", "param_to_subtree")}
            basis["active_local_subtrees"] = wl["active_local_subtrees"].tolist()
            self.signature["hierarchy_basis"] = hashlib.sha256(
                json.dumps(basis, sort_keys=True).encode()).hexdigest()
        text_encoder = metadata.get("text_encoder")
        if text_encoder is not None:
            self.signature["text_encoder"] = text_encoder

        labels_path = path / "ppa_targets.pt"
        self.targets = torch.full((n, 3), torch.nan)
        self.labeled = torch.zeros(n, dtype=torch.bool)
        if labels_path.is_file():
            labels = load_tensor(labels_path)
            self.targets = torch.stack([
                labels["perf"].reshape(n, -1).float().mean(dim=1),
                labels["power"].reshape(n).float(), labels["area"].reshape(n).float(),
            ], dim=1)
            mask_path = path / "ppa_mask.pt"
            valid = torch.isfinite(self.targets).all(dim=1) & (self.targets > 0).all(dim=1)
            if mask_path.is_file():
                self.labeled = load_tensor(mask_path).reshape(n).bool()
                if not valid[self.labeled].all():
                    raise ValueError(f"{path}: measured PPA must be finite and positive")
            else:
                self.labeled = valid

    def validate_parameters(self, row, parameters):
        """Check that candidate parameters match the feature row's legal values."""
        if self.value_basis is None:
            return
        domains = self.value_basis["param_values"]
        offsets = self.value_basis["param_offsets"]
        for name, value_id in zip(PARAM_ORDER, self.inputs["value_id"][row].tolist()):
            expected = domains[name][value_id - offsets[name]]
            actual = parameters.get(name)
            if actual != expected:
                raise ValueError(
                    f"Candidate {self.ids[row]}: CSV {name}={actual}, feature pack expects {expected}"
                )

    def batch(self, rows, device):
        return {key: tensor[rows].to(device) for key, tensor in self.inputs.items()}
