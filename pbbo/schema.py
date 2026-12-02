"""BOOM parameter, benchmark, and objective schema shared by PB-BO tools."""

from typing import Any

import torch


PARAM_ORDER = [
    "fetchWidth", "numFetchBufferEntries", "numRasEntries", "maxBrCount",
    "ICacheWay", "ICacheFetchBytes", "ICacheTLB", "decodeWidth",
    "numRobEntries", "numIntPhysRegisters", "numFpPhysRegisters",
    "numLdqEntries", "numStqEntries", "numDCacheBanks", "DCacheWay",
    "DCacheMSHR", "DCacheTLB", "MemIssueWidth", "MemNumEntries",
    "MemDispatchWidth", "IntIssueWidth", "IntNumEntries",
    "IntDispatchWidth", "FpIssueWidth", "FpNumEntries", "FpDispatchWidth",
]

BENCHMARKS = [
    "Dhrystone", "median", "mm", "multiply", "qsort", "rsort", "spmv",
    "towers", "vvadd",
]
OBJECTIVES = ("ipc", "power", "area")


def validate_value_vocab(vocab: dict[str, Any]) -> None:
    """Check the per-parameter legal-value lists and their global ID offsets."""
    if not isinstance(vocab, dict) or vocab.get("param_order") != PARAM_ORDER:
        raise ValueError("The value vocabulary uses a different parameter order")
    values = vocab.get("param_values")
    offsets = vocab.get("param_offsets")
    if not isinstance(values, dict) or not isinstance(offsets, dict):
        raise ValueError("The value vocabulary requires parameter values and offsets")
    offset = 0
    for param in PARAM_ORDER:
        domain = values.get(param)
        if not isinstance(domain, list) or not domain or any(type(x) is not int for x in domain):
            raise ValueError(f"The value vocabulary requires a nonempty integer list for {param}")
        if domain != sorted(set(domain)) or offsets.get(param) != offset:
            raise ValueError(f"The value vocabulary contains unordered values or invalid IDs for {param}")
        offset += len(domain)
    if vocab.get("total_unique_ids") != offset:
        raise ValueError("The value vocabulary has an invalid total_unique_ids count")


def validate_value_tensors(values: dict[str, torch.Tensor], vocab: dict[str, Any]) -> None:
    """Confirm integer IDs, normalized values and log values share one vocabulary."""
    validate_value_vocab(vocab)
    ids = values["discrete_ids"]
    if ids.ndim != 2 or ids.shape[1] != len(PARAM_ORDER):
        raise ValueError("Parameter IDs must be a configuration-by-parameter matrix")
    norm = values["norm_scalars"]
    log_values = values["log2_scalars"]
    if norm.shape != (*ids.shape, 1) or log_values.shape != (*ids.shape, 1):
        raise ValueError("Normalized and log parameter tensors must match the ID matrix")
    for column, param in enumerate(PARAM_ORDER):
        domain = vocab["param_values"][param]
        index = ids[:, column].long() - vocab["param_offsets"][param]
        if (index < 0).any() or (index >= len(domain)).any():
            raise ValueError(f"Parameter IDs for {param} are outside the value vocabulary")
        current = torch.tensor(domain, dtype=torch.float64)[index]
        min_value, max_value = domain[0], domain[-1]
        expected_norm = (current - min_value) / max(1, max_value - min_value)
        expected_log = current.clamp_min(1).log2()
        if not (torch.allclose(norm[:, column, 0].double(), expected_norm, rtol=1e-6, atol=1e-7)
                and torch.allclose(log_values[:, column, 0].double(), expected_log, rtol=1e-6, atol=1e-7)):
            raise ValueError(f"Parameter tensors for {param} disagree with the value vocabulary")
