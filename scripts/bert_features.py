"""Domain-adapted BERT features for the paper's text modality."""

from __future__ import annotations

import re
from pathlib import Path

import torch

from pbbo.schema import PARAM_ORDER


BOTTLENECK_DIM = 128
ADAPTER_NAME = "hw_mlm_adapter"


def _load_description_map(path: Path) -> dict[tuple[str, int], str]:
    pattern = re.compile(r"^\s*When\s+(\w+)\s+is\s+(-?\d+)\s*,", re.IGNORECASE)
    descriptions = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            match = pattern.match(line)
            if not match:
                continue
            key = (match.group(1).casefold(), int(match.group(2)))
            if key in descriptions and descriptions[key] != line:
                raise ValueError(f"{path}: conflicting descriptions for {key}")
            descriptions[key] = line
    return descriptions


def find_adapter_bottleneck(bert: torch.nn.Module) -> torch.nn.Module:
    """Return the active final layer's down projection and activation."""
    matches = [
        module
        for name, module in bert.encoder.layer[-1].named_modules()
        if name.endswith(f"adapters.{ADAPTER_NAME}.adapter_down")
        and any(
            isinstance(layer, torch.nn.Linear)
            and layer.out_features == BOTTLENECK_DIM
            for layer in module.modules()
        )
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {BOTTLENECK_DIM}-dimensional {ADAPTER_NAME} bottleneck "
            f"in the final BERT layer, found {len(matches)}"
        )
    return matches[0]


def build_bert_embeddings(
    records: list[dict[str, str]],
    base_model: str,
    adapter_dir: Path,
    prompt_path: Path,
    device_name: str,
    seed: int,
    batch_size: int = 32,
) -> torch.Tensor:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    try:
        import adapters
    except ImportError as error:
        raise RuntimeError(
            "The adapters package is required; install requirements-data.txt"
        ) from error

    if batch_size < 1:
        raise ValueError("BERT batch_size must be positive")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    descriptions = _load_description_map(prompt_path)
    row_keys = [
        [(param.casefold(), int(record[param])) for param in PARAM_ORDER]
        for record in records
    ]
    unique_keys = sorted({key for row in row_keys for key in row})
    missing = [key for key in unique_keys if key not in descriptions]
    if missing:
        raise ValueError(f"{prompt_path}: missing parameter/value descriptions: {missing}")
    texts = [descriptions[key] for key in unique_keys]

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForMaskedLM.from_pretrained(base_model)
        adapters.init(model)
        model.load_adapter(str(adapter_dir), load_as=ADAPTER_NAME, set_active=True)
    bert = model.bert.to(device).eval()

    vectors: list[torch.Tensor] = []

    def capture(_module, _inputs, output):
        vectors.append(output[:, 0, :].cpu())

    with torch.inference_mode():
        hook = find_adapter_bottleneck(bert).register_forward_hook(capture)
        try:
            for start in range(0, len(texts), batch_size):
                encodings = tokenizer(
                    texts[start:start + batch_size],
                    max_length=128,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                bert(**encodings.to(device))
        finally:
            hook.remove()

    table = torch.cat(vectors).float()
    if table.shape != (len(unique_keys), BOTTLENECK_DIM) or not table.isfinite().all():
        raise RuntimeError("BERT produced invalid bottleneck features")
    key_indices = {key: index for index, key in enumerate(unique_keys)}
    indices = torch.tensor([[key_indices[key] for key in row] for row in row_keys])
    return table[indices]
