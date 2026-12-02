"""Adapt a frozen BERT with hardware MLM and parameter-description contrastive loss."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Support both direct script execution and the package entry point.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "scripts"

from .bert_features import (
    ADAPTER_NAME,
    BOTTLENECK_DIM,
    _load_description_map,
    find_adapter_bottleneck,
)


ASSETS = Path(__file__).resolve().parents[1] / "data" / "bert"
DESCRIPTION_LENGTH = 128


def read_corpus(paths):
    paragraphs = {}
    for path in paths:
        lines = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    lines.append(line.strip())
                elif lines:
                    paragraphs.setdefault(" ".join(lines), None)
                    lines.clear()
        if lines:
            paragraphs.setdefault(" ".join(lines), None)
    return list(paragraphs)


def tokenize_corpus(tokenizer, paragraphs, max_length):
    windows = []
    for start in range(0, len(paragraphs), 512):
        encoded = tokenizer(
            paragraphs[start:start + 512],
            max_length=max_length,
            truncation=True,
            return_overflowing_tokens=True,
            return_special_tokens_mask=True,
        )
        for ids, special in zip(encoded["input_ids"], encoded["special_tokens_mask"]):
            if not all(special):
                windows.append({"input_ids": ids, "special_tokens_mask": special})
    if not windows:
        raise ValueError("Hardware corpus split has no usable tokens")
    return windows


def description_loader(path, tokenizer, batch_size, generator):
    descriptions = sorted(_load_description_map(path).items())
    names = sorted({key[0] for key, _ in descriptions})
    parameters = {name: index for index, name in enumerate(names)}
    if len(parameters) < 2:
        raise ValueError("Contrastive training requires descriptions of at least two parameters")
    encoded = tokenizer(
        [text for _, text in descriptions], max_length=DESCRIPTION_LENGTH, truncation=True,
    )["input_ids"]
    examples = [
        (parameters[key[0]], {"input_ids": ids})
        for (key, _), ids in zip(descriptions, encoded)
    ]

    def collate(batch):
        parameter_ids, tokens = zip(*batch)
        return tokenizer.pad(list(tokens), padding=True, return_tensors="pt"), torch.tensor(parameter_ids)

    return DataLoader(
        examples, batch_size=min(batch_size, len(examples)), shuffle=True,
        drop_last=True, collate_fn=collate, generator=generator,
    )


def description_contrastive_loss(first, second, parameters, temperature):
    first = F.normalize(first.float(), dim=-1)
    second = F.normalize(second.float(), dim=-1)
    logits = first @ second.T / temperature
    index = torch.arange(parameters.numel(), device=parameters.device)
    diagonal = index[:, None] == index[None, :]
    negatives = parameters[:, None] != parameters[None, :]
    logits = logits.masked_fill(~(diagonal | negatives), -torch.inf)
    return (F.cross_entropy(logits, index) + F.cross_entropy(logits.T, index)) / 2


def contrastive_loss(bert, bottleneck, batch, device, temperature):
    tokens, parameters = batch
    views = {name: torch.cat((value, value)).to(device) for name, value in tokens.items()}
    activations = []
    with bottleneck.register_forward_hook(
        lambda _module, _inputs, output: activations.append(output[:, 0, :])
    ):
        bert(**views)
    first, second = activations[0].chunk(2)
    return description_contrastive_loss(first, second, parameters.to(device), temperature)


def masked_lm_loss(model, batch, device):
    labels = batch.pop("labels")
    selected = labels.ne(-100)
    count = int(selected.sum())
    if count == 0:
        return None, 0
    tokens = {name: value.to(device) for name, value in batch.items()}
    hidden = model.bert(**tokens).last_hidden_state
    logits = model.cls(hidden[selected.to(device)]).float()
    return F.cross_entropy(logits, labels[selected].to(device)), count


def precision(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def validation_mlm(model, loader, device, seed):
    model.eval()
    total = 0.0
    tokens = 0
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for batch in loader:
            with precision(device):
                loss, count = masked_lm_loss(model, batch, device)
            if count:
                total += float(loss) * count
                tokens += count
    if not tokens:
        raise ValueError("Validation corpus contains no sampled MLM tokens")
    return total / tokens


def train(args):
    import adapters
    from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling
    from transformers import get_cosine_schedule_with_warmup

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"Adapter destination already contains files: {args.output_dir}")

    torch.manual_seed(args.seed)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForMaskedLM.from_pretrained(args.base_model)
    if model.config.model_type != "bert" or args.max_length > model.config.max_position_embeddings:
        raise ValueError("Use a BERT masked-LM base model and a supported sequence length")
    adapters.init(model)
    if args.init_adapter:
        model.load_adapter(str(args.init_adapter), load_as=ADAPTER_NAME, set_active=True, with_head=False)
    else:
        config = adapters.BnConfig(
            mh_adapter=False, output_adapter=True, non_linearity="gelu",
            reduction_factor=model.config.hidden_size / BOTTLENECK_DIM,
        )
        model.add_adapter(ADAPTER_NAME, config=config, set_active=True)
    model.train_adapter(ADAPTER_NAME)
    model.cls.requires_grad_(False)
    model.to(device)
    bottleneck = find_adapter_bottleneck(model.bert)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)

    paragraphs = read_corpus(args.corpus)
    if len(paragraphs) < 2:
        raise ValueError("Hardware corpus must contain at least two distinct paragraphs")
    random.Random(args.seed).shuffle(paragraphs)
    held_out = max(1, round(len(paragraphs) * args.validation_fraction))
    held_out = min(held_out, len(paragraphs) - 1)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=args.mask_probability)
    generator = torch.Generator().manual_seed(args.seed)
    training = DataLoader(
        tokenize_corpus(tokenizer, paragraphs[held_out:], args.max_length),
        batch_size=args.batch_size, shuffle=True, collate_fn=collator, generator=generator,
    )
    validation = DataLoader(
        tokenize_corpus(tokenizer, paragraphs[:held_out], args.max_length),
        batch_size=args.batch_size, collate_fn=collator,
    )
    descriptions = description_loader(args.descriptions, tokenizer, args.contrastive_batch_size, generator)
    budget = args.epochs * len(training)
    if args.max_steps is not None:
        budget = min(budget, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.05 * budget), num_training_steps=budget,
    )
    print(f"{device}: {len(training.dataset)} training windows and {len(validation.dataset)} validation windows", flush=True)
    initial = validation_mlm(model, validation, device, args.seed + 1)
    print(f"Initial validation MLM loss {initial:.5f}", flush=True)
    history = []
    best_loss = math.inf
    best_state = None
    step = 0
    description_batches = iter(descriptions)
    for epoch in range(1, args.epochs + 1):
        model.train()
        mlm_sum = contrastive_sum = 0.0
        start_step = step
        for batch in training:
            optimizer.zero_grad(set_to_none=True)
            with precision(device):
                mlm, count = masked_lm_loss(model, batch, device)
            if not count:
                continue
            # Backpropagate separately so MLM activations are released before the two views.
            mlm.backward()
            description_batch = next(description_batches, None)
            if description_batch is None:
                description_batches = iter(descriptions)
                description_batch = next(description_batches)
            with precision(device):
                contrastive = contrastive_loss(model.bert, bottleneck, description_batch, device, args.temperature)
            (args.contrastive_weight * contrastive).backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            mlm_sum += float(mlm.detach())
            contrastive_sum += float(contrastive.detach())
            if step == budget:
                break
        if step == start_step:
            raise RuntimeError("No optimizer steps ran in the current epoch")
        metrics = {
            "epoch": epoch, "steps": step,
            "training_mlm_loss": mlm_sum / (step - start_step),
            "training_contrastive_loss": contrastive_sum / (step - start_step),
            "validation_mlm_loss": validation_mlm(model, validation, device, args.seed + 1),
        }
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if metrics["validation_mlm_loss"] < best_loss:
            best_loss = metrics["validation_mlm_loss"]
            best_state = [parameter.detach().cpu().clone() for parameter in trainable]
            best_epoch = epoch
        if step == budget:
            break

    if best_state is None:
        raise RuntimeError("Training produced no finite validation checkpoint")
    with torch.no_grad():
        for parameter, saved in zip(trainable, best_state):
            parameter.copy_(saved)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_adapter(str(args.output_dir), ADAPTER_NAME, with_head=False)
    report = {
        "arguments": vars(args), "selected_epoch": best_epoch,
        "initial_validation_mlm_loss": initial, "epochs": history,
    }
    (args.output_dir / "training.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="bert-base-uncased")
    parser.add_argument(
        "--corpus", type=Path, nargs="+", required=True,
    )
    parser.add_argument("--descriptions", type=Path, default=ASSETS / "prompt" / "param_value_description.txt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--contrastive-batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--mask-probability", type=float, default=0.15)
    parser.add_argument("--contrastive-weight", type=float, default=0.5)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int, help="Stop after this many optimizer steps")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.contrastive_batch_size < 2 or args.max_length < 3:
        parser.error("epochs and batch size must be positive, contrastive batch size at least 2, and length at least 3")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if not all(math.isfinite(value) and value > 0 for value in (args.learning_rate, args.temperature, args.contrastive_weight)):
        parser.error("learning rate, temperature, and contrastive weight must be positive and finite")
    if not (0 < args.mask_probability < 1 and 0 < args.validation_fraction < 1):
        parser.error("mask probability and validation fraction must be between 0 and 1")
    train(args)


if __name__ == "__main__":
    main()
