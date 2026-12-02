"""Four-stage training with labeled-only regression and calibration."""

import copy
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn import functional as F

from .data import load_tensor
from .model import MeanPredictor, alignment_loss, fit_gps, gp_loss
from .schema import OBJECTIVES


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cpu" and not {"OMP_NUM_THREADS", "MKL_NUM_THREADS"} & os.environ.keys():
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    return device


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def metrics(pred, target):
    pred, target = pred.detach().cpu().numpy(), target.detach().cpu().numpy()
    report = {}
    for index, name in enumerate(OBJECTIVES):
        x, y = pred[:, index], target[:, index]
        x_rank, y_rank = rankdata(x), rankdata(y)
        rank = (float(np.corrcoef(x_rank, y_rank)[0, 1])
                if x_rank.min() < x_rank.max() and y_rank.min() < y_rank.max() else None)
        report[name] = {
            "mape_pct": float(np.abs((x - y) / y).mean() * 100),
            "spearman": rank,
        }
    return report


def rank_score(report):
    return np.mean([report[name]["spearman"] if report[name]["spearman"] is not None else -1.0
                    for name in OBJECTIVES])


def chunks(rows, size, rng=None):
    if rng is not None:
        rows = rows[torch.randperm(len(rows), generator=rng)]
    return rows.split(size)


def fit_stage(stage, model, data, pool, labeled, monitor, scale, epochs, batch_size,
              rng, device, alignment_weight, temperature):
    learning_rate = {"alignment": 1e-3, "warmup": 1e-3, "joint": 1e-4}[stage]
    alignment_names = {"ast", "ast_value_effect", "text_value", "query", "key", "value"}
    for name, param in model.named_parameters():
        in_alignment = name.split(".")[0] in alignment_names
        param.requires_grad_(stage == "joint" or (in_alignment == (stage == "alignment")))
    params = [param for param in model.parameters() if param.requires_grad]
    opt = torch.optim.AdamW(params, lr=learning_rate)
    label_mean, label_std = scale
    best_state, best_rank = None, -np.inf
    log = []
    for epoch in range(epochs):
        model.train()
        ast_cache = model.ast().detach() if stage == "warmup" else None
        rows = labeled if stage == "warmup" else pool
        size = min(batch_size, 16) if stage == "warmup" else batch_size
        groups = list(chunks(rows, size, rng))
        label_groups = []
        if stage == "joint":
            label_size = min(len(labeled), max(8, int(np.ceil(len(labeled) / len(groups)))))
            label_groups = list(chunks(labeled, label_size, rng))

        total_loss = 0.0
        for batch_index, batch_rows in enumerate(groups):
            opt.zero_grad(set_to_none=True)
            ast = ast_cache if ast_cache is not None else model.ast()
            if stage == "joint":
                # Balance supervised updates despite the scarce labels. Align on the
                # original uniformly shuffled subset, excluding oversampled rows.
                extra = label_groups[batch_index % len(label_groups)]
                batch = data.batch(torch.cat([batch_rows, extra]), device)
            else:
                batch = data.batch(batch_rows, device)
            text, graph = model.align(batch, ast)
            loss = text.new_zeros(())
            if stage != "warmup":
                n = len(batch_rows)
                loss = alignment_loss(text[:n], graph[:n], batch["value_id"][:n], temperature)
            if stage != "alignment":
                label_slice = slice(len(batch_rows), None) if stage == "joint" else slice(None)
                label_rows = extra if stage == "joint" else batch_rows
                regression_batch = {k: v[label_slice] for k, v in batch.items()}
                pred, _ = model.task_outputs(model.fuse(
                    regression_batch, text[label_slice], graph[label_slice]))
                truth = (data.targets[label_rows].to(device) - label_mean) / label_std
                loss = F.mse_loss(pred, truth, reduction="sum") / len(label_rows) + alignment_weight * loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{stage} produced a non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total_loss += loss.detach().item()

        entry = {"stage": stage, "epoch": epoch + 1, "loss": total_loss / len(groups)}
        if stage != "alignment":
            predicted, _ = encode(model, data, monitor, batch_size, device)
            score = metrics(predicted * label_std + label_mean, data.targets[monitor])
            rank = rank_score(score)
            entry["rank"] = float(rank)
            if rank >= best_rank:
                best_rank, best_state = rank, copy.deepcopy(model.state_dict())
        print(json.dumps(entry), flush=True)
        log.append(entry)
        if stage == "alignment" and entry["loss"] <= 1e-3:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return log


@torch.no_grad()
def encode(model, data, rows, batch_size, device):
    if len(rows) == 0:
        raise ValueError("Prediction requires at least one configuration")
    model.eval()
    ast = model.ast()
    predictions, task_features = [], [[], [], []]
    for batch in chunks(rows, batch_size):
        values, features = model(data.batch(batch, device), ast)
        predictions.append(values)
        for storage, latent in zip(task_features, features):
            storage.append(latent)
    return torch.cat(predictions), [torch.cat(storage) for storage in task_features]


@torch.no_grad()
def shared_features(model, data, rows, batch_size, device):
    model.eval()
    ast = model.ast()
    result = []
    for rows_batch in chunks(rows, batch_size):
        batch = data.batch(rows_batch, device)
        result.append(model.fuse(batch, *model.align(batch, ast)))
    return torch.cat(result)


def calibrate(model, data, labeled, monitor, scale, epochs, steps, batch_size, device):
    label_mean, label_std = scale
    shared = shared_features(model, data, labeled, batch_size, device)
    monitored = shared_features(model, data, monitor, batch_size, device)
    y = (data.targets[labeled].to(device) - label_mean) / label_std
    with torch.no_grad():
        initial = [encoder(shared) for encoder in model.encoders]
    gps = fit_gps(initial, y, steps=0)
    opt = torch.optim.AdamW([*model.encoders.parameters(), *gps.parameters()], lr=5e-4)
    best, best_score = None, -np.inf
    history = []
    for epoch in range(epochs):
        gps.train()
        opt.zero_grad(set_to_none=True)
        features = [encoder(shared) for encoder in model.encoders]
        loss = gp_loss(gps, features, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("GP calibration produced a non-finite marginal likelihood")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.encoders.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            predicted, _ = model.task_outputs(monitored)
            report = metrics(predicted * label_std + label_mean, data.targets[monitor])
        score = rank_score(report)
        if score >= best_score:
            best = copy.deepcopy(model.encoders.state_dict()), copy.deepcopy(gps.state_dict())
            best_score = score
        entry = {"stage": "calibration", "epoch": epoch + 1,
                 "loss": loss.item(), "rank": float(score)}
        print(json.dumps(entry), flush=True)
        history.append(entry)
    if best is not None:
        model.encoders.load_state_dict(best[0])
        gps.load_state_dict(best[1])
    with torch.no_grad():
        features = [encoder(shared) for encoder in model.encoders]
    gps = fit_gps(features, y, steps=steps, states=gps.state_dict())
    return gps, features, y, history


def _fit_four_stages(data, args, labeled, monitor, pool, device, rng):
    measured = data.targets[labeled].to(device)
    std = measured.std(dim=0, unbiased=False)
    scale = measured.mean(dim=0), torch.where(std > 0, std, 1.0)
    model = MeanPredictor(data, args.latent_dim).to(device)
    logs = []
    for stage, epochs in zip(("alignment", "warmup", "joint"), args.epochs[:3]):
        logs.extend(fit_stage(stage, model, data, pool, labeled, monitor, scale, epochs,
                              args.batch_size, rng, device, args.alignment_weight, args.temperature))
    gps, features, y, stage_four = calibrate(model, data, labeled, monitor, scale, args.epochs[3],
                                             args.gp_steps, args.batch_size, device)
    logs.extend(stage_four)
    return model, gps, features, y, scale, logs


@torch.no_grad()
def _predictive_variance(gps, features):
    return torch.stack([gp.likelihood(gp(x.double())).variance for gp, x in zip(gps, features)], dim=1)


def train(data, args):
    device = choose_device(args.device)
    rng = torch.Generator().manual_seed(args.seed)
    labeled = torch.where(data.labeled)[0]
    if len(labeled) < args.validation_size + 4 or args.validation_size == 1:
        raise ValueError("Keep at least four training labels and use zero or at least two validation labels")
    if args.labeled_limit is not None:
        if args.labeled_limit < args.validation_size + 4 or args.labeled_limit > len(labeled):
            raise ValueError("--labeled-limit must fit the measured labels and validation size")
        labeled = labeled[torch.randperm(len(labeled), generator=rng)[:args.labeled_limit]]
    labeled = labeled[torch.randperm(len(labeled), generator=rng)]
    monitor = labeled[:args.validation_size] if args.validation_size else labeled
    labeled = labeled[args.validation_size:]
    pool = torch.arange(len(data.ids))
    if args.validation_size:
        pool = pool[~torch.isin(pool, monitor)]

    torch.manual_seed(args.seed)
    model, gps, features, y, scale, logs = _fit_four_stages(
        data, args, labeled, monitor, pool, device, rng)
    prediction, _ = encode(model, data, monitor, args.batch_size, device)
    report = metrics(prediction * scale[1] + scale[0], data.targets[monitor])
    checkpoint = {
        "version": 2, "feature_signature": data.signature, "latent_dim": args.latent_dim,
        "value_basis": getattr(data, "value_basis", None),
        "mean_model": model.state_dict(), "normalizer": [x.cpu() for x in scale],
        "gp_state": gps.state_dict(), "gp_features": [x.cpu() for x in features], "gp_targets": y.cpu(),
        "training_ids": [data.ids[i] for i in labeled],
        "validation_ids": [data.ids[i] for i in monitor] if args.validation_size else [],
        "alignment_ids": [data.ids[i] for i in pool],
        "seed": args.seed, "monitor": "validation" if args.validation_size else "training",
        "monitor_metrics": report, "history": logs,
    }
    atomic_save(checkpoint, args.checkpoint)
    print(json.dumps({"checkpoint": str(args.checkpoint), "monitor": checkpoint["monitor"],
                      "metrics": report}), flush=True)


class Surrogate:
    """Update MLP prediction heads and refit exact GPs on observed task features."""

    def __init__(self, checkpoint, data, device):
        self.device = device
        payload = load_tensor(checkpoint)
        if payload.get("version") != 2:
            raise ValueError("Expected a training checkpoint from the PB-BO CLI")
        if payload["feature_signature"] != data.signature:
            raise ValueError("Training and candidate packs must use the same text, AST and WL feature basis")
        train_values = payload.get("value_basis")
        candidate_values = getattr(data, "value_basis", None)
        if train_values is not None and candidate_values is not None and train_values != candidate_values:
            raise ValueError("Training and candidate packs must use the same parameter value vocabulary")
        self.model = MeanPredictor(data, payload["latent_dim"]).to(device)
        self.model.load_state_dict(payload["mean_model"])
        self.model.eval()
        self.base_decoders = copy.deepcopy(self.model.decoders.state_dict())
        self.mean, self.std = [x.to(device) for x in payload["normalizer"]]
        self.reference_features = [x.to(device) for x in payload["gp_features"]]
        self.reference_targets = payload["gp_targets"].to(device)
        self.training_ids = set(map(str, payload["training_ids"]))
        self.validation_ids = set(map(str, payload["validation_ids"]))
        alignment_ids = payload.get("alignment_ids")
        self.alignment_ids = None if alignment_ids is None else set(map(str, alignment_ids))
        self.gps = fit_gps(self.reference_features, self.reference_targets, 0, payload["gp_state"])

    def update_mean_heads(self, features, targets, steps=50, lr=5e-3, weight_decay=1e-4):
        """Refit MLP task prediction heads jointly on training reference and observed BO features."""
        self.model.decoders.load_state_dict(self.base_decoders)
        self.model.eval()
        all_features = [
            torch.cat([base, current.detach().to(self.device)])
            for base, current in zip(self.reference_features, features)
        ]
        all_targets = torch.cat([
            self.reference_targets,
            (targets.to(self.device) - self.mean) / self.std,
        ])
        optimizer = torch.optim.AdamW(self.model.decoders.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            prediction = torch.cat([head(x) for head, x in zip(self.model.decoders, all_features)], dim=-1)
            loss = F.mse_loss(prediction, all_targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Surrogate head update produced a non-finite loss")
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def predict_normalized_means(self, features):
        return torch.cat([head(x.to(self.device)) for head, x in zip(self.model.decoders, features)], dim=-1)

    def refit(self, features, targets, steps):
        all_features = [torch.cat([base, current]) for base, current in zip(self.reference_features, features)]
        all_targets = torch.cat([self.reference_targets, (targets.to(self.device) - self.mean) / self.std])
        self.gps = fit_gps(all_features, all_targets, steps, self.gps.state_dict())

    @torch.no_grad()
    def stddev(self, features):
        variance = _predictive_variance(self.gps, features)
        return variance.clamp_min(0).sqrt() * self.std

    @torch.no_grad()
    def predictive_covariances(self, features):
        """Return the observation posterior covariance per normalized PPA objective."""
        return torch.stack([gp.likelihood(gp(x.double())).covariance_matrix
                            for gp, x in zip(self.gps, features)])


def evaluate(data, args):
    device = choose_device(args.device)
    surrogate = Surrogate(args.checkpoint, data, device)
    excluded = surrogate.training_ids
    if args.unseen_designs_only:
        if surrogate.alignment_ids is None:
            raise ValueError("This checkpoint lacks alignment IDs. Retrain to select fully unseen designs.")
        excluded = excluded | surrogate.alignment_ids | surrogate.validation_ids
    rows = torch.tensor([i for i in torch.where(data.labeled)[0].tolist()
                         if str(data.ids[i]) not in excluded], dtype=torch.long)
    if len(rows) < 2:
        raise ValueError("Evaluation needs at least two labeled designs outside surrogate training")
    normalized, features = encode(surrogate.model, data, rows, args.batch_size, device)
    mean = normalized * surrogate.std + surrogate.mean
    feature_rows = torch.arange(len(rows))
    posterior_std = torch.cat([
        surrogate.stddev([x[index] for x in features])
        for index in chunks(feature_rows, args.batch_size)
    ])
    truth = data.targets[rows]
    result = metrics(mean, truth)
    cover = ((mean - truth.to(device)).abs() <= 1.6448536269514722 * posterior_std).float().mean(dim=0)
    for name, observed in zip(OBJECTIVES, cover.tolist()):
        result[name]["coverage_90_pct"] = observed * 100
    validation_count = sum(str(data.ids[i]) in surrogate.validation_ids for i in rows)
    alignment_count = (None if surrogate.alignment_ids is None else
                       sum(str(data.ids[i]) in surrogate.alignment_ids for i in rows))
    print(json.dumps({"evaluated": len(rows), "checkpoint_validation_rows": validation_count,
                      "alignment_seen_rows": alignment_count,
                      "metrics": result}, indent=2))
