"""Offline Algorithm 1: EHVI, bottleneck reranking and observed GP updates."""

import csv
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from botorch.utils.multi_objective.box_decompositions import FastNondominatedPartitioning
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated

from .bottleneck.paper_reranker import BottleneckReranker, load_hpm_records
from .bottleneck.provider import OpenAICompatibleScorer
from .joint_forecast import forecast_batches
from .schema import PARAM_ORDER
from .training import Surrogate, choose_device, chunks, encode


def _gaussian_excess(mean, std, boundary):
    """E[(Y - boundary)+] for a normal variate, including infinite upper bounds."""
    bounded = torch.isfinite(boundary)
    delta = mean - torch.where(bounded, boundary, 0.0)
    z = delta / std.clamp_min(1e-12)
    value = std * torch.exp(-0.5 * z.square()) / math.sqrt(2 * math.pi) + delta * torch.special.ndtr(z)
    return torch.where(bounded, value, 0.0)


def expected_hypervolume_improvement(mean, std, observed, ref):
    """Exact single-candidate EHVI under three independent Gaussian objectives."""
    partition = FastNondominatedPartitioning(ref_point=ref, Y=observed)
    lower, upper = partition.get_hypercell_bounds()
    mean, std = mean[:, None, :], std[:, None, :]
    sides = (_gaussian_excess(mean, std, lower) - _gaussian_excess(mean, std, upper)).clamp_min(0)
    return sides.prod(dim=-1).sum(dim=-1)


def _positive_improvement_probability(mean, std, observed, ref):
    """Mass in the disjoint, undominated cells of the current Pareto partition."""
    partition = FastNondominatedPartitioning(ref_point=ref, Y=observed)
    lower, upper = partition.get_hypercell_bounds()
    mean, std = mean[:, None, :], std[:, None, :]
    safe_std = std.clamp_min(torch.finfo(std.dtype).tiny)
    low, high = (lower - mean) / safe_std, (upper - mean) / safe_std

    def cdf(z):
        return 0.5 * torch.special.erfc(-z / math.sqrt(2))

    # Use survival probabilities for intervals in the positive tail.
    mass = torch.where(low > 0, cdf(-low) - cdf(-high), cdf(high) - cdf(low))
    deterministic_mass = ((mean > lower) & (mean <= upper)).to(mean.dtype)
    mass = torch.where(std > 0, mass, deterministic_mass).clamp(0, 1)
    return mass.prod(dim=-1).sum(dim=-1).clamp(0, 1)


def _candidate_gain_evidence(mean, std, observed, ref, ehvi):
    """Use exact marginal gains to distinguish likely gains from high-payoff tails."""
    probability = _positive_improvement_probability(mean, std, observed, ref)
    tiny = torch.finfo(probability.dtype).tiny
    conditional = torch.where(probability > 0, ehvi / probability.clamp_min(tiny), 0)
    relative_ehvi = ehvi / ehvi.max().clamp_min(tiny)
    relative_conditional = conditional / conditional.max().clamp_min(tiny)
    return [
        {
            "probability_of_gain": float(f"{chance:.5g}"),
            "relative_ehvi": round(expected, 4),
            "conditional_gain_relative": round(potential, 4),
        }
        for chance, expected, potential in zip(
            probability.tolist(), relative_ehvi.tolist(), relative_conditional.tolist()
        )
    ]


def _parameters(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"config_id", *PARAM_ORDER}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must supply configuration IDs and all 26 parameters")
        data = {}
        for row in reader:
            if row["config_id"] in data:
                raise ValueError(f"Duplicate configuration ID in {path}: {row['config_id']}")
            data[row["config_id"]] = {name: int(row[name]) for name in PARAM_ORDER}
    return data


def _record(data, parameters, hpm, row):
    identifier = data.ids[row]
    return {
        "id": identifier, "parameters": parameters[str(identifier)],
        "ppa": data.targets[row].tolist(), "benchmarks": hpm.get(str(identifier), []),
    }


def _report_metrics(all_targets, discovered):
    direction = all_targets.new_tensor((1, -1, -1))
    std = all_targets.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, 1.0)
    center = all_targets.mean(dim=0)
    normalized = (all_targets - center) / std * direction
    found = (discovered - center) / std * direction
    reference = -1.1 * normalized.abs().amax(dim=0)
    front = normalized[is_non_dominated(normalized)]
    found = found[is_non_dominated(found)]
    result = {"adrs": torch.cdist(front.double(), found.double()).amin(dim=1).mean().item()}
    for label, dimensions in {"hv": [0, 1, 2], "hv_01": [0, 1], "hv_02": [0, 2]}.items():
        calculator = Hypervolume(reference[dimensions])
        reference_volume = calculator.compute(front[:, dimensions])
        result[label] = calculator.compute(found[:, dimensions]) / reference_volume if reference_volume else None
    return result


def _write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def search(data, args):
    device = choose_device(args.device)
    surrogate = Surrogate(args.checkpoint, data, device)
    parameters = _parameters(args.csv)
    training_ids = set(map(str, surrogate.training_ids))
    seen, pool = set(), []
    for i in torch.where(data.labeled)[0].tolist():
        identifier = str(data.ids[i])
        if identifier in training_ids:
            continue
        if identifier not in parameters:
            raise ValueError(f"Candidate {identifier} is missing from {args.csv}")
        data.validate_parameters(i, parameters[identifier])
        key = tuple(parameters[identifier].values())
        if key not in seen:
            seen.add(key)
            pool.append(i)
    if len(pool) < args.initial:
        raise ValueError("The eligible candidate pool is smaller than --initial")

    scorer = (OpenAICompatibleScorer.from_yaml(args.llm_config, args.llm_provider)
              if args.llm_config is not None else None)
    parameter_ranges = None
    if args.llm and data.value_basis is not None:
        parameter_ranges = {name: (min(domain), max(domain))
                            for name, domain in data.value_basis["param_values"].items()}
    reranker = BottleneckReranker(scorer=scorer, parameter_ranges=parameter_ranges) if args.llm else None
    hpm = load_hpm_records(args.hpm) if reranker else {}
    hpm = {str(data.ids[i]): hpm[str(data.ids[i])] for i in pool if str(data.ids[i]) in hpm}
    pool = torch.tensor(pool)
    rng = torch.Generator().manual_seed(args.seed)
    initialized = torch.randperm(len(pool), generator=rng)[:args.initial]
    direction = torch.tensor((1., -1., -1.), dtype=torch.float64, device=device)
    normalized, latent = encode(surrogate.model, data, pool, args.batch_size, device)
    normalized = normalized.double()
    physical = normalized * surrogate.std + surrogate.mean
    ref = (torch.tensor(args.reference, device=device, dtype=torch.float64) - surrogate.mean) / surrogate.std
    ref = ref * direction
    if not torch.isfinite(ref).all():
        raise ValueError("The EHVI reference point must be finite")

    history = [_record(data, parameters, hpm, i) for i in pool[initialized].tolist()]
    evaluated = initialized.tolist()
    remaining = torch.ones(len(pool), dtype=torch.bool)
    remaining[initialized] = False
    log = {"seed": args.seed, "initialization": "random",
           "budget": args.budget, "shortlist_size": args.shortlist, "per_round": args.per_round,
           "surrogate_update": args.surrogate_update,
           "joint_gp_forecast": args.llm,
           "llm_enabled": args.llm, "llm_provider": args.llm_provider, "hpm_loaded": len(hpm),
           "eligible_designs": len(pool), "candidate_pool_size": args.candidate_pool_size,
           "initial_ids": [r["id"] for r in history], "rounds": [], "status": "in_progress"}

    while remaining.any() and len(evaluated) < args.initial + args.budget:
        selected_observed = torch.tensor(evaluated)
        labels = data.targets[pool[selected_observed]]
        observed = (labels.to(device) - surrogate.mean) / surrogate.std * direction
        frontier = is_non_dominated(observed)
        if args.surrogate_update == "heads":
            surrogate.update_mean_heads([x[selected_observed] for x in latent], labels)
            normalized = surrogate.predict_normalized_means(latent).double()
            physical = normalized * surrogate.std + surrogate.mean
        surrogate.refit([x[selected_observed] for x in latent], labels, args.gp_steps)
        indices = torch.where(remaining)[0]
        if args.candidate_pool_size is not None and len(indices) > args.candidate_pool_size:
            sample = torch.randperm(len(indices), generator=rng)[:args.candidate_pool_size]
            indices = indices[sample].sort().values
        std_parts = [surrogate.stddev([x[index] for x in latent])
                     for index in chunks(indices, args.batch_size)]
        std = torch.cat(std_parts)
        ehvi = expected_hypervolume_improvement(normalized[indices] * direction,
                                                std / surrogate.std, observed[frontier], ref)
        ranking = ehvi.argsort(descending=True, stable=True)[:args.shortlist].cpu()
        shortlist = []
        index_by_id = {}
        for rank in ranking.tolist():
            pos = indices[rank].item()
            identifier = data.ids[pool[pos]]
            shortlist.append({"id": identifier, "parameters": parameters[str(identifier)],
                              "mean": physical[pos].tolist(), "std": std[rank].tolist(),
                              "ehvi": ehvi[rank].item()})
            index_by_id[identifier] = pos

        ids = list(index_by_id)
        count = min(args.per_round, len(ids), args.initial + args.budget - len(evaluated))
        trace = {"status": "ehvi_only"}
        joint_forecast = None
        if reranker:
            # Enumerating batches is bounded to the paper's EHVI shortlist.
            # Any additional configured candidates still get scored by the LLM.
            top = ranking[:12]
            positions = indices[top]
            forecast_mean = normalized[positions] * direction
            forecast_std = std[top] / surrogate.std
            covariance = surrogate.predictive_covariances([x[positions] for x in latent])
            joint_forecast = forecast_batches(
                forecast_mean, forecast_std, ids[:len(top)], observed[frontier], ref, count, covariance)
            geometry = joint_forecast.pop("candidate_evidence")
            marginal = _candidate_gain_evidence(
                forecast_mean, forecast_std, observed[frontier], ref, ehvi[top])
            for candidate, context in zip(shortlist, marginal):
                candidate["frontier_evidence"] = {**geometry[str(candidate["id"])], **context}
            pareto = [history[i] for i in torch.where(frontier.cpu())[0].tolist()]
            ids, trace = reranker.rank(shortlist, history, pareto, forecast_batches=joint_forecast)
        picked = [index_by_id[identifier] for identifier in ids[:count]]
        remaining[picked] = False
        evaluated.extend(picked)
        history.extend(_record(data, parameters, hpm, i) for i in pool[picked].tolist())
        round_result = {"round": len(log["rounds"]) + 1, "shortlist": shortlist,
                        "ranked_designs": len(indices), "selected_ids": ids[:count],
                        "reranking": trace}
        if joint_forecast is not None:
            round_result["forecast_batches"] = joint_forecast
        log["rounds"].append(round_result)
        log["evaluated_ids"] = [record["id"] for record in history]
        _write_result(args.output, log)
        print(json.dumps({"round": round_result["round"], "selected": ids[:count],
                          "reranking": trace["status"]}), flush=True)

    selected_targets = data.targets[pool[evaluated]]
    final_front = is_non_dominated(selected_targets * direction.cpu()).tolist()
    log["evaluated_ids"] = [r["id"] for r in history]
    log["pareto"] = [{"id": record["id"], "ppa": record["ppa"]}
                     for record, keep in zip(history, final_front) if keep]
    log["metrics"] = _report_metrics(data.targets[pool], selected_targets)
    log["status"] = "complete"
    _write_result(args.output, log)
    print(json.dumps({"output": str(args.output), "evaluated": len(evaluated),
                      "metrics": log["metrics"]}), flush=True)
