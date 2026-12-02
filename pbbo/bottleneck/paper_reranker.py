"""Bottleneck-aware re-ranking over the EHVI shortlist in PB-BO Algorithm 1."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from ..schema import OBJECTIVES
from .local_evidence import candidate_local_evidence
from .memory import (
    ExplorationMemory,
    dominance_coordinates,
    dominates,
    load_hpm_records,
    parameter_delta,
    parameter_values,
    ppa_values,
)
from .priors import BENCHMARK_HPM_METADATA, BENCHMARK_WORKLOAD_DESCRIPTIONS, HPM_PARAM_SEMANTICS
from .provider import OpenAICompatibleScorer, request_scores

__all__ = ["BottleneckReranker", "load_hpm_records"]

SYSTEM_PROMPT = """Re-rank the BOOM configurations in eligible_candidate_ids to expand the
observed Pareto front for higher IPC, lower power, and lower area. Use these steps:

1. Check each candidate's local_bottleneck_evidence. Its rates are measured at
   reference_id in events per 1,000 cycles, and parameter_delta is relative to
   that reference. Compare rates only within the same benchmark and counter.
   Use history_sample_count and normalized_distance to weigh the comparison.
   Check whether the sign of a relevant parameter change can relieve elevated
   pressure using the supplied priors. Zero is measured zero. Treat missing
   rates or comparisons as unknown. Counters can overlap.
2. Look for measured transitions that corroborate or challenge the change.
   matching_transition_outcomes summarize retrieved transitions whose signed
   changes appear in the candidate's changes from measured_anchor. A multi-knob
   transition supports a pattern without isolating the effect of one knob.
3. Check whether the predicted PPA can improve a distinct frontier region.
   probability_of_gain is the marginal probability of positive hypervolume gain.
   conditional_gain_relative distinguishes large possible gains from small
   ones when a gain occurs. mean_gain_relative uses the predictive mean.
   Each relative gain is scaled by its own shortlist or group maximum.
   smaller_volume_overlap is expected shared gain divided by the smaller
   expected individual gain. Joint forecasts retain the GP's correlations
   across designs and treat objectives independently. Compare expected and
   mean-based gains, and use the groups as references for how up to
   evaluation_count designs could cover complementary regions.
4. Start each candidate at 0.50. Use 0.45 to 0.55 for weak or mixed evidence.
   Move further for a direction supported by a measured counter, a relevant
   measured transition, or substantial distinct frontier coverage. Raise
   scores for supported opportunities and lower them for concrete conflicts
   or redundant coverage. Relative EHVI already contributes to the final
   score, so keep neutral when the evidence only repeats its ordering.

Return one JSON object with candidate_scores. Copy each eligible_candidate_ids
entry exactly once as a string, with a score in [0,1] and one reason of at most
18 words tied to its evidence. Score candidates individually.
{"candidate_scores":[{"candidate_id":"supplied ID","score":0.5,"reason":"concise evidence"}]}
"""

FRONTIER_GAIN_FIELDS = ("mean_gain_relative", "probability_of_gain", "relative_ehvi", "conditional_gain_relative")


@dataclass(frozen=True)
class Candidate:
    id: object
    parameters: dict
    mean: tuple
    std: tuple
    ehvi: float
    frontier_evidence: Mapping | None = None

    @classmethod
    def from_mapping(cls, record):
        ehvi = float(record["ehvi"])
        std = ppa_values(record["std"])
        if not math.isfinite(ehvi) or ehvi < 0 or min(std) < 0:
            raise ValueError("EHVI and prediction standard deviations must be finite and nonnegative")
        return cls(record["id"], parameter_values(record["parameters"]), ppa_values(record["mean"]),
                   std, ehvi, record.get("frontier_evidence"))


def _observed_frontier(samples, pareto):
    by_id = {sample.id: sample for sample in samples}
    return [by_id[str(item["id"])] for item in pareto]


def _choose_anchor(frontier, candidates):
    top = candidates[:3]
    parameters = [point.parameters for point in frontier] + [candidate.parameters for candidate in top]
    scales = {}
    for name in parameters[0]:
        observed = [values[name] for values in parameters if name in values]
        scales[name] = max(observed) - min(observed) or 1.0

    def distance(sample):
        return math.fsum(
            abs(change) / scales.get(name, 1.0)
            for candidate in top
            for name, change in parameter_delta(sample.parameters, candidate.parameters).items()
        )

    return min(frontier, key=lambda sample: (distance(sample), sample.id))


def _representative_frontier(frontier, anchor, limit=8):
    """Retain objective extremes and spread on the observed Pareto front."""
    ordered = [anchor]
    remaining = {sample.id: sample for sample in frontier if sample.id != anchor.id}
    scales = [
        max(point.ppa[j] for point in frontier) - min(point.ppa[j] for point in frontier) or 1.0
        for j in range(3)
    ]
    for j, sign in enumerate((1, -1, -1)):
        point = min(frontier, key=lambda sample: (-sign * sample.ppa[j], sample.id))
        if point.id in remaining:
            ordered.append(remaining.pop(point.id))
    while remaining and len(ordered) < limit:
        point = min(
            remaining.values(),
            key=lambda sample: (
                -min(math.dist(tuple(x / width for x, width in zip(sample.ppa, scales)),
                               tuple(x / width for x, width in zip(other.ppa, scales))) for other in ordered),
                sample.id,
            ),
        )
        ordered.append(remaining.pop(point.id))
    return ordered


def _directional_pattern(changes):
    return {(name, value > 0) for name, value in changes.items()}


def _matching_outcomes(changes, transitions):
    pattern = _directional_pattern(changes)
    if not pattern:
        return {}
    # A historical transition can support a candidate when all its observed
    # signed changes appear in that candidate. Never infer single-knob effects
    # from a history transition that changed several knobs.
    return dict(Counter(
        transition.outcome for transition in transitions
        if _directional_pattern(transition.changed).issubset(pattern)
    ))


def _strongly_dominated(candidate, other):
    optimistic = tuple(mean + std for mean, std in zip(dominance_coordinates(candidate.mean), candidate.std))
    pessimistic = tuple(mean - std for mean, std in zip(dominance_coordinates(other.mean), other.std))
    return dominates(pessimistic, optimistic)


def _prune_candidates(candidates, outcomes):
    kept, pruned = [], []
    for index, candidate in enumerate(candidates):
        historical = outcomes[str(candidate.id)]
        if (
            index >= 3 and historical.get("degraded", 0) >= 2
            and not historical.get("improved") and not historical.get("tradeoff")
            and any(_strongly_dominated(candidate, other) for other in kept)
        ):
            pruned.append(candidate.id)
        else:
            kept.append(candidate)
    return kept, pruned


def _frontier_evidence(evidence, candidate_id, active_ids):
    if not isinstance(evidence, Mapping):
        raise ValueError("Frontier evidence must be a mapping")
    try:
        gains = {key: _unit_score(evidence[key]) for key in FRONTIER_GAIN_FIELDS}
    except (KeyError, ValueError) as error:
        raise ValueError("Frontier evidence requires all gain fields in [0,1]") from error
    if gains["probability_of_gain"] == 0 and gains["conditional_gain_relative"] != 0:
        raise ValueError("Conditional gain must be zero when gain probability is zero")
    overlaps = []
    for item in evidence.get("overlap_with", []):
        other = str(item["candidate_id"])
        if other in active_ids and other != candidate_id:
            amount = _unit_score(item["smaller_volume_overlap"])
            overlaps.append({"candidate_id": other, "smaller_volume_overlap": amount})
    return {**gains, "overlap_with": overlaps}


def _candidate_context(candidates, frontier, outcomes, local_evidence):
    rank_by_objective = {str(candidate.id): {} for candidate in candidates}
    for j, objective in enumerate(OBJECTIVES):
        ranked = sorted(candidates, key=lambda candidate: (
            -dominance_coordinates(candidate.mean)[j], -candidate.ehvi, str(candidate.id),
        ))
        for rank, candidate in enumerate(ranked, 1):
            rank_by_objective[str(candidate.id)][objective] = rank
    view = []
    for candidate in candidates:
        cid = str(candidate.id)
        forecast = dominance_coordinates(candidate.mean)
        rank = rank_by_objective[cid]
        nearest = min(frontier, key=lambda sample: (
            math.dist(tuple(predicted / measured for predicted, measured in zip(candidate.mean, sample.ppa)),
                      (1.0, 1.0, 1.0)),
            sample.id,
        ))
        relative_changes = [
            round(100 * (predicted - measured) / measured, 4)
            for predicted, measured in zip(candidate.mean, nearest.ppa)
        ]
        view.append({
            "candidate_id": cid,
            "local_bottleneck_evidence": local_evidence[cid],
            "predicted_ppa": {name: float(f"{value:.6g}") for name, value in zip(OBJECTIVES, candidate.mean)},
            "prediction_std": {name: float(f"{value:.6g}") for name, value in zip(OBJECTIVES, candidate.std)},
            "predicted_objective_rank": rank,
            "dominated_at_predicted_mean": any(dominates(dominance_coordinates(p.ppa), forecast) for p in frontier),
            "nearest_observed_frontier": {
                "id": nearest.id,
                "measured_ppa": dict(zip(OBJECTIVES, nearest.ppa)),
                "predicted_ppa_change_pct": dict(zip(OBJECTIVES, relative_changes)),
            },
            "matching_transition_outcomes": outcomes[cid],
        })
        if candidate.frontier_evidence is not None:
            view[-1]["frontier_evidence"] = _frontier_evidence(
                candidate.frontier_evidence, cid, rank_by_objective)
    # Give candidates that cover objective extremes prompt visibility while
    # keeping all fusion decisions tied to the original EHVI values.
    return sorted(view, key=lambda row: (
        row["dominated_at_predicted_mean"],
        min(row["predicted_objective_rank"].values()),
        -row["matching_transition_outcomes"].get("improved", 0),
        row["candidate_id"],
    ))


def _forecast_batch_context(forecast_batches, active_ids):
    if forecast_batches is None:
        return None
    if not isinstance(forecast_batches, Mapping):
        raise ValueError("Forecast batch evidence must be a mapping")
    count = forecast_batches.get("evaluation_count")
    groups = forecast_batches.get("groups")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1 or not isinstance(groups, list):
        raise ValueError("Forecast batches require a positive evaluation count and a list of groups")

    filtered = []
    for group in groups:
        if not isinstance(group, Mapping):
            raise ValueError("Each forecast group must be a mapping")
        ids = group.get("candidate_ids")
        if (not isinstance(ids, list) or len(ids) != count
                or not all(isinstance(cid, str) and cid.strip() for cid in ids) or len(set(ids)) != count):
            raise ValueError("Forecast batch groups must have the requested number of distinct candidate IDs")
        if not active_ids.issuperset(ids):
            continue
        criterion = group.get("criterion")
        if not isinstance(criterion, str) or not criterion.strip():
            raise ValueError("Forecast batch groups require a criterion")
        try:
            gains = {key: _unit_score(group[key]) for key in ("expected_gain_relative", "central_gain_relative")}
        except (KeyError, ValueError) as error:
            raise ValueError("Forecast batch gains must be finite numbers in [0,1]") from error
        filtered.append({"criterion": criterion, "candidate_ids": ids, **gains})
    return {"evaluation_count": count, "groups": filtered} if filtered else None


def _build_messages(anchor, frontier, similar, transitions, candidates, forecast_batches):
    payload = {
        "fixed_benchmark_priors": {
            name: {"workload": workload, "counter_relevance": BENCHMARK_HPM_METADATA[name]["association_strength"]}
            for name, workload in BENCHMARK_WORKLOAD_DESCRIPTIONS.items()
        },
        "fixed_counter_to_parameter_priors": HPM_PARAM_SEMANTICS,
        "measured_anchor": anchor.context(),
        "observed_frontier_size": len(frontier),
        "representative_observed_frontier": [
            {"id": sample.id, "measured_ppa": dict(zip(OBJECTIVES, sample.ppa))}
            for sample in _representative_frontier(frontier, anchor)
        ],
        "similar_measured_designs": [
            {"id": sample.id, "measured_ppa": dict(zip(OBJECTIVES, sample.ppa)),
             "retrieval_similarity": round(score, 5)}
            for sample, score in similar
        ],
        "measured_local_transitions": [transition.context() for transition in transitions],
        "candidates": candidates,
    }
    if forecast_batches:
        payload["forecast_batches"] = forecast_batches
    payload["eligible_candidate_ids"] = [row["candidate_id"] for row in candidates]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, allow_nan=False, separators=(",", ":"))},
    ]


def _unit_score(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 <= value <= 1):
        raise ValueError("scores and confidence must be finite numbers in [0,1]")
    return float(value)


def _validate_scores(response, expected):
    if isinstance(response, str):
        response = response.strip()
        if response.startswith("```") and response.endswith("```"):
            response = response.partition("\n")[2].removesuffix("```").strip()
        try:
            response = json.loads(response)
        except json.JSONDecodeError as error:
            raise ValueError("expected one JSON object") from error
    if not isinstance(response, Mapping) or not isinstance(response.get("candidate_scores"), list):
        raise ValueError("candidate_scores must be an array")
    validated = {}
    for row in response["candidate_scores"]:
        if not isinstance(row, Mapping) or not isinstance(row.get("candidate_id"), (str, int)):
            raise ValueError("every score needs a candidate ID")
        cid = str(row["candidate_id"])
        if cid not in expected or cid in validated:
            raise ValueError("candidate IDs must be unique and drawn from the shortlist")
        reason = row.get("reason", "")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("every score needs a brief evidence-based reason")
        validated[cid] = {"score": _unit_score(row.get("score")), "reason": reason.strip()[:400]}
    if set(validated) != expected:
        raise ValueError("response must score every supplied candidate")
    return {"candidate_scores": validated}


class BottleneckReranker:
    """Fuse max-scaled EHVI and LLM scores on [0,1] with paper weight alpha."""

    def __init__(self, alpha=0.2, beta=0.6, memory_k=3, scorer=None, attempts=2, parameter_ranges=None):
        self.alpha = _unit_score(alpha)
        self.beta = _unit_score(beta)
        if memory_k < 0 or attempts < 1:
            raise ValueError("memory_k must be nonnegative and attempts must be positive")
        self.memory_k = memory_k
        self.attempts = attempts
        self.parameter_ranges = parameter_ranges
        self.scorer = scorer if scorer is not None else OpenAICompatibleScorer()
        self.memory = ExplorationMemory(self.beta)

    def rank(self, shortlist, history, pareto, forecast_batches=None):
        """Return ranked input IDs, and score and fallback diagnostics for the round."""
        candidates = sorted(
            (Candidate.from_mapping(record) for record in shortlist),
            key=lambda candidate: -candidate.ehvi,
        )
        original = [candidate.id for candidate in candidates]
        shortlist_ids = {str(cid) for cid in original}
        if len(original) != len(shortlist_ids):
            raise ValueError("The EHVI shortlist must contain unique configurations")
        if not candidates or self.alpha == 1.0 or not history:
            return original, {"status": "ehvi_only", "attempts": 0}
        if shortlist_ids.intersection(str(record["id"]) for record in history):
            raise ValueError("The EHVI shortlist contains an evaluated configuration")

        self.memory.update(history)
        frontier = _observed_frontier(self.memory.samples, pareto)
        if not frontier:
            return original, {"status": "no_observed_frontier", "attempts": 0}
        anchor = _choose_anchor(frontier, candidates)
        similar, transitions = self.memory.retrieve(anchor, self.memory_k)
        outcomes = {
            str(candidate.id): _matching_outcomes(parameter_delta(anchor.parameters, candidate.parameters), transitions)
            for candidate in candidates
        }
        kept, pruned = _prune_candidates(candidates, outcomes)
        expected = {str(candidate.id) for candidate in kept}
        local_evidence = candidate_local_evidence(kept, self.memory.samples, self.parameter_ranges)
        messages = _build_messages(anchor, frontier, similar, transitions,
                                   _candidate_context(kept, frontier, outcomes, local_evidence),
                                   _forecast_batch_context(forecast_batches, expected))
        result, trace = request_scores(
            self.scorer, messages, lambda response: _validate_scores(response, expected),
            self.attempts, candidate_ids=[str(candidate.id) for candidate in kept])
        trace.update({
            "model": getattr(self.scorer, "model", None),
            "anchor_id": anchor.id,
            "memory_match_ids": [sample.id for sample, _ in similar],
            "local_reference_ids": {cid: evidence["reference_id"] for cid, evidence in local_evidence.items()},
            "pruned_ids": pruned,
            "alpha": self.alpha,
            "beta": self.beta,
        })
        if result is None:
            return original, trace

        max_ehvi = candidates[0].ehvi
        trace.update(result)
        scores = trace["candidate_scores"]
        for candidate in kept:
            score = scores[str(candidate.id)]
            acquisition = candidate.ehvi / max_ehvi if max_ehvi > 0 else 0.0
            score["ehvi"] = candidate.ehvi
            score["acquisition_score"] = acquisition
            score["final_score"] = self.alpha * acquisition + (1 - self.alpha) * score["score"]
        ranked = sorted(kept, key=lambda candidate: -scores[str(candidate.id)]["final_score"])
        return [candidate.id for candidate in ranked] + pruned, trace
