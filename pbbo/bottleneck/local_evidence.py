"""Candidate-local bottleneck evidence from completed evaluations."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import median

from ..schema import OBJECTIVES, PARAM_ORDER
from .memory import parameter_delta
from .priors import BENCHMARK_HPM_METADATA, HPM_PARAM_SEMANTICS, HPM_RETAINED_FIELDS


def _parameter_spans(candidates, measured_designs, bounds):
    values = defaultdict(list)
    for design in (*candidates, *measured_designs):
        for name, value in design.parameters.items():
            values[name].append(value)

    spans = {}
    for name in PARAM_ORDER:
        if name in bounds:
            lower, upper = map(float, bounds[name])
        elif name in values:
            lower, upper = min(values[name]), max(values[name])
        else:
            continue
        if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
            raise ValueError(f"Invalid parameter bounds for {name}")
        spans[name] = upper - lower or 1.0
    return spans


def _nearest_design(parameters, measured_designs, spans):
    names = [name for name in PARAM_ORDER if name in parameters]
    if not names:
        return None, None

    reference = None
    best_distance = math.inf
    for sample in measured_designs:
        if any(name not in sample.parameters for name in names):
            continue
        distance = math.sqrt(math.fsum(
            ((parameters[name] - sample.parameters[name]) / spans[name]) ** 2 for name in names
        ) / len(names))
        if reference is None or (distance, sample.id) < (best_distance, reference.id):
            reference, best_distance = sample, distance
    return reference, best_distance if reference is not None else None


def _counter_rates(measured_designs):
    rates = defaultdict(dict)
    for sample in measured_designs:
        for row in sample.benchmarks:
            if not row.cycles:
                continue
            relevant_counters = BENCHMARK_HPM_METADATA[row.benchmark]["related_hpm_subset"]
            for name, count in zip(HPM_RETAINED_FIELDS, row.counts):
                if count is not None and name in relevant_counters:
                    rate = 1000.0 * (count / row.cycles)
                    if math.isfinite(rate):
                        rates[row.benchmark, name][sample.id] = rate
    return rates


def _display_rate(rate):
    # Keep small positive rates distinguishable from a measured zero.
    return float(f"{rate:.6g}")


def _counter_signals(reference_id, changes, rates, max_signals):
    relevant_parameters = {}
    for counter, roles in HPM_PARAM_SEMANTICS.items():
        linked = {parameter for group in roles.values() for parameter in group}
        relevant_parameters[counter] = [name for name in changes if name in linked]

    ranked = []
    for (benchmark, counter), observations in rates.items():
        if not relevant_parameters[counter] or reference_id not in observations:
            continue
        rate = observations[reference_id]
        baseline = [value for sid, value in observations.items() if sid != reference_id]
        percentile = None
        if baseline:
            lower = sum(value < rate for value in baseline)
            ties = sum(value == rate for value in baseline)
            percentile = (lower + 0.5 * ties) / len(baseline)

        # Percentiles avoid comparing unlike counter rates. Shrink departures
        # toward neutral when there are few observations in the comparison.
        association = BENCHMARK_HPM_METADATA[benchmark]["association_strength"][counter]
        departure = abs(percentile - 0.5) if percentile is not None else 0.0
        salience = departure * association * len(baseline) / (len(baseline) + 2)
        ranked.append((
            (percentile is None, -salience, -len(baseline), -association, benchmark, counter),
            {
                "benchmark": benchmark,
                "counter": counter,
                "relevant_parameters": relevant_parameters[counter],
                "reference_events_per_kcycle": _display_rate(rate),
                "history_median_events_per_kcycle": _display_rate(median(baseline)) if baseline else None,
                "history_sample_count": len(baseline),
                "history_percentile": round(percentile, 4) if percentile is not None else None,
            },
        ))
    return [signal for _, signal in sorted(ranked, key=lambda item: item[0])[:max_signals]]


def candidate_local_evidence(candidates, measured_designs, parameter_ranges=None, *, max_signals=3):
    """Compare candidate knobs with the nearest already evaluated configuration.

    Distances are root-mean-square differences scaled by each parameter's span.
    ``parameter_ranges`` may supply global (minimum, maximum) pairs. When a
    range is absent, use the span in the known candidate and history parameters.
    A reference must cover every supplied candidate parameter. The comparison
    rates come from other evaluated designs with the same workload and counter.
    They describe measured associations and do not predict candidate readings.
    """
    if max_signals < 0:
        raise ValueError("max_signals must be nonnegative")
    candidates = tuple(candidates)
    candidate_ids = {str(candidate.id) for candidate in candidates}
    measured_designs = tuple(sample for sample in measured_designs if str(sample.id) not in candidate_ids)
    spans = _parameter_spans(candidates, measured_designs, parameter_ranges or {})
    rates = _counter_rates(measured_designs)

    result = {}
    for candidate in candidates:
        reference, distance = _nearest_design(candidate.parameters, measured_designs, spans)
        changes = parameter_delta(reference.parameters, candidate.parameters) if reference else {}
        result[str(candidate.id)] = {
            "reference_id": reference.id if reference else None,
            "reference_ppa": dict(zip(OBJECTIVES, reference.ppa)) if reference else None,
            "normalized_distance": round(distance, 6) if distance is not None else None,
            "parameter_delta": changes,
            "counter_signals": _counter_signals(reference.id, changes, rates, max_signals) if changes else [],
        }
    return result
