"""Measured bottleneck observations and local exploration transitions."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..schema import BENCHMARKS, OBJECTIVES, PARAM_ORDER
from .priors import HPM_RETAINED_FIELDS

BENCHMARK_NAMES = {name.casefold(): name for name in BENCHMARKS}


def ppa_values(values):
    """Read an IPC, power, area triple in the optimizer's objective units."""
    if isinstance(values, Mapping):
        values = [values[name] for name in OBJECTIVES]
    result = tuple(float(value) for value in values)
    if len(result) != len(OBJECTIVES) or not all(math.isfinite(value) for value in result):
        raise ValueError("PPA must contain three finite values in IPC, power, area order")
    return result


def _nonnegative(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _benchmark_observations(raw_rows):
    indexed = {
        BENCHMARK_NAMES[str(row["benchmark"]).casefold()]: row
        for row in raw_rows
        if str(row.get("benchmark", "")).casefold() in BENCHMARK_NAMES
    }
    return tuple(
        _benchmark_observation(name, indexed.get(name, {})) for name in BENCHMARKS
    )


@dataclass(frozen=True)
class BenchmarkObservation:
    benchmark: str
    cycles: float | None
    ipc: float | None
    counts: tuple


def _benchmark_observation(name, row):
    counters = row.get("hpm_values", row)
    return BenchmarkObservation(
        name,
        _nonnegative(row.get("mcycle", row.get("cycles"))),
        _nonnegative(row.get("ipc")),
        tuple(_nonnegative(counters.get(field)) for field in HPM_RETAINED_FIELDS),
    )


def load_hpm_records(path: Path | str):
    """Index per-benchmark report measurements without taking their PPA labels."""
    with Path(path).open(encoding="utf-8") as stream:
        rows = json.load(stream)
    records = {}
    for row in rows:
        cid = str(row["config_id"])
        if cid in records:
            raise ValueError(f"Duplicate hardware counter record for configuration {cid}")
        records[cid] = row.get("benchmarks") or []
    return records


def parameter_values(parameters):
    result = {name: float(parameters[name]) for name in PARAM_ORDER if name in parameters}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Configured parameter values must be finite")
    return result


def parameter_delta(old, new):
    return {
        name: new[name] - old[name] for name in PARAM_ORDER
        if name in old and name in new and new[name] != old[name]
    }


def dominance_coordinates(ppa):
    ipc, power, area = ppa
    return ipc, -power, -area


def dominates(left, right):
    return all(a >= b for a, b in zip(left, right)) and any(a > b for a, b in zip(left, right))


@dataclass(frozen=True)
class MeasuredDesign:
    id: str
    parameters: dict
    ppa: tuple
    benchmarks: tuple
    bottleneck_direction: tuple

    @classmethod
    def from_mapping(cls, record):
        ppa = ppa_values(record["ppa"])
        if min(ppa) <= 0:
            raise ValueError(f"Observed PPA must be positive for {record['id']}")
        benchmarks = _benchmark_observations(record.get("benchmarks") or [])
        counters = tuple(value or 0.0 for row in benchmarks for value in row.counts)
        norm = math.hypot(*counters)
        direction = tuple(value / norm for value in counters) if norm else counters
        return cls(str(record["id"]), parameter_values(record["parameters"]), ppa, benchmarks, direction)

    def context(self):
        return {"id": self.id, "parameters": self.parameters, "measured_ppa": dict(zip(OBJECTIVES, self.ppa))}


def similarity(left: MeasuredDesign, right: MeasuredDesign, beta: float = 0.6):
    indicators = math.fsum(a * b for a, b in zip(left.bottleneck_direction, right.bottleneck_direction))
    objectives = math.fsum(min(a, b) / max(a, b) for a, b in zip(left.ppa, right.ppa)) / len(OBJECTIVES)
    return beta * min(indicators, 1.0) + (1.0 - beta) * objectives


@dataclass(frozen=True)
class Transition:
    source_id: str
    target_id: str
    changed: dict
    delta_ppa_pct: dict
    outcome: str
    counter_changes: tuple

    @classmethod
    def between(cls, source, target):
        deltas = [100 * (after - before) / before for before, after in zip(source.ppa, target.ppa)]
        source_objectives = dominance_coordinates(source.ppa)
        target_objectives = dominance_coordinates(target.ppa)
        outcome = "tradeoff"
        if dominates(target_objectives, source_objectives):
            outcome = "improved"
        elif dominates(source_objectives, target_objectives):
            outcome = "degraded"
        elif source_objectives == target_objectives:
            outcome = "unchanged"
        return cls(
            source.id,
            target.id,
            parameter_delta(source.parameters, target.parameters),
            dict(zip(OBJECTIVES, [round(delta, 4) for delta in deltas])),
            outcome,
            _counter_rate_changes(source, target),
        )

    def context(self):
        return {
            "from_id": self.source_id,
            "to_id": self.target_id,
            "parameter_delta": self.changed,
            "measured_ppa_change_pct": self.delta_ppa_pct,
            "outcome": self.outcome,
            "selected_measured_counter_rate_changes": self.counter_changes,
        }


def _counter_rate_changes(source, target):
    changes = []
    for before, after in zip(source.benchmarks, target.benchmarks):
        if not before.cycles or not after.cycles:
            continue
        for name, old, new in zip(HPM_RETAINED_FIELDS, before.counts, after.counts):
            if old is None or new is None:
                continue
            start = old * 1000 / before.cycles
            end = new * 1000 / after.cycles
            if start != end:
                changes.append((abs(start - end), before.benchmark, name, start, end))
    return tuple(
        {"benchmark": benchmark, "counter": name, "before_per_kcycle": round(start, 4),
         "after_per_kcycle": round(end, 4)}
        for _, benchmark, name, start, end in sorted(changes, reverse=True)[:4]
    )


class ExplorationMemory:
    """Compare only evaluated designs and link each new design to a local predecessor."""

    def __init__(self, beta):
        self.beta = beta
        self.samples: list[MeasuredDesign] = []
        self._parents: dict[str, Transition] = {}

    def update(self, history: Sequence):
        samples = [MeasuredDesign.from_mapping(record) for record in history]
        if len({sample.id for sample in samples}) != len(samples):
            raise ValueError("Exploration history must contain unique evaluated configurations")
        if samples[:len(self.samples)] != self.samples:
            self.samples.clear()
            self._parents.clear()
        for new in samples[len(self.samples):]:
            if self.samples:
                # Prefer the nearest parameter neighborhood, using measured
                # bottleneck and objective similarity to choose within it.
                parent = min(
                    self.samples,
                    key=lambda old: (
                        len(parameter_delta(old.parameters, new.parameters)),
                        -similarity(new, old, self.beta),
                        old.id,
                    ),
                )
                transition = Transition.between(parent, new)
                if transition.changed:
                    self._parents[new.id] = transition
            self.samples.append(new)

    def retrieve(self, anchor: MeasuredDesign, k: int):
        ranked = sorted(
            ((sample, similarity(anchor, sample, self.beta)) for sample in self.samples if sample.id != anchor.id),
            key=lambda item: (-item[1], item[0].id),
        )[:k]
        roots = [anchor.id, *(sample.id for sample, _ in ranked)]
        transitions = {}
        for root in roots:
            for _ in range(2):
                transition = self._parents.get(root)
                if transition is None:
                    break
                transitions[transition.target_id] = transition
                root = transition.source_id
        return ranked, list(transitions.values())
