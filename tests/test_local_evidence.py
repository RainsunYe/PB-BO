import unittest
from types import SimpleNamespace

from pbbo.bottleneck.local_evidence import candidate_local_evidence
from pbbo.bottleneck.memory import MeasuredDesign


def measured(identifier, parameters, *benchmarks):
    return MeasuredDesign.from_mapping({
        "id": identifier,
        "parameters": parameters,
        "ppa": [1, 2, 3],
        "benchmarks": benchmarks,
    })


class LocalEvidenceTests(unittest.TestCase):
    def test_uses_global_parameter_spans_and_ignores_unmeasured_candidate_outcomes(self):
        candidate = SimpleNamespace(
            id=42, parameters={"decodeWidth": 8, "numRobEntries": 100},
            ppa=[999, 999, 999], benchmarks=[{"benchmark": "Dhrystone", "rob_blocked": 999}],
        )
        evidence = candidate_local_evidence([candidate], [
            measured("other", {"decodeWidth": 6, "numRobEntries": 100}),
            measured("nearest", {"decodeWidth": 8, "numRobEntries": 90}),
            measured("partial", {"decodeWidth": 8}),
            measured("42", candidate.parameters),
        ], {"decodeWidth": (1, 8), "numRobEntries": (32, 128)})["42"]

        self.assertEqual(evidence["reference_id"], "nearest")
        self.assertEqual(evidence["reference_ppa"], {"ipc": 1, "power": 2, "area": 3})
        self.assertAlmostEqual(evidence["normalized_distance"], (10 / 96) / (2 ** 0.5), places=6)
        self.assertEqual(evidence["parameter_delta"], {"numRobEntries": 10})
        self.assertEqual(evidence["counter_signals"], [])

    def test_compares_observed_rates_within_workload_and_counter(self):
        candidate = SimpleNamespace(id="candidate", parameters={"numRobEntries": 101})
        evidence = candidate_local_evidence([candidate], [
            measured("nearest", {"numRobEntries": 100},
                     {"benchmark": "Dhrystone", "mcycle": 100, "rob_blocked": 6, "physreg_stall": 99},
                     {"benchmark": "median", "mcycle": 100, "rob_blocked": 0},
                     {"benchmark": "mm", "mcycle": 1e14, "rob_blocked": 1},
                     {"benchmark": "qsort", "mcycle": 100}),
            measured("one", {"numRobEntries": 90},
                     {"benchmark": "Dhrystone", "mcycle": 500, "rob_blocked": 10},
                     {"benchmark": "median", "mcycle": 50, "rob_blocked": 15}),
            measured("two", {"numRobEntries": 80},
                     {"benchmark": "Dhrystone", "mcycle": 250, "rob_blocked": 15}),
            measured("three", {"numRobEntries": 70},
                     {"benchmark": "Dhrystone", "mcycle": 0, "rob_blocked": 700}),
        ])["candidate"]

        signals = {item["benchmark"]: item for item in evidence["counter_signals"]}
        self.assertEqual(set(signals), {"Dhrystone", "median", "mm"})
        self.assertTrue(all(item["counter"] == "rob_blocked" for item in signals.values()))
        self.assertEqual(signals["Dhrystone"], {
            "benchmark": "Dhrystone",
            "counter": "rob_blocked",
            "relevant_parameters": ["numRobEntries"],
            "reference_events_per_kcycle": 60,
            "history_median_events_per_kcycle": 40,
            "history_sample_count": 2,
            "history_percentile": 0.75,
        })
        self.assertEqual(signals["median"]["reference_events_per_kcycle"], 0)
        self.assertEqual(signals["median"]["history_percentile"], 0)
        self.assertEqual(signals["mm"]["reference_events_per_kcycle"], 1e-11)
        self.assertIsNone(signals["mm"]["history_median_events_per_kcycle"])
        self.assertIsNone(signals["mm"]["history_percentile"])
        self.assertEqual(signals["mm"]["history_sample_count"], 0)

    def test_limits_signals_and_uses_workload_priors(self):
        candidate = SimpleNamespace(id="candidate", parameters={"DCacheMSHR": 5})
        history = [measured("near", {"DCacheMSHR": 4}, *[
            {"benchmark": benchmark, "mcycle": 100, "mshr_full": 1,
             "load_stall": 2, "store_stall": 3, "dcache_miss": 4}
            for benchmark in ("Dhrystone", "spmv", "mm")
        ])]
        evidence = candidate_local_evidence([candidate], history)["candidate"]
        self.assertEqual(len(evidence["counter_signals"]), 3)
        self.assertTrue(all(item["benchmark"] in {"spmv", "mm"} for item in evidence["counter_signals"]))
        self.assertTrue(all(item["relevant_parameters"] == ["DCacheMSHR"]
                            for item in evidence["counter_signals"]))

    def test_incomplete_history_preserves_unknown_reference(self):
        candidate = SimpleNamespace(id="candidate", parameters={"numRobEntries": 96})
        evidence = candidate_local_evidence([candidate], [measured("other", {})])["candidate"]
        self.assertEqual(evidence, {
            "reference_id": None, "reference_ppa": None, "normalized_distance": None,
            "parameter_delta": {}, "counter_signals": [],
        })


if __name__ == "__main__":
    unittest.main()
