import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pbbo.bottleneck.memory import MeasuredDesign, similarity
from pbbo.bottleneck.paper_reranker import BottleneckReranker, SYSTEM_PROMPT
from pbbo.bottleneck.provider import OpenAICompatibleScorer


def measured(cid, width, ppa, benchmarks=()):
    return {
        "id": cid, "parameters": {"decodeWidth": width}, "ppa": ppa,
        "benchmarks": list(benchmarks),
    }


def candidate(cid, width, ehvi):
    return {
        "id": cid, "parameters": {"decodeWidth": width},
        "mean": [1.2, 0.45, 2e6], "std": [0.02, 0.01, 1e4],
        "ehvi": ehvi, "ppa": [999.0, 999.0, 999.0],
    }


class BottleneckRerankerTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            measured("prior", 1, [0.9, 0.5, 2.2e6], [{"benchmark": "Dhrystone", "mcycle": 1000, "rob_blocked": 30}]),
            measured("anchor", 2, [1.1, 0.43, 2e6], [{"benchmark": "median", "mcycle": 250, "rob_blocked": 3}]),
        ]
        self.pareto = [self.history[1]]
        self.shortlist = [candidate(12, 3, 0.02), candidate(13, 2, 0.04), candidate(15, 1, 0.01)]

    def test_similarity_uses_fixed_benchmark_order_and_positive_measured_ppa(self):
        dhrystone = {"benchmark": "dhrystone", "rob_blocked": 8}
        median = {"benchmark": "median", "dcache_miss": 6}
        left = MeasuredDesign.from_mapping(measured("left", 1, [1, 10, 200], [dhrystone, median]))
        right = MeasuredDesign.from_mapping(measured("right", 1, [2, 5, 400], [median, dhrystone]))
        self.assertAlmostEqual(similarity(left, right), 0.6 + 0.4 * 0.5)
        no_counts = MeasuredDesign.from_mapping(measured("none", 1, [1, 10, 200]))
        self.assertAlmostEqual(similarity(left, no_counts), 0.4)

    def test_rerank_uses_only_measured_history_and_ehvi_shortlist(self):
        for row in self.history + self.shortlist:
            row["parameters"]["numRobEntries"] = 32
        self.shortlist[0]["parameters"]["numRobEntries"] = 48
        self.shortlist[0]["benchmarks"] = [{"benchmark": "median", "mcycle": 1, "rob_blocked": 999}]
        self.history[0]["benchmarks"].append({"benchmark": "median", "mcycle": 1000, "rob_blocked": 3})

        def scorer(messages):
            self.assertEqual(messages[0]["content"], SYSTEM_PROMPT)
            request = json.loads(messages[1]["content"])
            by_id = {row["candidate_id"]: row for row in request["candidates"]}
            self.assertEqual(set(by_id), {"12", "13", "15"})
            self.assertEqual(list(by_id), request["eligible_candidate_ids"])
            self.assertNotIn("999", messages[1]["content"])
            self.assertEqual(request["measured_anchor"]["id"], "anchor")
            local = by_id["12"]["local_bottleneck_evidence"]
            self.assertEqual(local["reference_id"], "anchor")
            self.assertEqual(local["parameter_delta"]["numRobEntries"], 16)
            self.assertEqual(local["counter_signals"], [{
                "benchmark": "median", "counter": "rob_blocked", "relevant_parameters": ["numRobEntries"],
                "reference_events_per_kcycle": 12.0, "history_median_events_per_kcycle": 3.0,
                "history_sample_count": 1, "history_percentile": 1.0,
            }])
            self.assertEqual([row["id"] for row in request["similar_measured_designs"]], ["prior"])
            self.assertEqual(request["measured_local_transitions"][0]["outcome"], "improved")
            return {"candidate_scores": [
                {"candidate_id": 12, "score": 0.9, "reason": "Likely to relieve measured median ROB pressure."},
                {"candidate_id": 13, "score": 0.5, "reason": "Forecast near measured frontier."},
                {"candidate_id": 15, "score": 0.1, "reason": "Lower width with little supported trade-off."},
            ]}
        rank, trace = BottleneckReranker(scorer=scorer).rank(self.shortlist, self.history, self.pareto)
        self.assertEqual(rank, [12, 13, 15])
        self.assertEqual(trace["status"], "ok")
        self.assertEqual(trace["local_reference_ids"], {"12": "anchor", "13": "anchor", "15": "prior"})
        self.assertAlmostEqual(trace["candidate_scores"]["12"]["final_score"], 0.2 * 0.5 + 0.8 * 0.9)

    def test_incomplete_duplicate_and_invalid_responses_restore_ehvi_order(self):
        cases = [
            [],
            [{"candidate_id": 27, "score": 0.7, "reason": "Out-of-shortlist ID."}],
            [{"candidate_id": 12, "score": 0.7, "reason": "Repeated ID."}] * 2,
            [{"candidate_id": 12, "score": float("nan"), "reason": "Invalid score."}],
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                calls = []

                def scorer(messages):
                    calls.append(messages)
                    return {"candidate_scores": rows}

                rank, trace = BottleneckReranker(scorer=scorer).rank(self.shortlist, self.history, self.pareto)
                self.assertEqual(rank, [13, 12, 15])
                self.assertEqual(trace["status"], "invalid_response")
                self.assertEqual(trace["attempts"], 2)
                self.assertEqual(len(calls[1]), 3)
                self.assertIn('["13", "12", "15"]', calls[1][-1]["content"])

    def test_missing_configuration_uses_ehvi_without_importing_api_client(self):
        with patch.dict(os.environ, {}, clear=True):
            rank, trace = BottleneckReranker().rank(self.shortlist, self.history, self.pareto)
        self.assertEqual(rank, [13, 12, 15])
        self.assertEqual(trace["status"], "unavailable")
        self.assertEqual(trace["attempts"], 1)

    def test_gateway_yaml_uses_selected_model_and_chat_template(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "gateway.yaml"
            config.write_text(
                "active_provider: local\nproviders:\n  local:\n"
                "    model: qwen-test\n    base_url: https://example.test/v1\n"
                "    api_key: sample-key\n    max_tokens: 512\n"
                "    chat_template_kwargs: {enable_thinking: false}\n",
            )
            scorer = OpenAICompatibleScorer.from_yaml(config)
            with self.assertRaisesRegex(ValueError, "selected LLM provider"):
                OpenAICompatibleScorer.from_yaml(config, "unknown")

        sdk = SimpleNamespace(OpenAI=Mock(), DefaultHttpxClient=Mock())
        create = sdk.OpenAI.return_value.chat.completions.create
        create.return_value = SimpleNamespace(
            model="qwen-test-resolved",
            choices=[SimpleNamespace(finish_reason="stop",
                                     message=SimpleNamespace(content="{}"))],
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10),
        )
        with patch.dict(sys.modules, {"openai": sdk}), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(scorer([]), "{}")
        sdk.DefaultHttpxClient.assert_called_once_with(trust_env=False)
        options = create.call_args.kwargs
        self.assertEqual(options["model"], "qwen-test")
        self.assertEqual(options["max_tokens"], 512)
        self.assertEqual(options["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(scorer.response_metadata["returned_model"], "qwen-test-resolved")

    def test_missing_counter_comparison_remains_unknown_with_local_reference(self):
        for row in self.history + self.shortlist:
            row["parameters"]["numRobEntries"] = 32
        self.shortlist[0]["parameters"]["numRobEntries"] = 48

        def scorer(messages):
            request = json.loads(messages[1]["content"])
            row = next(row for row in request["candidates"] if row["candidate_id"] == "12")
            signal = row["local_bottleneck_evidence"]["counter_signals"][0]
            self.assertEqual(signal["history_sample_count"], 0)
            self.assertIsNone(signal["history_median_events_per_kcycle"])
            self.assertIsNone(signal["history_percentile"])
            return {"candidate_scores": [
                {"candidate_id": row["candidate_id"], "score": 0.5, "reason": "Neutral."}
                for row in request["candidates"]
            ]}
        rank, trace = BottleneckReranker(scorer=scorer).rank(self.shortlist, self.history, self.pareto)
        self.assertEqual(rank, [13, 12, 15])
        self.assertEqual(trace["status"], "ok")

    def test_memory_prunes_forecast_dominated_candidate_with_repeated_negative_evidence(self):
        history = [
            measured("a", 1, [1.25, 0.3, 1.6e6]),
            measured("b", 2, [1.0, 0.5, 2e6]),
            measured("c", 2, [0.9, 0.6, 2.2e6]),
        ]
        for row, fetch_width in zip(history, [4, 4, 8]):
            row["parameters"]["fetchWidth"] = fetch_width
        shortlist = self.shortlist + [candidate(17, 2, 0.005)]
        shortlist[-1]["parameters"]["fetchWidth"] = 8
        shortlist[-1]["mean"] = [0.6, 0.7, 2.5e6]

        def scorer(messages):
            request = json.loads(messages[1]["content"])
            self.assertEqual({row["candidate_id"] for row in request["candidates"]}, {"12", "13", "15"})
            return {"candidate_scores": [
                {"candidate_id": row["candidate_id"], "score": 0.5, "reason": "Neutral."}
                for row in request["candidates"]
            ]}

        rank, trace = BottleneckReranker(scorer=scorer).rank(shortlist, history, history[:1])
        self.assertEqual(trace["status"], "ok")
        self.assertEqual(trace["pruned_ids"], [17])
        self.assertEqual(rank[-1], 17)

    def test_frontier_evidence_adds_context_and_keeps_original_fusion(self):
        shortlist = self.shortlist + [candidate(17, 2, 0.005)]
        shortlist[0]["frontier_evidence"] = {
            "mean_gain_relative": 0.4,
            "probability_of_gain": 0.3,
            "relative_ehvi": 0.5,
            "conditional_gain_relative": 0.7,
            "overlap_with": [
                {"candidate_id": 13, "smaller_volume_overlap": 0.9},
                {"candidate_id": "17", "smaller_volume_overlap": 0.8},
                {"candidate_id": 12, "smaller_volume_overlap": 1.0},
                {"candidate_id": 888, "smaller_volume_overlap": 0.2},
            ],
        }
        score_by_id = {"12": 0.8, "13": 0.3, "15": 0.5}

        def scorer(messages):
            self.assertEqual(messages[0]["content"], SYSTEM_PROMPT)
            request = json.loads(messages[1]["content"])
            by_id = {row["candidate_id"]: row for row in request["candidates"]}
            self.assertEqual(set(by_id), set(score_by_id))
            self.assertEqual(by_id["12"]["frontier_evidence"], {
                "mean_gain_relative": 0.4,
                "probability_of_gain": 0.3,
                "relative_ehvi": 0.5,
                "conditional_gain_relative": 0.7,
                "overlap_with": [{"candidate_id": "13", "smaller_volume_overlap": 0.9}],
            })
            return {"candidate_scores": [
                {"candidate_id": cid, "score": score, "reason": "Evidence supports the trade-off."}
                for cid, score in score_by_id.items()
            ]}

        def prune(candidates, _outcomes):
            return candidates[:-1], [candidates[-1].id]

        with patch("pbbo.bottleneck.paper_reranker._prune_candidates", side_effect=prune):
            rank, trace = BottleneckReranker(scorer=scorer).rank(shortlist, self.history, self.pareto)
        self.assertEqual(trace["status"], "ok")
        self.assertEqual(rank, [12, 15, 13, 17])
        self.assertAlmostEqual(trace["candidate_scores"]["12"]["final_score"], 0.2 * 0.5 + 0.8 * 0.8)

    def test_grounded_evidence_calibrates_prompt_and_keeps_paper_fusion(self):
        self.shortlist[0]["frontier_evidence"] = {
            "mean_gain_relative": 0.4,
            "probability_of_gain": 0.3,
            "relative_ehvi": 0.5,
            "conditional_gain_relative": 0.7,
        }
        self.shortlist[2]["ehvi"] = 0
        self.shortlist[2]["frontier_evidence"] = {
            "mean_gain_relative": 0.0,
            "probability_of_gain": 0.0,
            "relative_ehvi": 0.0,
            "conditional_gain_relative": 0.0,
        }

        def scorer(messages):
            prompt = messages[0]["content"]
            self.assertIn("Start each candidate at 0.50", prompt)
            self.assertIn("Relative EHVI already contributes to the final", prompt)
            self.assertIn("Return one JSON object with candidate_scores", prompt)
            request = json.loads(messages[1]["content"])
            forecasts = {row["candidate_id"]: row["frontier_evidence"] for row in request["candidates"]
                         if "frontier_evidence" in row}
            self.assertEqual(forecasts["12"]["probability_of_gain"], 0.3)
            self.assertEqual(forecasts["12"]["relative_ehvi"], 0.5)
            self.assertEqual(forecasts["12"]["conditional_gain_relative"], 0.7)
            self.assertEqual(forecasts["15"]["conditional_gain_relative"], 0)
            return {"candidate_scores": [
                {"candidate_id": row["candidate_id"], "score": 0.5, "reason": "No additional evidence."}
                for row in request["candidates"]
            ]}

        rank, trace = BottleneckReranker(scorer=scorer).rank(self.shortlist, self.history, self.pareto)
        self.assertEqual(trace["status"], "ok")
        self.assertEqual(rank, [13, 12, 15])
        self.assertEqual(trace["beta"], 0.6)
        self.assertAlmostEqual(trace["candidate_scores"]["12"]["final_score"], 0.2 * 0.5 + 0.8 * 0.5)

    def test_grounded_evidence_rejects_invalid_and_inconsistent_forecasts(self):
        fields = {
            "mean_gain_relative": 0.4,
            "probability_of_gain": 0.3,
            "relative_ehvi": 0.5,
            "conditional_gain_relative": 0.7,
        }
        cases = [
            {**fields, "mean_gain_relative": 1.2},
            {**fields, "probability_of_gain": -0.1},
            {**fields, "probability_of_gain": float("nan")},
            {**fields, "relative_ehvi": 1.1},
            {**fields, "conditional_gain_relative": float("inf")},
            {**fields, "relative_ehvi": True},
            {key: val for key, val in fields.items() if key != "relative_ehvi"},
            {**fields, "probability_of_gain": 0.0},
        ]
        for evidence in cases:
            with self.subTest(evidence=evidence):
                self.shortlist[0]["frontier_evidence"] = evidence
                scorer = Mock()
                with self.assertRaisesRegex(ValueError, "Frontier evidence|Conditional gain"):
                    BottleneckReranker(scorer=scorer).rank(self.shortlist, self.history, self.pareto)
                scorer.assert_not_called()

    def test_forecast_batches_filter_pruned_candidates_and_keep_individual_fusion(self):
        shortlist = self.shortlist + [candidate(17, 2, 0.005)]
        group = {
            "criterion": "highest expected joint gain",
            "candidate_ids": ["12", "15"],
            "expected_gain_relative": 1.0,
            "central_gain_relative": 0.8,
        }
        batches = {"evaluation_count": 2, "groups": [group, {**group, "candidate_ids": ["13", "17"]}]}

        def scorer(messages):
            self.assertIn("Joint forecasts retain the GP's correlations", messages[0]["content"])
            self.assertIn("Score candidates individually", messages[0]["content"])
            request = json.loads(messages[1]["content"])
            self.assertEqual(request["forecast_batches"], {"evaluation_count": 2, "groups": [group]})
            return {"candidate_scores": [
                {"candidate_id": row["candidate_id"], "score": 0.5 if row["candidate_id"] == "13" else 0.75,
                 "reason": "Forecast offers complementary coverage."}
                for row in request["candidates"]
            ]}

        def prune(candidates, _outcomes):
            return candidates[:-1], [candidates[-1].id]

        with patch("pbbo.bottleneck.paper_reranker._prune_candidates", side_effect=prune):
            rank, trace = BottleneckReranker(scorer=scorer).rank(
                shortlist, self.history, self.pareto, forecast_batches=batches)
        self.assertEqual(rank, [12, 15, 13, 17])
        self.assertEqual(trace["status"], "ok")
        self.assertEqual(trace["pruned_ids"], [17])
        self.assertEqual(trace["beta"], 0.6)
        self.assertAlmostEqual(trace["candidate_scores"]["12"]["final_score"], 0.2 * 0.5 + 0.8 * 0.75)

    def test_forecast_batches_with_no_active_group_keep_original_messages(self):
        group = {
            "criterion": "unavailable candidate",
            "candidate_ids": ["12", "888"],
            "expected_gain_relative": 1.0,
            "central_gain_relative": 0.8,
        }
        recorded = []

        def scorer(messages):
            recorded.append(messages)
            return {"candidate_scores": [
                {"candidate_id": row["candidate_id"], "score": 0.5, "reason": "Neutral evidence."}
                for row in json.loads(messages[1]["content"])["candidates"]
            ]}

        for batches in (None, {"evaluation_count": 2, "groups": [group]}):
            BottleneckReranker(scorer=scorer).rank(
                self.shortlist, self.history, self.pareto, forecast_batches=batches)
        self.assertEqual(recorded[0], recorded[1])

    def test_forecast_batches_reject_malformed_active_groups(self):
        group = {
            "criterion": "highest expected joint gain",
            "candidate_ids": ["12", "15"],
            "expected_gain_relative": 1.0,
            "central_gain_relative": 0.8,
        }
        for record in ({**group, "candidate_ids": ["12", "12"]},
                       {**group, "expected_gain_relative": float("nan")},
                       {**group, "central_gain_relative": 1.1}):
            with self.subTest(record=record):
                scorer = Mock()
                with self.assertRaisesRegex(ValueError, "Forecast batch"):
                    BottleneckReranker(scorer=scorer).rank(
                        self.shortlist, self.history, self.pareto,
                        forecast_batches={"evaluation_count": 2, "groups": [record]})
                scorer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
