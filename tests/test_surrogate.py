import copy
import unittest
from types import SimpleNamespace

import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume

from pbbo.model import MeanPredictor, TextValueProjection, alignment_loss
from pbbo.search import (
    _candidate_gain_evidence, _positive_improvement_probability,
    expected_hypervolume_improvement,
)
from pbbo.training import Surrogate


class PaperSurrogateTests(unittest.TestCase):
    def test_alignment_treats_same_values_across_configurations_as_positive(self):
        features = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])[:, None, :]
        ids = torch.tensor([[0], [0], [1]])
        result = alignment_loss(features, features, ids, temperature=1.0)
        expected = (1 + 4 / (5 * torch.exp(torch.tensor(1.0)))).log()
        torch.testing.assert_close(result, expected)

    def test_single_module_alignment_retains_parameter_state(self):
        mask = torch.zeros(26, 14, dtype=torch.bool)
        mask[torch.arange(26), torch.arange(26) % 14] = True
        graphs = [dict(op_features=[[1.]], port_features=[[1.]], bundle_features=[[1.]])] * 14
        torch.manual_seed(172)
        model = MeanPredictor(SimpleNamespace(mask=mask, graphs=graphs)).eval()
        self.assertIsInstance(model.text_value, TextValueProjection)
        batch = {"text": torch.zeros(3, 26, 128), "value": torch.zeros(3, 26, 2)}
        batch["value"][1, 1, 0] = 1
        batch["value"][2, 0, 0] = 1
        with torch.no_grad():
            _, routed = model.align(batch)
        torch.testing.assert_close(routed[0, 0], routed[1, 0])
        self.assertFalse(torch.allclose(routed[0, 0], routed[2, 0]))

    def test_ehvi_matches_exact_hv_for_deterministic_predictions(self):
        frontier = torch.tensor([[0.2, 0.8, 0.4], [0.7, 0.2, 0.6]], dtype=torch.double)
        candidates = torch.tensor([[0.6, 0.6, 0.8], [0.1, 0.1, 0.1], [0.9, 0.9, 0.9]],
                                  dtype=torch.double)
        ref = torch.zeros(3, dtype=torch.double)
        hv = Hypervolume(ref)
        baseline = hv.compute(frontier)
        expected = torch.tensor([hv.compute(torch.cat([frontier, x[None]])) - baseline
                                 for x in candidates], dtype=torch.double)
        result = expected_hypervolume_improvement(candidates, torch.zeros_like(candidates), frontier, ref)
        torch.testing.assert_close(result, expected)

    def test_gain_probability_excludes_observed_dominated_volume(self):
        mean = torch.zeros(1, 3, dtype=torch.double)
        ref = mean[0]
        frontier = torch.ones_like(mean)
        p = _positive_improvement_probability(mean, frontier, frontier, ref)
        expected = 0.125 - (torch.special.ndtr(frontier[0, 0]) - 0.5).pow(3)
        torch.testing.assert_close(p, expected[None])

    def test_gain_probability_handles_deterministic_points_on_boundaries(self):
        means = torch.tensor([[0., 0.5, 0.5], [1., 1., 1.], [1., 1., 1.1]], dtype=torch.double)
        ref = torch.zeros_like(means[0])
        p = _positive_improvement_probability(means, torch.zeros_like(means), means[1:2], ref)
        torch.testing.assert_close(p, means.new_tensor([0., 0., 1.]))

    def test_candidate_gain_evidence_handles_zero_probability(self):
        means = torch.tensor([[1., 1., 1.], [2., 2., 2.]], dtype=torch.double)
        std = torch.zeros_like(means)
        ref = torch.zeros(3, dtype=torch.double)
        frontier = torch.full_like(means[:1], 1.5)
        ehvi = expected_hypervolume_improvement(means, std, frontier, ref)
        evidence = _candidate_gain_evidence(means, std, frontier, ref, ehvi)
        self.assertEqual(evidence, [
            {"probability_of_gain": 0.0, "relative_ehvi": 0.0, "conditional_gain_relative": 0.0},
            {"probability_of_gain": 1.0, "relative_ehvi": 1.0, "conditional_gain_relative": 1.0},
        ])

    def test_surrogate_head_update_adapts_means_without_accumulating_drift(self):
        torch.manual_seed(0)
        surrogate = Surrogate.__new__(Surrogate)
        surrogate.device = torch.device("cpu")
        surrogate.mean = torch.tensor([1.0, 400.0, 1.5e6])
        surrogate.std = torch.tensor([0.2, 50.0, 2.0e5])
        surrogate.model = SimpleNamespace(
            decoders=torch.nn.ModuleList(torch.nn.Linear(8, 1) for _ in range(3)),
            eval=lambda: None,
        )
        surrogate.base_decoders = copy.deepcopy(surrogate.model.decoders.state_dict())
        surrogate.reference_features = [torch.randn(12, 8) for _ in range(3)]
        true_weights = [torch.randn(8, 1) for _ in range(3)]
        surrogate.reference_targets = torch.cat(
            [x @ w for x, w in zip(surrogate.reference_features, true_weights)], dim=-1
        )
        obs_features = [torch.randn(6, 8) for _ in range(3)]
        obs_norm = torch.cat([x @ w for x, w in zip(obs_features, true_weights)], dim=-1)
        obs_targets = obs_norm * surrogate.std + surrogate.mean

        before_err = (surrogate.predict_normalized_means(obs_features) - obs_norm).square().mean()
        surrogate.update_mean_heads(obs_features, obs_targets)
        first_pred = surrogate.predict_normalized_means(obs_features)
        after_err = (first_pred - obs_norm).square().mean()
        self.assertLess(after_err, before_err)

        # Calling update_mean_heads again resets from base_decoders so results stay identical.
        surrogate.update_mean_heads(obs_features, obs_targets)
        second_pred = surrogate.predict_normalized_means(obs_features)
        torch.testing.assert_close(first_pred, second_pred)


if __name__ == "__main__":
    unittest.main()
