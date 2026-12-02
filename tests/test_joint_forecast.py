import unittest

import torch

from pbbo.joint_forecast import _joint_scenarios, forecast_batches
from pbbo.model import fit_gps
from pbbo.training import Surrogate


class JointForecastTests(unittest.TestCase):
    def test_correlated_alternatives_reduce_batch_diversification(self):
        means = torch.tensor([[1., 1., 1.], [1., 1., 1.], [0.1, 2., 1.]], dtype=torch.double)
        std = torch.zeros_like(means)
        std[:2, 0] = 0.45
        independent = torch.diag_embed(std.T.square())
        correlated = independent.clone()
        correlated[0, 0, 1] = correlated[0, 1, 0] = independent[0, 0, 0]
        ref = torch.zeros_like(means[0])
        args = means, std, [1, 2, 3], means[:0], ref, 2

        separate = forecast_batches(*args, independent)
        shared = forecast_batches(*args, correlated)
        self.assertEqual(separate["groups"][0]["candidate_ids"], ["1", "2"])
        self.assertEqual(shared["groups"][0]["candidate_ids"], ["1", "3"])
        self.assertLess(separate["candidate_evidence"]["1"]["overlap_with"][0]["smaller_volume_overlap"], 0.9)
        self.assertEqual(shared["candidate_evidence"]["1"]["overlap_with"][0],
                         {"candidate_id": "2", "smaller_volume_overlap": 1.0})

    def test_one_selection_still_reports_overlaps(self):
        means = torch.tensor([[1., 1., 1.], [0.5, 1., 1.]], dtype=torch.double)
        result = forecast_batches(means, torch.zeros_like(means), [1, 2], means[:0],
                                  torch.zeros_like(means[0]), 1, means.new_zeros(3, 2, 2))

        self.assertEqual(result["evaluation_count"], 1)
        self.assertEqual(result["groups"][0]["candidate_ids"], ["1"])
        self.assertEqual(result["candidate_evidence"]["2"], {
            "mean_gain_relative": 0.5,
            "overlap_with": [{"candidate_id": "1", "smaller_volume_overlap": 1.0}],
        })

    def test_near_singular_covariance_preserves_ehvi_marginal_scales(self):
        means = torch.zeros(2, 3, dtype=torch.double)
        std = torch.tensor([[0.25, 0., 2.], [0.5, 0., 0.1]], dtype=torch.double)
        covariance = torch.tensor([[[1., 2. + 1e-12], [2. + 1e-12, 4.]],
                                   [[0., 0.], [0., 0.]], [[8., 0.], [0., 5.]]], dtype=torch.double)

        scenarios = _joint_scenarios(means, std, covariance)
        torch.testing.assert_close(scenarios[:, 0, 0] * 2, scenarios[:, 1, 0])
        torch.testing.assert_close(scenarios[:, :, 1], torch.zeros_like(scenarios[:, :, 1]))
        torch.testing.assert_close(scenarios.std(dim=0, unbiased=False), std, rtol=0.05, atol=1e-10)

    def test_surrogate_covariance_uses_likelihood(self):
        train = torch.linspace(0, 1, 6, dtype=torch.double).reshape(-1, 1)
        targets = torch.cat([train.sin(), train.cos(), train.square()], dim=1)
        query = [train.new_tensor([[0.25], [0.75]])] * 3
        surrogate = Surrogate.__new__(Surrogate)
        surrogate.gps = fit_gps([train] * 3, targets, steps=0)
        surrogate.std = train.new_tensor([2., 3., 4.])
        covariance = surrogate.predictive_covariances(query)
        normalized_stddev = surrogate.stddev(query) / surrogate.std

        torch.testing.assert_close(covariance.diagonal(dim1=-2, dim2=-1).T, normalized_stddev.square())
        for gp, features, posterior in zip(surrogate.gps, query, covariance):
            with torch.no_grad():
                likelihood_covariance = posterior - gp(features).covariance_matrix
            torch.testing.assert_close(likelihood_covariance, torch.eye(2, dtype=train.dtype) * gp.likelihood.noise)


if __name__ == "__main__":
    unittest.main()
