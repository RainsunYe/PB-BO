"""Joint shortlist hypervolume evidence from the task-wise GP posteriors."""

import math
from itertools import combinations

import torch
from botorch.utils.multi_objective.box_decompositions import FastNondominatedPartitioning


def _joint_scenarios(mean, std, covariance):
    # Rescale each objective's correlation to the same marginals used for EHVI.
    covariance = covariance.to(mean)
    diagonal = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
    safe_diagonal = torch.where(diagonal > 0, diagonal, 1.0)
    correlation = ((covariance + covariance.transpose(-1, -2)) * 0.5
                   / safe_diagonal.unsqueeze(-1) / safe_diagonal.unsqueeze(-2))
    available = diagonal > 0
    correlation = torch.where(available.unsqueeze(-1) & available.unsqueeze(-2), correlation, 0.0)
    correlation.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    factor, info = torch.linalg.cholesky_ex(correlation)
    if info.any():
        eigenvalues, eigenvectors = torch.linalg.eigh(correlation)
        projected = eigenvectors * eigenvalues.clamp_min(0).sqrt().unsqueeze(-2)
        factor = torch.where((info != 0)[:, None, None], projected, factor)
    factor = factor / factor.norm(dim=-1, keepdim=True)

    n, objectives = mean.shape
    sobol = torch.quasirandom.SobolEngine(objectives * n, scramble=True, seed=0)
    unit = sobol.draw(128, dtype=mean.dtype).to(mean.device)
    eps = torch.finfo(unit.dtype).eps
    normal = torch.special.ndtri(unit.clamp(eps, 1 - eps)).reshape(-1, n, objectives)
    correlated = torch.matmul(normal.permute(2, 0, 1), factor.transpose(-1, -2))
    return mean + correlated.permute(1, 2, 0) * std


def _candidate_evidence(ids, intersections):
    singles = [intersections[(i,)] for i in range(len(ids))]
    mean_scale = max(central for _, central in singles) or 1.0
    evidence = {}
    for i, (expected, central) in enumerate(singles):
        overlaps = []
        for j, (other_expected, _) in enumerate(singles):
            if i == j:
                continue
            smaller = min(expected, other_expected)
            shared = intersections[(min(i, j), max(i, j))][0]
            if smaller > 0 and shared > 0:
                overlap = min(shared / smaller, 1.0)
                overlaps.append((j, overlap))
        overlaps.sort(key=lambda pair: -pair[1])
        evidence[str(ids[i])] = {
            "mean_gain_relative": round(central / mean_scale, 4),
            "overlap_with": [{"candidate_id": str(ids[j]), "smaller_volume_overlap": round(overlap, 4)}
                             for j, overlap in overlaps[:3]],
        }
    return evidence


def forecast_batches(mean, std, ids, observed, ref, count, covariance):
    """Estimate joint gains and overlaps for the EHVI shortlist under correlated draws."""
    if covariance.shape != (mean.shape[-1], len(ids), len(ids)):
        raise ValueError("Expected a covariance matrix for each objective over all supplied candidates")

    # The paper's default shortlist is 12 with a batch of up to three.
    mean, std, ids = mean[:12], std[:12], ids[:12]
    count = min(count, 3, len(ids))
    if count <= 0:
        return {"evaluation_count": 0, "groups": [], "candidate_evidence": {}}
    covariance = covariance[:, :len(ids), :len(ids)]
    partition = FastNondominatedPartitioning(ref_point=ref, Y=observed)
    lower, upper = partition.get_hypercell_bounds()
    outcomes = torch.cat([mean.unsqueeze(0), _joint_scenarios(mean, std, covariance)])

    # Dominated volumes intersect at the componentwise minimum. The same
    # intersections give both the candidate overlaps and the batch unions.
    intersections = {}
    for size in range(1, min(len(ids), max(2, count)) + 1):
        subsets = list(combinations(range(len(ids)), size))
        indices = torch.tensor(subsets, dtype=torch.long, device=mean.device)
        for start in range(0, len(subsets), 32):
            members = indices[start:start + 32]
            shared = outcomes[:, members, :].amin(dim=2)
            widths = (torch.minimum(shared[:, :, None, :], upper) - lower).clamp_min(0)
            volume = widths.prod(dim=-1).sum(dim=-1)
            for subset, expected, central in zip(
                subsets[start:start + 32], volume[1:].mean(dim=0).tolist(), volume[0].tolist()
            ):
                intersections[subset] = (expected, central)

    gains = {}
    for batch in combinations(range(len(ids)), count):
        gains[batch] = tuple(max(0.0, math.fsum(
            (-1) ** (size - 1) * intersections[group][objective]
            for size in range(1, count + 1) for group in combinations(batch, size)
        )) for objective in range(2))
    expected_best = max(gains, key=lambda batch: gains[batch])
    central_best = max(gains, key=lambda batch: gains[batch][::-1])
    lead_best = max((batch for batch in gains if 0 in batch), key=lambda batch: gains[batch])
    expected_scale = gains[expected_best][0] or 1.0
    central_scale = gains[central_best][1] or 1.0
    groups = []
    seen = set()
    for criterion, batch in (("joint_expected_gain", expected_best),
                             ("joint_gain_at_prediction_means", central_best),
                             ("joint_expected_gain_with_acquisition_leader", lead_best)):
        if batch in seen:
            continue
        seen.add(batch)
        expected, central = gains[batch]
        groups.append({
            "criterion": criterion, "candidate_ids": [str(ids[i]) for i in batch],
            "expected_gain_relative": round(expected / expected_scale, 4),
            "central_gain_relative": round(central / central_scale, 4),
        })
    return {"evaluation_count": count, "groups": groups,
            "candidate_evidence": _candidate_evidence(ids, intersections)}
