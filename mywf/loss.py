"""Differentiable first-stop distribution and joint early-stop loss."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class EarlyStopLoss:
    total: torch.Tensor
    expected_ce: torch.Tensor
    auxiliary_ce: torch.Tensor
    expected_cost: torch.Tensor


def first_stop_distribution(
    stop_logits: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Convert per-step hazard logits into first-stop probability mass.
    
    For non-final steps: p[t] = survival[t] × sigmoid(logit[t])
    For the final valid step: absorbs remaining survival mass.
    
    Args:
        stop_logits: [B, T] raw logits from StopHead
        valid_mask: [B, T] bool, True for valid steps (contiguous prefix)
    Returns:
        [B, T] probability distribution summing to 1 per row
    """
    B, T = stop_logits.shape
    safe = torch.where(valid_mask, stop_logits, torch.zeros_like(stop_logits))
    survival = torch.ones(B, dtype=stop_logits.dtype, device=stop_logits.device)
    probs: list[torch.Tensor] = []

    for t in range(T):
        active = valid_mask[:, t]
        is_final = active & (
            torch.ones_like(active) if t == T - 1 else ~valid_mask[:, t + 1]
        )
        is_early = active & ~is_final
        hazard = torch.sigmoid(safe[:, t])
        prob = torch.where(
            is_final, survival,
            torch.where(is_early, survival * hazard, torch.zeros_like(survival)),
        )
        probs.append(prob)
        survival = torch.where(is_early, survival * (1.0 - hazard), survival)

    return torch.stack(probs, dim=1)


def compute_loss(
    logits: torch.Tensor,
    stop_logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    observed_packets: torch.Tensor,
    cost_normalizer: float = 10000.0,
    alpha_aux: float = 0.5,
    lambda_early: float = 0.5,
    expected_ce_weight: float = 1.0,
) -> EarlyStopLoss:
    """Joint loss = expected_ce + α·aux_ce + λ·expected_cost.
    
    Args:
        logits:       [B,T,K] class logits
        stop_logits:  [B,T] StopHead logits
        labels:       [B] ground-truth class indices
        valid_mask:   [B,T] bool valid steps
        observed_packets: [B,T] cumulative packet counts
        cost_normalizer:  divisor for packet cost (10000)
        alpha_aux:    auxiliary CE weight
        lambda_early: early cost weight
        expected_ce_weight: expected CE weight
    """
    B, T, K = logits.shape

    # First-stop probabilities
    probs = first_stop_distribution(stop_logits, valid_mask)  # [B,T]

    # Per-step cross-entropy (only valid steps)
    labels_expanded = labels[:, None].expand(B, T)
    flat_ce = F.cross_entropy(
        logits[valid_mask], labels_expanded[valid_mask], reduction="none"
    )
    ce = torch.zeros(B, T, dtype=flat_ce.dtype, device=logits.device)
    ce = ce.masked_scatter(valid_mask, flat_ce)

    # Expected CE: weighted by first-stop distribution
    expected_ce = (probs * ce).sum(dim=1).mean()

    # Auxiliary CE: average over all valid steps
    aux_ce = flat_ce.mean()

    # Expected cost: average observed packets at stop, normalized
    norm_cost = observed_packets.to(logits.dtype) / cost_normalizer
    expected_cost = (probs * norm_cost).sum(dim=1).mean()

    total = expected_ce_weight * expected_ce + alpha_aux * aux_ce + lambda_early * expected_cost

    return EarlyStopLoss(
        total=total,
        expected_ce=expected_ce,
        auxiliary_ce=aux_ce,
        expected_cost=expected_cost,
    )
