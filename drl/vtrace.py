from __future__ import annotations

from typing import NamedTuple

import torch


class VTraceReturns(NamedTuple):
    vs: torch.Tensor
    pg_advantages: torch.Tensor


@torch.no_grad()
def vtrace_from_logits(
    behaviour_log_probs: torch.Tensor,
    target_log_probs: torch.Tensor,
    discounts: torch.Tensor,
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_value: torch.Tensor,
    rho_clip: float = 1.0,
    c_clip: float = 1.0,
) -> VTraceReturns:
    log_rhos = target_log_probs - behaviour_log_probs
    rhos = torch.exp(log_rhos)
    clipped_rhos = torch.clamp(rhos, max=rho_clip)
    cs = torch.clamp(rhos, max=c_clip)

    values_t_plus_1 = torch.cat(
        [values[1:], bootstrap_value.unsqueeze(0)], dim=0
    )
    deltas = clipped_rhos * (rewards + discounts * values_t_plus_1 - values)

    T = rewards.shape[0]
    acc = torch.zeros_like(bootstrap_value)
    vs_minus_v = torch.empty_like(values)
    for t in range(T - 1, -1, -1):
        acc = deltas[t] + discounts[t] * cs[t] * acc
        vs_minus_v[t] = acc
    vs = vs_minus_v + values

    vs_t_plus_1 = torch.cat([vs[1:], bootstrap_value.unsqueeze(0)], dim=0)
    pg_advantages = clipped_rhos * (rewards + discounts * vs_t_plus_1 - values)

    return VTraceReturns(vs=vs, pg_advantages=pg_advantages)
