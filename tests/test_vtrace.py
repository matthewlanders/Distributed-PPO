import torch

from drl.vtrace import vtrace_from_logits


def _nstep_return(rewards, discounts, bootstrap_value):
    T = rewards.shape[0]
    vs = torch.empty_like(rewards)
    nxt = bootstrap_value
    for t in range(T - 1, -1, -1):
        vs[t] = rewards[t] + discounts[t] * nxt
        nxt = vs[t]
    return vs


def test_on_policy_collapses_to_nstep_return():
    torch.manual_seed(0)
    T, B = 20, 8
    rewards = torch.randn(T, B)
    values = torch.randn(T, B)
    bootstrap = torch.randn(B)
    discounts = torch.full((T, B), 0.99)
    lp = torch.randn(T, B)
    out = vtrace_from_logits(
        behaviour_log_probs=lp,
        target_log_probs=lp.clone(),
        discounts=discounts,
        rewards=rewards,
        values=values,
        bootstrap_value=bootstrap,
    )
    expected = _nstep_return(rewards, discounts, bootstrap)
    assert torch.allclose(out.vs, expected, atol=1e-5), "on-policy V-trace != n-step return"


def test_terminations_zero_the_bootstrap():
    T, B = 5, 1
    rewards = torch.ones(T, B)
    values = torch.full((T, B), 5.0)
    bootstrap = torch.full((B,), 5.0)
    discounts = torch.full((T, B), 0.99)
    discounts[2] = 0.0
    lp = torch.zeros(T, B)
    out = vtrace_from_logits(lp, lp.clone(), discounts, rewards, values, bootstrap)
    assert torch.allclose(out.vs[2], rewards[2], atol=1e-5)


def test_importance_weights_are_clipped():
    T, B = 10, 4
    torch.manual_seed(1)
    rewards = torch.randn(T, B)
    values = torch.randn(T, B)
    bootstrap = torch.randn(B)
    discounts = torch.full((T, B), 0.99)
    behaviour = torch.zeros(T, B)
    target = torch.full((T, B), 5.0)
    out_clip1 = vtrace_from_logits(behaviour, target, discounts, rewards, values, bootstrap, rho_clip=1.0, c_clip=1.0)
    out_clip10 = vtrace_from_logits(behaviour, target, discounts, rewards, values, bootstrap, rho_clip=10.0, c_clip=10.0)
    assert out_clip10.vs.abs().sum() >= out_clip1.vs.abs().sum()


def test_shapes_and_finiteness():
    T, B = 7, 3
    z = torch.randn(T, B)
    out = vtrace_from_logits(z, z + 0.1, torch.full((T, B), 0.99), z, z, torch.randn(B))
    assert out.vs.shape == (T, B)
    assert out.pg_advantages.shape == (T, B)
    assert torch.isfinite(out.vs).all() and torch.isfinite(out.pg_advantages).all()
