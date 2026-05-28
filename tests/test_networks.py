import torch

from drl.networks import AtariAgent


def test_forward_shapes_nhwc_uint8():
    agent = AtariAgent(num_actions=6)
    obs = torch.randint(0, 256, (8, 84, 84, 4), dtype=torch.uint8)
    action, logprob, entropy, value = agent.get_action_and_value(obs)
    assert action.shape == (8,)
    assert logprob.shape == (8,)
    assert value.shape == (8,)


def test_forward_shapes_nchw_float():
    agent = AtariAgent(num_actions=4)
    obs = torch.rand(5, 4, 84, 84)
    a, lp, v = agent.act(obs)
    assert a.shape == (5,) and lp.shape == (5,) and v.shape == (5,)


def test_value_only_path():
    agent = AtariAgent(num_actions=4)
    obs = torch.randint(0, 256, (3, 84, 84, 4), dtype=torch.uint8)
    assert agent.get_value(obs).shape == (3,)


def test_log_prob_matches_given_action():
    agent = AtariAgent(num_actions=4)
    obs = torch.rand(6, 4, 84, 84)
    a, _, _ = agent.act(obs)
    _, lp, _, _ = agent.get_action_and_value(obs, a)
    assert lp.shape == (6,) and torch.isfinite(lp).all()
