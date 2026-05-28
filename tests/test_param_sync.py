import multiprocessing as mp

import torch

from drl.networks import AtariAgent
from stages.stage2_appo import make_shared_params, publish_params, pull_params


def test_publish_pull_round_trip():
    learner = AtariAgent(num_actions=6)
    actor = AtariAgent(num_actions=6)
    shared = make_shared_params(learner)
    version = mp.Value("i", 0)
    lock = mp.Lock()

    with torch.no_grad():
        for p in learner.parameters():
            p.add_(torch.randn_like(p))

    assert not torch.allclose(
        learner.actor.weight, actor.actor.weight
    ), "test setup: weights should differ before sync"

    publish_params(learner, shared, lock, version)
    assert version.value == 1
    pull_params(actor, shared, lock)

    for (kl, vl), (ka, va) in zip(learner.state_dict().items(), actor.state_dict().items()):
        assert kl == ka
        assert torch.allclose(vl, va), f"param {kl} did not sync"


def test_shared_buffers_are_shared_memory():
    agent = AtariAgent(num_actions=4)
    shared = make_shared_params(agent)
    assert all(t.is_shared() for t in shared.values()), "buffers must be in shared memory"
