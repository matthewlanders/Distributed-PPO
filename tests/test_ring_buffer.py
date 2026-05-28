import multiprocessing as mp
from types import SimpleNamespace

import torch

from stages.stage2_appo import make_traj_slots, _qsize


CFG = SimpleNamespace(num_steps=4, num_envs=3)
OBS_SHAPE = (4, 84, 84)


def test_slot_round_trip():
    slots = make_traj_slots(2, CFG, OBS_SHAPE)
    free_q, ready_q = mp.Queue(), mp.Queue()
    for i in range(2):
        free_q.put(i)

    idx = free_q.get()
    obs = torch.randint(0, 256, (CFG.num_steps, CFG.num_envs) + OBS_SHAPE, dtype=torch.uint8)
    rewards = torch.randn(CFG.num_steps, CFG.num_envs)
    slots[idx]["obs"].copy_(obs)
    slots[idx]["rewards"].copy_(rewards)
    ready_q.put(idx)

    ridx = ready_q.get()
    assert ridx == idx
    assert torch.equal(slots[ridx]["obs"], obs), "obs did not survive the ring buffer"
    assert torch.allclose(slots[ridx]["rewards"], rewards)
    free_q.put(ridx)

    assert {free_q.get(), free_q.get()} == {0, 1}


def test_slots_are_shared_memory():
    slots = make_traj_slots(1, CFG, OBS_SHAPE)
    assert all(t.is_shared() for t in slots[0].values())


def test_qsize_never_raises():
    q = mp.Queue()
    q.put(1)
    assert _qsize(q) in (-1, 1)
