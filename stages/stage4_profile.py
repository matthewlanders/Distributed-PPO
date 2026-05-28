from __future__ import annotations

import time

import numpy as np
import torch

from drl.config import load_config
from drl.networks import AtariAgent
from drl.profiling import nsys_command, torch_profile

DEFAULTS = dict(
    run_name="stage4_profile",
    num_envs=64, num_steps=128, iters=50, optimize=False, seed=1,
)


def make_obs_batch(cfg):
    return np.random.randint(0, 256, (cfg.num_envs, 4, 84, 84), dtype=np.uint8)


def transfer_naive(np_obs, device):
    return torch.tensor(np_obs, device=device)


_PINNED = {}


def transfer_pinned_async(np_obs, device):
    key = np_obs.shape
    if key not in _PINNED:
        _PINNED[key] = torch.empty(np_obs.shape, dtype=torch.uint8).pin_memory()
    host = _PINNED[key]
    host.copy_(torch.from_numpy(np_obs))
    return host.to(device, non_blocking=True)


def main():
    cfg = load_config(DEFAULTS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    agent = AtariAgent(num_actions=6).to(device)
    transfer = transfer_pinned_async if cfg.optimize else transfer_naive

    for _ in range(5):
        obs = transfer(make_obs_batch(cfg), device)
        agent.get_value(obs)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t_transfer = t_compute = 0.0
    t0 = time.perf_counter()
    with torch_profile(active=min(cfg.iters, 10)) as step:
        for _ in range(cfg.iters):
            np_obs = make_obs_batch(cfg)
            ta = time.perf_counter()
            obs = transfer(np_obs, device)
            tb = time.perf_counter()
            with torch.no_grad():
                agent.act(obs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tc = time.perf_counter()
            t_transfer += tb - ta
            t_compute += tc - tb
            step()
    wall = time.perf_counter() - t0
    sps = cfg.iters * cfg.num_envs / wall

    print("\n=== Stage 4 micro-benchmark ===")
    print(f"mode           : {'pinned+async' if cfg.optimize else 'naive blocking'}")
    print(f"device         : {device}")
    print(f"transfer/iter  : {1000 * t_transfer / cfg.iters:.3f} ms")
    print(f"compute/iter   : {1000 * t_compute / cfg.iters:.3f} ms")
    print(f"throughput     : {sps:,.0f} obs/s")
    print("\nDeep pass command (run on the cluster):")
    print("  " + " ".join(nsys_command("stages.stage3_ddp")))


if __name__ == "__main__":
    main()
