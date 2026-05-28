from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from drl.config import load_config
from drl.logger import RunLogger, hardware_fingerprint
from drl.metrics import GPUMonitor, StageTimer, Throughput, scaling_efficiency

DEFAULTS = dict(
    env_id="Breakout-v5",
    run_name="stage3_ddp",
    total_steps=10_000_000,
    learning_rate=2.5e-4,
    num_envs=64,
    num_steps=128,
    gamma=0.99, gae_lambda=0.95,
    num_minibatches=4, update_epochs=4,
    clip_coef=0.1, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
    anneal_lr=True, norm_adv=True,
    seed=1, use_wandb=False, log_interval=10,
    target_return=30.0, stop_at_target=False,
    lr_scale="none", lr_warmup_frac=0.05,
)


def ddp_setup():
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


@torch.no_grad()
def measure_allreduce_fraction(model, learner_step_s, world_size, device):
    if world_size <= 1:
        return 0.0
    flat = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dist.all_reduce(flat)
    torch.cuda.synchronize()
    ar = time.perf_counter() - t0
    return ar / learner_step_s if learner_step_s > 0 else 0.0


def main():
    from stages.stage1_ppo_envpool import EnvpoolEpisodeStats
    from drl.networks import AtariAgent

    cfg = load_config(DEFAULTS)
    rank, world_size, local_rank = ddp_setup()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed + rank)
    np.random.seed(cfg.seed + rank)

    logger = RunLogger(f"{cfg.run_name}_n{world_size}",
                       config={**vars(cfg), "world_size": world_size, "hw": hardware_fingerprint()},
                       use_wandb=cfg.use_wandb, is_main=is_main)
    timer = StageTimer()
    tp = Throughput()
    gpu = GPUMonitor().start() if is_main else GPUMonitor()

    import envpool
    from drl import envpool_compat as ep
    envs = envpool.make(cfg.env_id, env_type="gym", num_envs=cfg.num_envs, seed=cfg.seed + rank)
    obs_shape = envs.observation_space.shape
    agent = AtariAgent(envs.action_space.n).to(device)
    model = DDP(agent, device_ids=[local_rank]) if world_size > 1 else agent
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)
    stats = EnvpoolEpisodeStats(cfg.num_envs)

    batch_size = cfg.num_envs * cfg.num_steps
    minibatch_size = batch_size // cfg.num_minibatches
    num_updates = cfg.total_steps // (batch_size * world_size)

    obs = torch.zeros((cfg.num_steps, cfg.num_envs) + obs_shape, dtype=torch.uint8, device=device)
    actions = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.long, device=device)
    logprobs = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    rewards = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    dones = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    values = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    next_obs = torch.tensor(ep.reset_obs(envs), device=device)
    next_done = torch.zeros(cfg.num_envs, device=device)

    allreduce_frac = 0.0
    time_to_target = None
    import math
    lr_scale = {"none": 1.0, "sqrt": math.sqrt(world_size), "linear": float(world_size)}[cfg.lr_scale]
    peak_lr = cfg.learning_rate * lr_scale
    warmup = max(1, int(cfg.lr_warmup_frac * num_updates))
    if rank == 0 and cfg.lr_scale != "none":
        print(f"[lr] scale={cfg.lr_scale} (x{lr_scale:.2f}) peak_lr={peak_lr:.2e} warmup={warmup} updates")

    for update in range(1, num_updates + 1):
        if update <= warmup:
            lr = peak_lr * update / warmup
        elif cfg.anneal_lr:
            lr = peak_lr * (1 - (update - warmup) / max(1, num_updates - warmup))
        else:
            lr = peak_lr
        optimizer.param_groups[0]["lr"] = lr

        for step in range(cfg.num_steps):
            obs[step] = next_obs
            dones[step] = next_done
            with timer("inference"), torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
            values[step] = value; actions[step] = action; logprobs[step] = logprob
            with timer("env"):
                next_obs_np, reward, done, _ = ep.step(envs, action.cpu().numpy())
            rewards[step] = torch.tensor(reward, device=device).view(-1)
            stats.update(reward, done)
            with timer("transfer"):
                next_obs = torch.tensor(next_obs_np, device=device)
                next_done = torch.tensor(done, device=device, dtype=torch.float32)
            tp.add_env_steps(cfg.num_envs)

        with timer("learn"):
            with torch.no_grad():
                next_value = agent.get_value(next_obs)
                advantages = torch.zeros_like(rewards)
                lastgaelam = 0
                for t in reversed(range(cfg.num_steps)):
                    nextnonterminal = (1.0 - next_done) if t == cfg.num_steps - 1 else (1.0 - dones[t + 1])
                    nextvalues = next_value if t == cfg.num_steps - 1 else values[t + 1]
                    delta = rewards[t] + cfg.gamma * nextvalues * nextnonterminal - values[t]
                    advantages[t] = lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values

            b_obs = obs.reshape((-1,) + obs_shape)
            b_logprobs, b_actions = logprobs.reshape(-1), actions.reshape(-1)
            b_adv, b_ret, b_val = advantages.reshape(-1), returns.reshape(-1), values.reshape(-1)
            inds = np.arange(batch_size)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(inds)
                for s in range(0, batch_size, minibatch_size):
                    mb = inds[s:s + minibatch_size]
                    _, newlp, entropy, newval = model(b_obs[mb], b_actions[mb]) if world_size > 1 \
                        else agent.get_action_and_value(b_obs[mb], b_actions[mb])
                    ratio = (newlp - b_logprobs[mb]).exp()
                    adv = b_adv[mb]
                    if cfg.norm_adv:
                        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    pg = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
                    vloss = 0.5 * ((newval - b_ret[mb]) ** 2).mean()
                    loss = pg - cfg.ent_coef * entropy.mean() + cfg.vf_coef * vloss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                    optimizer.step()
            tp.add_samples(batch_size * world_size)

        if update % cfg.log_interval == 0:
            allreduce_frac = measure_allreduce_fraction(agent, timer.mean_ms("learn") / 1000.0, world_size, device)
            stop = torch.zeros(1, device=device)
            if is_main:
                mean_ret = float(np.mean(stats.completed[-100:])) if stats.completed else float("nan")
                if time_to_target is None and stats.completed and mean_ret >= cfg.target_return:
                    time_to_target = tp.elapsed
                if cfg.stop_at_target and time_to_target is not None:
                    stop[0] = 1.0
                logger.log({
                    **tp.snapshot(), **timer.fractions(), **gpu.summary(),
                    "learner/step_ms": timer.mean_ms("learn"),
                    "ddp/allreduce_frac": allreduce_frac,
                    "charts/mean_episodic_return": mean_ret,
                }, step=update * batch_size * world_size)
                print(f"[n{world_size}] upd {update}/{num_updates}  SPS {tp.sps:,.0f}  "
                      f"allreduce {allreduce_frac:.0%}  ret {mean_ret:.1f}")
            if world_size > 1:
                dist.broadcast(stop, src=0)
            if stop.item() > 0:
                break

    gpu.stop()
    if is_main:
        logger.summary({"stage": 3, "world_size": world_size, **tp.snapshot(),
                        **timer.fractions(), **gpu.summary(), "allreduce_frac": allreduce_frac,
                        "time_to_target_s": time_to_target})
    logger.close()
    envs.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
