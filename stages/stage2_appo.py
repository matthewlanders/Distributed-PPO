from __future__ import annotations

import queue as queue_lib

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn

from drl.config import load_config
from drl.logger import RunLogger, hardware_fingerprint
from drl.metrics import GPUMonitor, StageTimer, Throughput
from drl.networks import AtariAgent
from drl.vtrace import vtrace_from_logits

DEFAULTS = dict(
    env_id="Breakout-v5",
    run_name="stage2_appo",
    total_steps=10_000_000,
    learning_rate=2.5e-4,
    num_actors=4,
    num_envs=32,
    num_steps=32,
    queue_size=8,
    gamma=0.99,
    rho_clip=1.0,
    c_clip=1.0,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    param_sync_every=1,
    seed=1,
    use_wandb=False,
    log_interval=10,
    smoke=False,
)


def vtrace_losses(agent, obs, actions, behaviour_logprobs, rewards, dones,
                  bootstrap_obs, cfg):
    T, B = rewards.shape
    flat = obs.reshape((T * B,) + obs.shape[2:])
    _, target_logprobs, entropy, values = agent.get_action_and_value(flat, actions.reshape(-1))
    target_logprobs = target_logprobs.view(T, B)
    values = values.view(T, B)
    entropy = entropy.view(T, B)
    with torch.no_grad():
        bootstrap_value = agent.get_value(bootstrap_obs)

    discounts = cfg.gamma * (1.0 - dones)
    vt = vtrace_from_logits(
        behaviour_log_probs=behaviour_logprobs, target_log_probs=target_logprobs.detach(),
        discounts=discounts, rewards=rewards, values=values.detach(),
        bootstrap_value=bootstrap_value, rho_clip=cfg.rho_clip, c_clip=cfg.c_clip,
    )
    pg_loss = -(target_logprobs * vt.pg_advantages).mean()
    v_loss = 0.5 * ((values - vt.vs) ** 2).mean()
    ent_loss = entropy.mean()
    loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent_loss
    return loss, dict(pg=pg_loss.item(), v=v_loss.item(), ent=ent_loss.item())


def make_shared_params(model):
    return {k: v.detach().cpu().clone().share_memory_()
            for k, v in model.state_dict().items()}


@torch.no_grad()
def publish_params(model, shared, lock, version):
    with lock:
        sd = model.state_dict()
        for k, buf in shared.items():
            buf.copy_(sd[k])
        version.value += 1


@torch.no_grad()
def pull_params(policy, shared, lock):
    with lock:
        sd = policy.state_dict()
        for k, buf in shared.items():
            sd[k].copy_(buf)


def make_traj_slots(num_slots, cfg, obs_shape):
    T, B = cfg.num_steps, cfg.num_envs
    slots = []
    for _ in range(num_slots):
        slots.append(dict(
            obs=torch.empty((T, B) + obs_shape, dtype=torch.uint8).share_memory_(),
            actions=torch.empty((T, B), dtype=torch.long).share_memory_(),
            logprobs=torch.empty((T, B), dtype=torch.float32).share_memory_(),
            rewards=torch.empty((T, B), dtype=torch.float32).share_memory_(),
            dones=torch.empty((T, B), dtype=torch.float32).share_memory_(),
            bootstrap_obs=torch.empty((B,) + obs_shape, dtype=torch.uint8).share_memory_(),
        ))
    return slots


def _qsize(q):
    try:
        return q.qsize()
    except (NotImplementedError, OSError):
        return -1


def _acquire(q, stop_flag, timeout=1.0):
    while not stop_flag.value:
        try:
            return q.get(timeout=timeout)
        except queue_lib.Empty:
            continue
    return None


def actor_loop(actor_id, cfg, shared_params, version, lock, slots, slot_versions,
               free_q, ready_q, stop_flag, num_actions, obs_shape):
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import envpool
    torch.set_num_threads(1)

    torch.manual_seed(cfg.seed + actor_id)
    ep_threads = max(1, (os.cpu_count() or 16) // max(1, cfg.num_actors))
    envs = envpool.make(cfg.env_id, env_type="gym", num_envs=cfg.num_envs,
                        seed=cfg.seed + actor_id, num_threads=ep_threads)
    policy = AtariAgent(num_actions)
    pull_params(policy, shared_params, lock)
    local_version = version.value
    from drl import envpool_compat as ep
    next_obs = torch.tensor(ep.reset_obs(envs))

    while not stop_flag.value:
        if version.value != local_version:
            pull_params(policy, shared_params, lock)
            local_version = version.value

        idx = _acquire(free_q, stop_flag)
        if idx is None:
            break

        obs_buf, act_buf, lp_buf, rew_buf, done_buf = [], [], [], [], []
        for _ in range(cfg.num_steps):
            with torch.no_grad():
                action, logprob, _ = policy.act(next_obs)
            obs_buf.append(next_obs)
            act_buf.append(action)
            lp_buf.append(logprob)
            next_obs_np, reward, done, _ = ep.step(envs, action.numpy())
            rew_buf.append(torch.tensor(reward, dtype=torch.float32))
            done_buf.append(torch.tensor(done, dtype=torch.float32))
            next_obs = torch.tensor(next_obs_np)

        slot = slots[idx]
        slot["obs"].copy_(torch.stack(obs_buf))
        slot["actions"].copy_(torch.stack(act_buf))
        slot["logprobs"].copy_(torch.stack(lp_buf))
        slot["rewards"].copy_(torch.stack(rew_buf))
        slot["dones"].copy_(torch.stack(done_buf))
        slot["bootstrap_obs"].copy_(next_obs)
        slot_versions[idx] = local_version
        ready_q.put(idx)
    envs.close()


def smoke_test():
    cfg = load_config(DEFAULTS)
    T, B = cfg.num_steps, cfg.num_envs
    agent = AtariAgent(num_actions=6)
    obs = torch.randint(0, 256, (T, B, 4, 84, 84), dtype=torch.uint8)
    actions = torch.randint(0, 6, (T, B))
    behaviour_lp = torch.randn(T, B)
    rewards = torch.randn(T, B)
    dones = (torch.rand(T, B) < 0.05).float()
    bootstrap = torch.randint(0, 256, (B, 4, 84, 84), dtype=torch.uint8)
    loss, parts = vtrace_losses(agent, obs, actions, behaviour_lp, rewards, dones, bootstrap, cfg)
    loss.backward()
    assert torch.isfinite(loss), "non-finite loss"
    assert any(p.grad is not None for p in agent.parameters()), "no gradients flowed"
    print(f"[smoke] OK  loss={loss.item():.4f}  parts={parts}")


def main():
    cfg = load_config(DEFAULTS)
    if cfg.smoke:
        smoke_test()
        return

    mp.set_start_method("spawn", force=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import envpool
    probe = envpool.make(cfg.env_id, env_type="gym", num_envs=1, seed=cfg.seed)
    num_actions, obs_shape = probe.action_space.n, probe.observation_space.shape
    probe.close()

    logger = RunLogger(cfg.run_name, config={**vars(cfg), "hw": hardware_fingerprint()},
                       use_wandb=cfg.use_wandb)
    timer = StageTimer()
    tp = Throughput()
    gpu = GPUMonitor().start()

    learner = AtariAgent(num_actions).to(device)
    optimizer = torch.optim.Adam(learner.parameters(), lr=cfg.learning_rate, eps=1e-5)

    shared_params = make_shared_params(learner)
    version = mp.Value("i", 0)
    sync_lock = mp.Lock()
    stop_flag = mp.Value("b", False)

    num_slots = cfg.queue_size
    slots = make_traj_slots(num_slots, cfg, obs_shape)
    slot_versions = mp.Array("i", num_slots)
    free_q: mp.Queue = mp.Queue()
    ready_q: mp.Queue = mp.Queue()
    for i in range(num_slots):
        free_q.put(i)

    actors = [mp.Process(target=actor_loop,
                         args=(i, cfg, shared_params, version, sync_lock, slots,
                               slot_versions, free_q, ready_q, stop_flag,
                               num_actions, obs_shape))
              for i in range(cfg.num_actors)]
    for p in actors:
        p.start()

    samples_per_traj = cfg.num_steps * cfg.num_envs
    num_updates = cfg.total_steps // samples_per_traj
    lag_steps: list[int] = []
    try:
        for update in range(1, num_updates + 1):
            with timer("env"):
                try:
                    idx = ready_q.get(timeout=300)
                except queue_lib.Empty:
                    raise RuntimeError(
                        "Stage 2: no trajectory from actors in 300s — actors crashed "
                        "or are starved (check thread settings / num_actors)")
            slot = slots[idx]
            with timer("transfer"):
                obs = slot["obs"].to(device, non_blocking=True)
                actions = slot["actions"].to(device)
                rewards = slot["rewards"].to(device)
                dones = slot["dones"].to(device)
                behaviour_lp = slot["logprobs"].to(device)
                bootstrap_obs = slot["bootstrap_obs"].to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
            traj_version = slot_versions[idx]
            free_q.put(idx)
            lag_steps.append(version.value - traj_version)

            with timer("learn"):
                loss, parts = vtrace_losses(learner, obs, actions, behaviour_lp,
                                            rewards, dones, bootstrap_obs, cfg)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(learner.parameters(), cfg.max_grad_norm)
                optimizer.step()
            tp.add_env_steps(samples_per_traj)
            tp.add_samples(samples_per_traj)

            if update % cfg.param_sync_every == 0:
                publish_params(learner, shared_params, sync_lock, version)

            if update % cfg.log_interval == 0:
                logger.log({
                    **tp.snapshot(), **timer.fractions(), **gpu.summary(),
                    "learner/step_ms": timer.mean_ms("learn"),
                    "queue/depth": _qsize(ready_q),
                    "queue/free_slots": _qsize(free_q),
                    "queue/policy_lag_steps": float(np.mean(lag_steps[-100:])),
                    "losses/policy_loss": parts["pg"], "losses/value_loss": parts["v"],
                }, step=update * samples_per_traj)
                print(f"upd {update}/{num_updates}  SPS {tp.sps:,.0f}  qdepth {_qsize(ready_q)}  "
                      f"lag {np.mean(lag_steps[-100:]):.1f}  "
                      f"[learn {timer.fractions()['learn']:.0%} wait {timer.fractions()['env']:.0%}]")
    finally:
        stop_flag.value = True
        for p in actors:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        gpu.stop()
        logger.summary({"stage": 2, **tp.snapshot(), **timer.fractions(), **gpu.summary(),
                        "mean_policy_lag": float(np.mean(lag_steps)) if lag_steps else 0.0})
        logger.close()


if __name__ == "__main__":
    main()
