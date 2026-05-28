from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from drl.config import load_config
from drl.logger import RunLogger, hardware_fingerprint
from drl.metrics import GPUMonitor, StageTimer, Throughput
from drl.networks import AtariAgent

DEFAULTS = dict(
    env_id="Breakout-v5",
    run_name="stage1_ppo_envpool",
    total_steps=10_000_000,
    learning_rate=2.5e-4,
    num_envs=64,
    num_steps=128,
    gamma=0.99,
    gae_lambda=0.95,
    num_minibatches=4,
    update_epochs=4,
    clip_coef=0.1,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    anneal_lr=True,
    norm_adv=True,
    clip_vloss=True,
    target_return=50.0,
    stop_at_target=False,
    frameskip=4,
    seed=1,
    use_wandb=False,
    log_interval=10,
)


class EnvpoolEpisodeStats:

    def __init__(self, num_envs):
        self.ret = np.zeros(num_envs)
        self.completed: list[float] = []

    def update(self, reward, done):
        self.ret += reward
        for i, d in enumerate(done):
            if d:
                self.completed.append(float(self.ret[i]))
                self.ret[i] = 0.0


def main():
    cfg = load_config(DEFAULTS)
    batch_size = cfg.num_envs * cfg.num_steps
    minibatch_size = batch_size // cfg.num_minibatches
    num_updates = cfg.total_steps // batch_size

    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger = RunLogger(cfg.run_name, config={**vars(cfg), "hw": hardware_fingerprint()},
                       use_wandb=cfg.use_wandb)
    timer = StageTimer()
    tp = Throughput(frameskip=cfg.frameskip)
    gpu = GPUMonitor().start()

    import envpool
    from drl import envpool_compat as ep
    envs = envpool.make(cfg.env_id, env_type="gym", num_envs=cfg.num_envs, seed=cfg.seed)
    obs_shape = envs.observation_space.shape
    num_actions = envs.action_space.n
    agent = AtariAgent(num_actions).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)
    stats = EnvpoolEpisodeStats(cfg.num_envs)

    obs = torch.zeros((cfg.num_steps, cfg.num_envs) + obs_shape, dtype=torch.uint8, device=device)
    actions = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.long, device=device)
    logprobs = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    rewards = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    dones = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    values = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)

    next_obs = torch.tensor(ep.reset_obs(envs), device=device)
    next_done = torch.zeros(cfg.num_envs, device=device)
    global_step = 0
    time_to_target = None

    for update in range(1, num_updates + 1):
        if cfg.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate

        for step in range(cfg.num_steps):
            global_step += cfg.num_envs
            obs[step] = next_obs
            dones[step] = next_done
            with timer("inference"), torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
            values[step] = value
            actions[step] = action
            logprobs[step] = logprob

            with timer("env"):
                next_obs_np, reward, done, info = ep.step(envs, action.cpu().numpy())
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
                    if t == cfg.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones[t + 1]
                        nextvalues = values[t + 1]
                    delta = rewards[t] + cfg.gamma * nextvalues * nextnonterminal - values[t]
                    advantages[t] = lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values

            b_obs = obs.reshape((-1,) + obs_shape)
            b_logprobs = logprobs.reshape(-1)
            b_actions = actions.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values.reshape(-1)

            b_inds = np.arange(batch_size)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb = b_inds[start:start + minibatch_size]
                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb], b_actions[mb])
                    logratio = newlogprob - b_logprobs[mb]
                    ratio = logratio.exp()
                    mb_adv = b_advantages[mb]
                    if cfg.norm_adv:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef),
                    ).mean()
                    if cfg.clip_vloss:
                        v_clipped = b_values[mb] + torch.clamp(newvalue - b_values[mb], -cfg.clip_coef, cfg.clip_coef)
                        v_loss = 0.5 * torch.max((newvalue - b_returns[mb]) ** 2, (v_clipped - b_returns[mb]) ** 2).mean()
                    else:
                        v_loss = 0.5 * ((newvalue - b_returns[mb]) ** 2).mean()
                    loss = pg_loss - cfg.ent_coef * entropy.mean() + cfg.vf_coef * v_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                    optimizer.step()
            tp.add_samples(batch_size)

        mean_ret = float(np.mean(stats.completed[-100:])) if stats.completed else float("nan")
        if time_to_target is None and stats.completed and mean_ret >= cfg.target_return:
            time_to_target = tp.elapsed
            if cfg.stop_at_target:
                print(f"reached target return {cfg.target_return} in {time_to_target:.1f}s; stopping")
                break
        if update % cfg.log_interval == 0 or update == num_updates:
            logger.log({
                **tp.snapshot(), **timer.fractions(), **gpu.summary(),
                "learner/step_ms": timer.mean_ms("learn"),
                "charts/mean_episodic_return": mean_ret,
                "losses/value_loss": v_loss.item(), "losses/policy_loss": pg_loss.item(),
            }, step=global_step)
            print(f"upd {update}/{num_updates}  step {global_step}  SPS {tp.sps:,.0f}  "
                  f"FPS {tp.env_fps:,.0f}  ret {mean_ret:.1f}  "
                  f"[env {timer.fractions()['env']:.0%} inf {timer.fractions()['inference']:.0%} "
                  f"learn {timer.fractions()['learn']:.0%}]")

    gpu.stop()
    logger.summary({
        "stage": 1, **tp.snapshot(), **timer.fractions(), **gpu.summary(),
        "final_mean_return": mean_ret, "time_to_target_s": time_to_target,
    })
    logger.close()
    envs.close()


if __name__ == "__main__":
    main()
