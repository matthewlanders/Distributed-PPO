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
    env_id="BreakoutNoFrameskip-v4",
    run_name="stage0_ppo_atari",
    total_steps=10_000_000,
    learning_rate=2.5e-4,
    num_envs=8,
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
    frameskip=4,
    seed=1,
    use_wandb=False,
    log_interval=10,
)


def make_env(env_id, idx, seed):
    import gymnasium as gym

    def thunk():
        env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.AtariPreprocessing(
            env, noop_max=30, frame_skip=1, screen_size=84,
            terminal_on_life_loss=True, grayscale_obs=True, scale_obs=False,
        ) if "NoFrameskip" in env_id else env
        env = gym.wrappers.FrameStack(env, 4)
        env.action_space.seed(seed + idx)
        return env

    return thunk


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

    import gymnasium as gym
    envs = gym.vector.SyncVectorEnv([make_env(cfg.env_id, i, cfg.seed) for i in range(cfg.num_envs)])
    agent = AtariAgent(envs.single_action_space.n).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)

    obs = torch.zeros((cfg.num_steps, cfg.num_envs) + envs.single_observation_space.shape, device=device)
    actions = torch.zeros((cfg.num_steps, cfg.num_envs), device=device, dtype=torch.long)
    logprobs = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    rewards = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    dones = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    values = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)

    next_obs, _ = envs.reset(seed=cfg.seed)
    next_obs = torch.tensor(np.array(next_obs), device=device)
    next_done = torch.zeros(cfg.num_envs, device=device)
    global_step = 0
    time_to_target = None
    recent_returns: list[float] = []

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
                next_obs_np, reward, term, trunc, info = envs.step(action.cpu().numpy())
            done = np.logical_or(term, trunc)
            rewards[step] = torch.tensor(reward, device=device).view(-1)
            with timer("transfer"):
                next_obs = torch.tensor(np.array(next_obs_np), device=device)
                next_done = torch.tensor(done, device=device, dtype=torch.float32)
            tp.add_env_steps(cfg.num_envs)

            if "final_info" in info:
                for it in info["final_info"]:
                    if it and "episode" in it:
                        recent_returns.append(float(it["episode"]["r"]))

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

            b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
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
                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    if cfg.clip_vloss:
                        v_clipped = b_values[mb] + torch.clamp(newvalue - b_values[mb], -cfg.clip_coef, cfg.clip_coef)
                        v_loss = 0.5 * torch.max((newvalue - b_returns[mb]) ** 2, (v_clipped - b_returns[mb]) ** 2).mean()
                    else:
                        v_loss = 0.5 * ((newvalue - b_returns[mb]) ** 2).mean()
                    entropy_loss = entropy.mean()
                    loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                    optimizer.step()
            tp.add_samples(batch_size)

        mean_ret = float(np.mean(recent_returns[-100:])) if recent_returns else float("nan")
        if time_to_target is None and recent_returns and mean_ret >= cfg.target_return:
            time_to_target = tp.elapsed
        if update % cfg.log_interval == 0 or update == num_updates:
            logger.log({
                **tp.snapshot(),
                **timer.fractions(),
                **gpu.summary(),
                "learner/step_ms": timer.mean_ms("learn"),
                "charts/mean_episodic_return": mean_ret,
                "losses/value_loss": v_loss.item(),
                "losses/policy_loss": pg_loss.item(),
            }, step=global_step)
            print(f"upd {update}/{num_updates}  step {global_step}  SPS {tp.sps:,.0f}  ret {mean_ret:.1f}")

    gpu.stop()
    logger.summary({
        "stage": 0, **tp.snapshot(), **timer.fractions(), **gpu.summary(),
        "final_mean_return": mean_ret, "time_to_target_s": time_to_target,
    })
    logger.close()
    envs.close()


if __name__ == "__main__":
    main()
