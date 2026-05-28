from __future__ import annotations

import numpy as np


def reset_obs(envs):
    out = envs.reset()
    return out[0] if isinstance(out, tuple) else out


def step(envs, action):
    out = envs.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        done = np.logical_or(terminated, truncated)
    else:
        obs, reward, done, info = out
    return obs, reward, done, info
