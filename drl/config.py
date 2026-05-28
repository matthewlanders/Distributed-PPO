from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Any, Dict

import yaml


def _coerce(v: str) -> Any:
    try:
        return yaml.safe_load(v)
    except Exception:
        return v


def load_config(defaults: Dict[str, Any]) -> SimpleNamespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None, help="path to a YAML config")
    ap.add_argument("--set", nargs="*", default=[], metavar="key=value",
                    help="override any config key, e.g. --set num_envs=128 total_steps=1e7")
    args = ap.parse_args()

    cfg: Dict[str, Any] = dict(defaults)
    if args.config:
        with open(args.config) as f:
            cfg.update(yaml.safe_load(f) or {})
    for kv in args.set:
        if "=" not in kv:
            raise ValueError(f"--set expects key=value, got {kv!r}")
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise KeyError(f"unknown config key {k!r}; known keys: {sorted(cfg)}")
        cfg[k] = _coerce(v)

    for k in ("total_steps", "num_envs", "num_steps", "num_minibatches",
              "update_epochs", "seed", "actor_batch", "queue_size", "num_actors"):
        if k in cfg and cfg[k] is not None:
            cfg[k] = int(cfg[k])
    return SimpleNamespace(**cfg)
