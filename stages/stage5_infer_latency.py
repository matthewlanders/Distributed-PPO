from __future__ import annotations

import time

import numpy as np
import torch

from drl.config import load_config
from drl.logger import RunLogger, hardware_fingerprint
from drl.networks import AtariAgent

DEFAULTS = dict(
    run_name="stage5_infer_latency",
    num_actions=4,
    batch_sizes=[1, 8, 32, 128, 256],
    iters=2000,
    warmup=200,
    optimize=False,
    seed=1,
    use_wandb=False,
)


def percentiles(lat_ms: np.ndarray) -> dict:
    return {
        "p50_ms": float(np.percentile(lat_ms, 50)),
        "p99_ms": float(np.percentile(lat_ms, 99)),
        "p999_ms": float(np.percentile(lat_ms, 99.9)),
        "mean_ms": float(lat_ms.mean()),
        "throughput_rps": float(1000.0 / lat_ms.mean()),
    }


def bench(agent, device, batch, iters, warmup, optimize):
    cuda = device.type == "cuda"
    host_np = np.random.randint(0, 256, (batch, 4, 84, 84), dtype=np.uint8)
    pinned = None
    if optimize and cuda:
        pinned = torch.empty((batch, 4, 84, 84), dtype=torch.uint8).pin_memory()

    def one_call():
        if optimize and cuda:
            pinned.copy_(torch.from_numpy(host_np))
            obs = pinned.to(device, non_blocking=True)
        else:
            obs = torch.tensor(host_np, device=device)
        with torch.inference_mode():
            if optimize and cuda:
                with torch.autocast("cuda", dtype=torch.float16):
                    a = agent.act_greedy(obs)
            else:
                a, _, _ = agent.act(obs)
        _ = a.cpu()

    for _ in range(warmup):
        one_call()
    if cuda:
        torch.cuda.synchronize()

    lat = np.empty(iters)
    for i in range(iters):
        t0 = time.perf_counter()
        one_call()
        if cuda:
            torch.cuda.synchronize()
        lat[i] = (time.perf_counter() - t0) * 1000.0
    return lat


def main():
    cfg = load_config(DEFAULTS)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = AtariAgent(cfg.num_actions).to(device).eval()
    if cfg.optimize and device.type == "cuda":
        try:
            agent = torch.compile(agent, mode="reduce-overhead")
        except Exception as e:
            print(f"[stage5] torch.compile unavailable ({e}); continuing without it")

    logger = RunLogger(f"{cfg.run_name}_{'opt' if cfg.optimize else 'baseline'}",
                       config={**vars(cfg), "hw": hardware_fingerprint()},
                       use_wandb=cfg.use_wandb)
    print(f"mode: {'optimized (fp16+compile+pinned)' if cfg.optimize else 'baseline (fp32)'}  device: {device}")
    print(f"{'batch':>6} {'p50_ms':>9} {'p99_ms':>9} {'p999_ms':>9} {'rps':>10}")
    summary = {}
    for b in cfg.batch_sizes:
        lat = bench(agent, device, b, cfg.iters, cfg.warmup, cfg.optimize)
        p = percentiles(lat)
        p["throughput_samples_per_s"] = b * 1000.0 / p["mean_ms"]
        summary[f"batch{b}"] = p
        logger.log({f"batch{b}/{k}": v for k, v in p.items()}, step=b)
        print(f"{b:>6} {p['p50_ms']:>9.3f} {p['p99_ms']:>9.3f} {p['p999_ms']:>9.3f} "
              f"{p['throughput_samples_per_s']:>10,.0f}")

    logger.summary({"stage": 5, "optimize": cfg.optimize, **{
        f"batch{b}_p99_ms": summary[f"batch{b}"]["p99_ms"] for b in cfg.batch_sizes}})
    logger.close()


if __name__ == "__main__":
    main()
