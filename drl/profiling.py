from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import List


@contextmanager
def torch_profile(out_dir: str = "results/traces", active: int = 10, wait: int = 1, warmup: int = 1):
    import torch
    from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    sched = schedule(wait=wait, warmup=warmup, active=active, repeat=1)
    with profile(activities=activities, schedule=sched, record_shapes=True,
                 with_stack=False, on_trace_ready=tensorboard_trace_handler(out_dir)) as prof:
        yield prof.step
    sort_key = "cuda_time_total" if torch.cuda.is_available() else "cpu_time_total"
    print(prof.key_averages().table(sort_by=sort_key, row_limit=20))
    print(f"[profiler] trace -> {out_dir}  (view: tensorboard --logdir {out_dir})")


def nsys_command(script: str, out: str = "results/traces/nsys_stage3") -> List[str]:
    return [
        "nsys", "profile",
        "--trace=cuda,nvtx,osrt,cudnn,cublas",
        "--sample=cpu", "--force-overwrite=true",
        f"--output={out}",
        "python", "-m", script,
    ]
