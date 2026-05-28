from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional


class RunLogger:
    def __init__(
        self,
        run_name: str,
        out_dir: str = "results",
        config: Optional[Dict[str, Any]] = None,
        use_wandb: bool = False,
        wandb_project: str = "distributed-rl-benchmark",
        is_main: bool = True,
    ):
        self.run_name = run_name
        self.is_main = is_main
        self.config = config or {}
        self._csv_path = Path(out_dir) / f"{run_name}.csv"
        self._csv_file = None
        self._csv_writer = None
        self._fields: list[str] = []
        self._wandb = None

        if not self.is_main:
            return

        Path(out_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(out_dir) / f"{run_name}.config.json", "w") as f:
            json.dump(self.config, f, indent=2, default=str)

        if use_wandb:
            try:
                import wandb

                self._wandb = wandb
                wandb.init(project=wandb_project, name=run_name, config=self.config)
            except Exception as e:
                print(f"[logger] wandb disabled ({e}); CSV-only.")
                self._wandb = None

    def log(self, metrics: Dict[str, Any], step: int) -> None:
        if not self.is_main:
            return
        row = {"step": step, "wall_time": time.time(), **metrics}
        self._write_csv_row(row)
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def _write_csv_row(self, row: Dict[str, Any]) -> None:
        if self._csv_writer is None:
            self._fields = list(row.keys())
            self._csv_file = open(self._csv_path, "w", newline="")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._fields)
            self._csv_writer.writeheader()
        self._csv_writer.writerow({k: row.get(k, "") for k in self._fields})
        self._csv_file.flush()

    def summary(self, metrics: Dict[str, Any]) -> None:
        if not self.is_main:
            return
        path = self._csv_path.with_suffix(".summary.json")
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        print(f"[logger] summary -> {path}")
        for k, v in metrics.items():
            print(f"    {k}: {v}")
        if self._wandb is not None:
            self._wandb.summary.update(metrics)

    def close(self) -> None:
        if not self.is_main:
            return
        if self._csv_file is not None:
            self._csv_file.close()
        if self._wandb is not None:
            self._wandb.finish()


def hardware_fingerprint() -> Dict[str, Any]:
    import platform

    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
    except Exception:
        pass
    return info
