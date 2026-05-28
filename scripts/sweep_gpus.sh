set -euo pipefail
cd "$(dirname "$0")/.."

AVAIL=$(python -c "import torch; print(torch.cuda.device_count())")
echo "detected $AVAIL GPU(s)"

for N in 1 2 4 8; do
  if [ "$N" -gt "$AVAIL" ]; then
    echo "skip N=$N (only $AVAIL GPUs)"; continue
  fi
  echo "=== Stage 3 @ N=$N GPUs ==="
  torchrun --standalone --nproc_per_node="$N" -m stages.stage3_ddp \
      --config configs/stage3.yaml
done

echo "sweep done -> results/stage3_ddp_n*.summary.json"
python analysis/plot_scaling.py
