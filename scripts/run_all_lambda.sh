set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate 2>/dev/null || true

NENV="${NENV:-256}"
THR="${THR:-2000000}"
TGT="${TGT:-30}"
TTT_CAP="${TTT_CAP:-40000000}"
GPUS=$(python -c "import torch;print(torch.cuda.device_count())")
echo "### box: ${GPUS} GPU(s) | num_envs/rank=${NENV} | throughput steps=${THR} | target return=${TGT}"

mkdir -p results

echo "### [1/7] Stage 1 — EnvPool single-GPU throughput"
python -m stages.stage1_ppo_envpool --config configs/stage1.yaml \
    --set total_steps=$THR num_envs=$NENV target_return=$TGT log_interval=10

echo "### [2/7] Stage 2 — async APPO + V-trace"
python -m stages.stage2_appo --config configs/stage2.yaml \
    --set total_steps=$THR num_actors=8 num_envs=64 num_steps=32 log_interval=20

echo "### [3/7] Stage 3 — DDP scaling sweep {1,2,4,8}"
for N in 1 2 4 8; do
  [ "$N" -gt "$GPUS" ] && { echo "skip N=$N (only $GPUS GPUs)"; continue; }
  echo "--- N=$N ---"
  torchrun --standalone --nproc_per_node=$N -m stages.stage3_ddp \
      --config configs/stage3.yaml --set total_steps=$THR num_envs=$NENV target_return=$TGT log_interval=10
done

echo "### [4/7] Stage 4 — profiling + transfer optimization (before/after)"
python -m stages.stage4_profile --set num_envs=$NENV iters=200
python -m stages.stage4_profile --set num_envs=$NENV iters=200 optimize=true

echo "### [5/7] Stage 5 — low-latency inference (baseline vs optimized)"
python -m stages.stage5_infer_latency --config configs/stage5.yaml --set optimize=false
python -m stages.stage5_infer_latency --config configs/stage5.yaml --set optimize=true

echo "### [6/7] Wall-clock-to-return-${TGT}: baseline (1 GPU) vs distributed (${GPUS} GPU)"
python -m stages.stage1_ppo_envpool --config configs/stage1.yaml \
    --set total_steps=$TTT_CAP num_envs=$NENV target_return=$TGT stop_at_target=true \
          run_name=ttt_baseline_1gpu log_interval=20
torchrun --standalone --nproc_per_node=$GPUS -m stages.stage3_ddp \
    --config configs/stage3.yaml --set total_steps=$TTT_CAP num_envs=$NENV target_return=$TGT \
          stop_at_target=true run_name=ttt_final_${GPUS}gpu log_interval=10

echo "### [7/7] Figures"
python analysis/plot_scaling.py || true
python analysis/plot_attribution.py || true

echo "### ALL DONE — results in results/  (CSVs, *.summary.json, scaling.png, attribution.png)"
