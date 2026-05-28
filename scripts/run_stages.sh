set -euo pipefail
cd "$(dirname "$0")/.."

STAGE="${1:-all}"

run0() { python -m stages.stage0_ppo_atari   --config configs/stage0.yaml; }
run1() { python -m stages.stage1_ppo_envpool --config configs/stage1.yaml; }
run2() { python -m stages.stage2_appo        --config configs/stage2.yaml; }
run4() { python -m stages.stage4_profile     --set num_envs=64;
         python -m stages.stage4_profile     --set num_envs=64 optimize=true; }
run5() { python -m stages.stage5_infer_latency --config configs/stage5.yaml --set optimize=false;
         python -m stages.stage5_infer_latency --config configs/stage5.yaml --set optimize=true; }

case "$STAGE" in
  0) run0 ;;
  1) run1 ;;
  2) run2 ;;
  3) scripts/sweep_gpus.sh ;;
  4) run4 ;;
  5) run5 ;;
  all) run0; run1; run2; scripts/sweep_gpus.sh; run4; run5 ;;
  *) echo "usage: $0 {0|1|2|3|4|5|all}"; exit 1 ;;
esac
