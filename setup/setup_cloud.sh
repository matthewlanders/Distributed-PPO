set -euo pipefail

echo "=== GPU / driver check ==="
nvidia-smi || { echo "no NVIDIA GPU visible — wrong instance type"; exit 1; }

PY="${PYTHON:-python3}"
$PY -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

CUDA_TAG="${CUDA_TAG:-cu124}"
echo "=== installing torch ($CUDA_TAG) ==="
pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

echo "=== installing project deps ==="
pip install -r requirements-gpu.txt

echo "=== recording exact resolved versions (for reproducibility, §8) ==="
mkdir -p results
pip freeze > results/pip_freeze.txt
python - <<'PY'
import json
from drl.logger import hardware_fingerprint
open("results/hardware.json", "w").write(json.dumps(hardware_fingerprint(), indent=2))
print(json.dumps(hardware_fingerprint(), indent=2))
PY

echo
echo "=== sanity: unit tests (V-trace + harness) ==="
pip install pytest >/dev/null
pytest tests/ -q

echo
echo "ready. next:  scripts/run_stages.sh all"
