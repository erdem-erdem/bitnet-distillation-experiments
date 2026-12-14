#!/usr/bin/env bash
# Remote setup (user runs it once on the Linux 2xH100 machine). Idempotent. Writes env/remote.lock after the first green check.
# torch is installed from the CUDA 12.1 wheel index (works on H100); the other packages go in with the torch pin as a constraint, so a
# resolver can never replace the framework (guide rule 9).
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121
pip install -r env/requirements-remote.txt -c env/constraints.txt
python -c "import torch,transformers,lm_eval;print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__,'lm_eval',lm_eval.__version__)"
python -m scripts.remote.check_env | tee env/check_env.txt
pip freeze > env/remote.lock
echo "setup done; lock written to env/remote.lock"
