#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${REPO_ROOT}"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

cat <<'EOF'

Bootstrap complete.

Use this environment in each shell:
  source ./scripts/source_env.sh

Try the research core with:
  ./scripts/verify_stack.sh
  ./scripts/run_phase3_smoke.sh --steps 200 --policy zero

EOF
