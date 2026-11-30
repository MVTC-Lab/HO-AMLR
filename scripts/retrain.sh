#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Install requirements-neural.txt and acquire/verify all three sources first.
# DEVICE=cpu bash scripts/retrain.sh for CPU-only execution.
python -m ho_amlr.verify_data
python -m ho_amlr.experiments linear
python -m ho_amlr.experiments ablation
python -m ho_amlr.experiments external
python -m ho_amlr.diagnostics
python -m ho_amlr.experiments neural --device "${DEVICE:-cuda:0}"
python -m ho_amlr.results --from-runs outputs/retrain --output outputs/retrained_tables
