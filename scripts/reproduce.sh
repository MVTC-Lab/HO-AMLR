#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m unittest discover -s tests -v
python -m ho_amlr.results --reference --output outputs/reference_tables
python -m ho_amlr.plot_results --output outputs/reference_figures
