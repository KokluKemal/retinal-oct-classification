#!/bin/bash
# Full pipeline with the settings used in the report (GPU recommended).
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" download_data.py
"$PYTHON" -m unittest -v test_oct.py
"$PYTHON" explore.py
for run in baseline resnet18 mobilenet_v2 efficientnet_b0 plain_deep residual resnet_weight resnet_augment resnet_28; do
    "$PYTHON" oct.py "$run" "$@"
done
"$PYTHON" evaluate.py --device cpu --threads 4
