#!/usr/bin/env bash
# Re-score base vs trained HUD reader from public Hugging Face files (no token, no installs). Halo 1.3.0 image, 1 GPU.
# Outputs: $HALO_HUD_EVAL_OUT (default ~/halo-hud-eval-out), outside the repository.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python "$HERE/rescore.py" "$@"
