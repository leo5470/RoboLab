#!/usr/bin/env bash
# Demo-library viewer restricted to the handles training data (jugs_pnp_train_* only).
# Usage: view_handles.sh [server|worker] [extra args]   (server: port 8081; worker: renders selected generated videos)
#   view_handles.sh server                 -> open http://127.0.0.1:8081/demonstrations
#   view_handles.sh worker --gpus 1        -> render on GPU 1 only (default 0 1)
# Selections: write_viewer_selections.py (generated episodes of each object's T50 PPS training pool).
# Archived runs (folder names with a '.') are left out. State: output/demo_library_handles.
set -eu
cd "$(cd "$(dirname "$0")" && pwd)/../../.."
# ffmpeg/ffprobe (not installed system-wide): conda env "ffmpeg", linked into output/demo_library_handles/bin
export PATH="$PWD/output/demo_library_handles/bin:$PATH"
MODE=${1:-server}; shift || true
ROOTS=()
for d in output/omy_teleop/jugs_pnp_train_*/; do ROOTS+=(--collected-root "${d%/}"); done
for d in output/omy_mimicgen/jugs_pnp_train_*/; do [[ $(basename "$d") == *.* ]] || ROOTS+=(--generated-root "${d%/}"); done
ARGS=("${ROOTS[@]}" --image-root output/omy_pps/jugs_pnp_train --state-dir output/demo_library_handles)
[[ $MODE == worker ]] && ARGS+=(--worker)
exec .venv/bin/python scripts/serve_demo_library.py "${ARGS[@]}" "$@"
