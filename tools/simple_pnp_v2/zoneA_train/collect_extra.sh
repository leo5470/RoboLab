#!/usr/bin/env bash
# Collect the extra opposite-handle-side human layouts (extra_humans_20261127.json) for mug_301 / pitcher_303
# in ONE object-mode session (output/omy_teleop/jugs_pnp_train_<alias>_extra). F9 READY/retry, F12 skip.
# Rerun resumes. mimic_jug.sh / build_pps.py find this session (glob jugs_pnp_train_<alias>*).
set -u
A=${1:?alias: mug_301 or pitcher_303}; shift
cd "$(cd "$(dirname "$0")" && pwd)/../../.."
Z=output/simple_pnp_v2_validation/zoneA_train; S=output/omy_teleop/jugs_pnp_train_${A}_extra
if [[ -f "$S/session.json" ]]; then exec bash scripts/collect_omy_xr.sh --resume "$S" --postprocess-skip-failed --log "$@"; fi
read -r NAME IDX N L < <(.venv/bin/python -c "
import json,sys; a=sys.argv[1]; L=json.load(open('$Z/extra_humans_20261127.json'))[a]
r=next(t for t in json.load(open('robolab/tasks/jugs_pnp_train/manifest.json'))['tasks'] if t.get('alias')==a)
print(r['target'], r['catalog_index'], len(L), ' '.join(map(str,L)))" "$A")
echo "collecting $N extra $A layouts: $L"
exec bash scripts/collect_omy_xr.sh --object "$NAME" --object-id "$IDX" --task-dirs jugs_pnp_train --layouts $L \
  --num-episodes "$N" --episodes-per-layout 1 --output-dir "$S" --postprocess-skip-failed --log "$@"
