#!/usr/bin/env bash
# Collect 10 handle-grasp human demos for one jug in ONE XR session (object mode).
# Usage: collect_jug.sh JUG [extra collect_omy_xr.sh options]
#   JUG: milkjug_a01 milkjug_a02 milkjug_a03 utilityjug_a01 utilityjug_a02
#        ceramic_mug mug_073 mug_301 pitcher_074 pitcher_303 megaphone (aliases; see selection/)
# Run from the host desktop (SteamVR/ALVR up, leader on /dev/robotis_left).
# F9 = READY/retry, F12 = skip layout. Postprocessing runs once, at the end.
# Grasp the HANDLE every time: MimicGen copies the grasp.
#
# Every training layout of the jug is loaded, in selection order: the 10 planned human layouts first,
# then the MimicGen layouts, then the spares. The session stops at 10 successes in total (1 per layout),
# so a skipped layout is replaced by the next one in that order. MimicGen (mimic_jug.sh) later generates
# every layout without a human demo, in the same order, until the jug has 50.
# Layouts already recorded (any earlier run) count toward the 10 and are left out.
# Rerunning after Ctrl+C resumes the session. targets/JUG_collection_closed ends collection for a jug.
set -u
JUG=${1:?jug name}; shift
cd "$(cd "$(dirname "$0")" && pwd)/../../.."   # repo root
Z=output/simple_pnp_v2_validation/zoneA_train
SESSION=output/omy_teleop/jugs_pnp_train_${JUG}_human
HUMAN_TOTAL=${HUMAN_TOTAL:-10}
if [[ -f "$Z/targets/${JUG}_collection_closed" ]]; then
  echo "collection for $JUG is closed: $(cat "$Z/targets/${JUG}_collection_closed")"; exit 0
fi
if [[ -f "$SESSION/session.json" ]]; then
  echo "resuming $SESSION"
  exec bash scripts/collect_omy_xr.sh --resume "$SESSION" --postprocess-skip-failed --log "$@"
fi
read -r NEED NAME INDEX LAYOUTS < <(.venv/bin/python - "$Z/selection/$JUG.json" "$JUG" "$HUMAN_TOTAL" <<'PY'
import glob, json, sys
import h5py
sel, jug, total = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [t for t in json.load(open("robolab/tasks/jugs_pnp_train/manifest.json"))["tasks"] if t.get("alias", t["target"]) == jug]
tasks = {t["layout"]: t["class_name"] for t in rows}
name, index = rows[0]["target"], rows[0]["catalog_index"]
todo, done = [], 0
for layout in [t["layout"] for t in json.load(open(sel))["targets"]]:   # selection order: human, mimicgen, spare
    recorded = False
    for f in glob.glob(f"output/omy_teleop/jugs_pnp_train_{jug}*/**/{tasks[layout]}/**/omy_demos.hdf5", recursive=True):
        with h5py.File(f) as h:
            recorded |= any(h["data"][k].attrs.get("success") for k in h.get("data", {}))
    if recorded:
        done += 1
        print(f"recorded {layout}", file=sys.stderr)
    else:
        todo.append(str(layout))
print(max(0, total - done), name, index, " ".join(todo))
PY
)
[[ "${NEED:-0}" -gt 0 ]] || { echo "$JUG already has $HUMAN_TOTAL human demos"; exit 0; }
echo "collecting $NEED more $JUG demos over $(wc -w <<< "$LAYOUTS") layouts (planned human layouts first)"
exec bash scripts/collect_omy_xr.sh --object "$NAME" --object-id "$INDEX" --task-dirs jugs_pnp_train --layouts $LAYOUTS \
  --num-episodes "$NEED" --episodes-per-layout 1 --output-dir "$SESSION" --postprocess-skip-failed --log "$@"
