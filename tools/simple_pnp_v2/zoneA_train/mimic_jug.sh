#!/usr/bin/env bash
# MimicGen demos for one jug at the exact training layouts until the jug has TOTAL (default 50) demos.
# Usage: mimic_jug.sh JUG [GPU]
# Targets: every training layout without a successful human demo, in selection order (planned human
#   layouts that were skipped first, then the MimicGen layouts, then the spares), one job per layout.
#   Generation stops once human + generated successes reach TOTAL; a layout that fails all 10 attempts
#   is passed over and the next one in order is tried. A demo that succeeds but fails the training quality
#   gates (velocity/acceleration/jerk/limits/IK, as in build_pps.py) counts as failed the same way.
# Source (default, POOL=1): pool of every recorded human layout of JUG (first successful attempt each,
#   written to targets/JUG_pool.json); each attempt picks among the NN_K (3) nearest by object pose.
#   Recordings MimicGen cannot segment are dropped first (screen_pool.py -> targets/JUG_pool_excluded.json).
#   The nearest usable recorded layout (|dyaw|/30deg + |dxy|/0.10m) is the scene/reset anchor (--target-input).
# POOL=0: that nearest recording is the only source.
# Layouts whose output folder exists are not rerun (delete the folder to retry). DRY=1 prints the plan only.
set -u
cd "$(cd "$(dirname "$0")" && pwd)/../../.."; mkdir -p output/omy_mimicgen
JUG=${1:?jug name}; GPU=${2:-1}; POOL=${POOL:-1}; NN_K=${NN_K:-3}; TOTAL=${TOTAL:-50}
# One mimic_jug.sh per object at a time: a second call waits here, then re-plans (usually nothing left).
# The lock fd survives the "exec bash $0" re-plan below, so the holder keeps it until it is done.
if [[ -z "${MIMIC_LOCK_HELD:-}" && "${DRY:-0}" != 1 ]]; then  # dry runs only read
  exec 9>"output/omy_mimicgen/.lock_${JUG}"; flock 9; export MIMIC_LOCK_HELD=1
fi
# Per-object options: targets/JUG_mimic.json {"over_bin": false} drops --over-bin (and the screen's over-bin check);
# {"interpolation_s": 0.4} lowers the connection floor.
OVERBIN_ARG=--over-bin
[[ -f output/simple_pnp_v2_validation/zoneA_train/targets/${JUG}_mimic.json ]] && \
  [[ $(.venv/bin/python -c "import json,sys;print(json.load(open(sys.argv[1])).get('over_bin',True))" output/simple_pnp_v2_validation/zoneA_train/targets/${JUG}_mimic.json) == False ]] && OVERBIN_ARG=""
# {"interpolation_s": S} sets the minimum connection length (default 1.0 s); the 0.25 m/s speed limit still applies.
INTERP_S=1.0
[[ -f output/simple_pnp_v2_validation/zoneA_train/targets/${JUG}_mimic.json ]] && \
  INTERP_S=$(.venv/bin/python -c "import json,sys;print(json.load(open(sys.argv[1])).get('interpolation_s',1.0))" output/simple_pnp_v2_validation/zoneA_train/targets/${JUG}_mimic.json)
Z=output/simple_pnp_v2_validation/zoneA_train
OUT=output/omy_mimicgen/jugs_pnp_train_$JUG
POOL_JSON=$Z/targets/${JUG}_pool.json
PLAN=$OUT.plan.txt
# Writes the pool file and prints the remaining jobs: "ID ANCHOR_RUN ANCHOR_EPISODE".
.venv/bin/python - "$JUG" "$Z" "$OUT" "$POOL_JSON" "$TOTAL" > "$PLAN" <<'PY' || exit 1
import glob, json, math, os, sys
from pathlib import Path
import h5py
jug, Z, out, pool_json, total = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
sel = json.load(open(f"{Z}/selection/{jug}.json"))["targets"]
targets = {t["id"] for t in json.load(open(f"{Z}/targets/{jug}_targets.json"))["targets"]}
tasks = {t["layout"]: t["class_name"] for t in json.load(open("robolab/tasks/jugs_pnp_train/manifest.json"))["tasks"]
         if t.get("alias", t["target"]) == jug}
def successes(path):
    try:
        with h5py.File(path) as h:
            return [k for k in h.get("data", {}) if h["data"][k].attrs.get("success")]
    except OSError:
        return []
human = {}
for t in sel:
    for f in sorted(glob.glob(f"output/omy_teleop/jugs_pnp_train_{jug}*/**/{tasks[t['layout']]}/**/omy_demos.hdf5",
                              recursive=True)):
        ok = successes(f)
        if ok:
            human[t["layout"]] = (str(Path(f).resolve()), ok[0]); break
if len(human) < 2:
    sys.exit(f"need at least 2 recorded human layouts, found {len(human)}")
json.dump({"object": jug, "note": "first successful human attempt per recorded layout",
           "sources": [{"file": f, "episode": e, "layout": l} for l, (f, e) in sorted(human.items())]},
          open(pool_json, "w"), indent=1)
# Drop recordings MimicGen cannot segment (one bad source fails every pool job); see screen_pool.py.
import subprocess
if subprocess.run(["tools/simple_pnp_v2/usd_python.sh", f"{Z}/screen_pool.py", jug],
                  stdout=sys.stderr, env={**os.environ, "OMP_NUM_THREADS": "2"}).returncode:
    sys.exit("fewer than 2 usable pool sources")
usable = {s["layout"] for s in json.load(open(pool_json))["sources"]}
by_layout = {t["layout"]: t for t in sel}
def cost(a, b):
    dy = abs((by_layout[a]["target_yaw_deg"] - by_layout[b]["target_yaw_deg"] + 180) % 360 - 180)
    return dy / 30 + math.dist(by_layout[a]["target_center_xy"], by_layout[b]["target_center_xy"]) / 0.10
order = [t for t in sel if t["layout"] not in human]          # selection order
_cat = next(t["catalog_index"] for t in json.load(open("robolab/tasks/jugs_pnp_train/manifest.json"))["tasks"]
            if t.get("alias", t["target"]) == jug)
_lt_path = "output/simple_pnp_v2_validation/zoneA_handles_train/legacy_bounds.json"
LEGACY = json.load(open(_lt_path)).get(str(_cat)) if os.path.exists(_lt_path) else None
_tposes = {t["id"]: t["poses"] for t in json.load(open(f"{Z}/targets/{jug}_targets.json"))["targets"]}
TABLE_XY = ((0.19713681, -0.5), (0.89713679, 0.5))  # v1 table footprint (BBoxCache, simple_pnp scenes)
def _box(lo, hi, xy, ydeg):
    c = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]; a = math.radians(ydeg)
    return [(xy[0] + x * math.cos(a) - y * math.sin(a), xy[1] + x * math.sin(a) + y * math.cos(a)) for x, y in c]
def _gap(A, B):
    best = -1e9
    for P in (A, B):
        for i in range(4):
            ex, ey = P[(i + 1) % 4][0] - P[i][0], P[(i + 1) % 4][1] - P[i][1]; n = math.hypot(ex, ey); nx, ny = -ey / n, ex / n
            a = [x * nx + y * ny for x, y in A]; b = [x * nx + y * ny for x, y in B]
            best = max(best, min(b) - max(a), min(a) - max(b))
    return best
def v1_clear(t, anchor_yaw):
    p, b = _tposes[t["id"]][prim], _tposes[t["id"]]["grey_bin"]
    ty = math.degrees(2 * math.atan2(p[6], p[3])) % 360
    lo, hi = LEGACY[int(round(anchor_yaw)) % 360]
    A = _box(lo, hi, p[:2], ty); B = _box((-0.21, -0.14), (0.21, 0.14), b[:2], 0.0)
    xs, ys = [x for x, _ in A], [y for _, y in A]
    edge = min(min(xs) - TABLE_XY[0][0], TABLE_XY[1][0] - max(xs), min(ys) - TABLE_XY[0][1], TABLE_XY[1][1] - max(ys))
    return _gap(A, B) >= 0.022 and edge >= 0.012
# A generated demo counts only if MimicGen's task succeeded AND it passes the training quality gates
# (pipeline LIMITS: command/joint velocity, acceleration, jerk, limits, IK error) that build_pps.py applies.
sys.path.insert(0, os.getcwd())
from robolab.core.omy_teleop.pipeline import LIMITS
from robolab.core.omy_teleop.quality import assess
prim = next(t["target"] for t in json.load(open("robolab/tasks/jugs_pnp_train/manifest.json"))["tasks"]
            if t.get("alias", t["target"]) == jug)
def quality_ok(path):
    ok = successes(path)
    if not ok:
        return False
    summary = os.path.join(os.path.dirname(path), "mimicgen_summary.json")
    q = assess(path, LIMITS, json.load(open(summary)) if os.path.exists(summary) else None, grasped=[prim])
    good = [ep for ep in ok if not q[ep]["failed"]]
    if not good:
        print(f"quality-rejected {os.path.basename(os.path.dirname(path))}: {q[ok[0]]['failed']}", file=sys.stderr)
    return bool(good)
generated = sum(quality_ok(f"{out}/{t['id']}/omy_demos.hdf5") for t in order)
need = total - len(human) - generated
print(f"{jug}: {len(human)} human + {generated} generated; {max(need, 0)} more needed", file=sys.stderr)
for t in order:
    if need <= 0:
        break
    if os.path.isdir(f"{out}/{t['id']}"):
        continue
    assert t["id"] in targets, t["id"]
    # MimicGen opens the anchor recording's scene and moves the objects to the target poses; v1 preparation then
    # sizes the object with its BBoxCache bound at the ANCHOR scene's yaw (legacy_bounds.json), placed at the
    # target yaw. Pick the nearest anchor whose predicted v1 bin/edge clearance passes (2 mm margin).
    ranked = sorted(usable, key=lambda h: cost(t["layout"], h))
    if LEGACY is not None:
        ok_anchor = [h for h in ranked if v1_clear(t, by_layout[h]["target_yaw_deg"])]
        if not ok_anchor:
            print(f"skip {t['id']}: no anchor passes the predicted v1 clearance", file=sys.stderr)
            continue
        ranked = ok_anchor
    anchor = ranked[0]
    f, e = human[anchor]
    print(t["id"], os.path.dirname(f), e.split("_")[1])
    need -= 1          # optimistic; the loop below rechecks after every job
PY
[[ "${DRY:-0}" == 1 ]] && { cat "$PLAN"; exit 0; }
while true; do
  read -r ID RUN EP < "$PLAN" || break
  [[ -n "${ID:-}" ]] || break
  if [[ "$POOL" == 1 ]]; then
    SRC=(--source-selection "$POOL_JSON" --selection-strategy nearest_neighbor_object --nn-k "$NN_K")
    echo "=== $ID <- pool (nearest $NN_K), anchor $RUN demo_$EP ==="
  else
    SRC=(--episodes "$EP")
    echo "=== $ID <- $RUN demo_$EP ==="
  fi
  OMNI_KIT_ACCEPT_EULA=Y .venv/bin/python -B -u examples/generate_omy_mimic.py --worker-exit --host-gpu "$GPU" \
    --input "$RUN" "${SRC[@]}" --target-input "$RUN" --target-episode "$EP" \
    --target-manifest "$Z/targets/${JUG}_targets.json" --target-id "$ID" \
    --no-randomize --keep-failed --num-demos 1 --max-attempts 10 --seed "${SEED:-0}" \
    --connection-speed-m-s 0.25 --interpolation-s "$INTERP_S" --lift-clearance-m 0.03 $OVERBIN_ARG --approach-m 0.10 \
    --output-dir "$OUT/$ID" > "$OUT.$ID.log" 2>&1 < /dev/null
  grep -E "Attempt|success|Error" "$OUT.$ID.log" | tail -2
  # Re-plan: a failed layout leaves its folder, so the next layout in order is picked up.
  exec bash "$0" "$JUG" "$GPU"
done
echo "done: $JUG has reached $TOTAL demos or has no layouts left to try"
