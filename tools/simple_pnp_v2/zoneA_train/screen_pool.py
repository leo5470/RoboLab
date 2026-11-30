"""Drop human recordings that MimicGen cannot segment from targets/<jug>_pool.json.

Offline copy of mimicgen.load_sources' per-source cut check (repairs.source_cuts) with the p4 generator
settings used by mimic_jug.sh (--approach-m 0.10 --lift-clearance-m 0.03 --over-bin). A recording that fails
(e.g. "Object is never over the container opening while raised and held") would make every pool job fail.
Rejected sources go to targets/<jug>_pool_excluded.json; they remain valid human demos for training.
Results are cached per file+episode+sha256 in targets/<jug>_pool_screen.json.
Run with tools/simple_pnp_v2/usd_python.sh (needs pxr). Exit 1 if fewer than 2 sources remain.
"""
import hashlib, json, math, os, sys
import h5py, numpy as np
from robolab.core.omy_teleop.repairs import RepairSettings, source_cuts, placement_geometry, _yaw
from robolab.core.omy_teleop.target_sampler import scene_geometry
from robolab.core.omy_teleop.mimicgen import pre_action, grasp_index

jug = sys.argv[1]
Z = 'output/simple_pnp_v2_validation/zoneA_train'
pool_path, cache_path = f'{Z}/targets/{jug}_pool.json', f'{Z}/targets/{jug}_pool_screen.json'
pool = json.load(open(pool_path))
man = {t['layout']: t for t in json.load(open('robolab/tasks/jugs_pnp_train/manifest.json'))['tasks'] if t.get('alias', t['target']) == jug}
cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
# Per-object MimicGen options (targets/<jug>_mimic.json, e.g. {"over_bin": false}); default: over-bin on.
opts_path = f'{Z}/targets/{jug}_mimic.json'
OVER_BIN = json.load(open(opts_path)).get('over_bin', True) if os.path.exists(opts_path) else True
settings = RepairSettings(approach_m=0.10, lift_clearance_m=0.03, over_bin=OVER_BIN, connection_speed_m_s=0.25)


def screen(src):
    scene = 'assets/scenes/' + man[src['layout']]['scene']
    name = man[src['layout']]['target']  # prim name; jug may be an alias (pitcher_074)
    bounds = scene_geometry(scene, (name, 'grey_bin'))
    geometry = placement_geometry(bounds[name], bounds['grey_bin'])
    with h5py.File(src['file']) as h:
        d = h['data'][src['episode']]
        actions = np.asarray(d['actions'])
        obj = pre_action(d['initial_state/rigid_object'][name]['root_pose'], d['states/rigid_object'][name]['root_pose'])
        con = pre_action(d['initial_state/rigid_object']['grey_bin']['root_pose'],
                         d['states/rigid_object']['grey_bin']['root_pose'])
    try:
        grasp = grasp_index(actions[:, -1], obj[:, 2])
        # Hand positions only feed the approach cut, which does not reject sources.
        source_cuts(actions, np.zeros((len(actions), 3)), obj, con, grasp + 1, geometry, settings)
        return None
    except ValueError as error:
        return str(error)


kept, excluded = [], []
for src in pool['sources']:
    digest = hashlib.sha256(open(src['file'], 'rb').read()).hexdigest()
    key = f"{src['file']}:{src['episode']}:{digest}:over_bin={OVER_BIN}"
    if key not in cache:
        cache[key] = screen(src)
    (excluded if cache[key] else kept).append({**src, **({'reason': cache[key]} if cache[key] else {})})
json.dump(cache, open(cache_path, 'w'), indent=1)
pool['sources'] = kept
pool['screen'] = 'screened by screen_pool.py (MimicGen p4 source cut check); excluded in targets/%s_pool_excluded.json' % jug
json.dump(pool, open(pool_path, 'w'), indent=1)
json.dump({'object': jug, 'excluded': excluded}, open(f'{Z}/targets/{jug}_pool_excluded.json', 'w'), indent=1)
for row in excluded:
    print(f"pool: excluded layout {row['layout']} {row['episode']}: {row['reason']}", file=sys.stderr)
print(f"pool: {len(kept)} usable sources {[r['layout'] for r in kept]}", file=sys.stderr)
sys.exit(0 if len(kept) >= 2 else 1)
