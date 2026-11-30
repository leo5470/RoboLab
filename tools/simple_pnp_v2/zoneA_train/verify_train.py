import sys, json, glob, numpy as np
from pathlib import Path
ROOT = Path('/tmp2/leocheng/forks/RoboLab'); sys.path.insert(0, str(ROOT))
from pxr import Usd, UsdGeom
from robolab.core.omy_teleop.target_sampler import scene_geometry
from robolab.core.scenes.placement import bounds_corners, flat_layout_issues
from robolab.core.omy_teleop.layouts import resolve_selected_task
m = json.load(open(ROOT / 'robolab/tasks/jugs_pnp_train/manifest.json'))
bad = 0; worst = 1
for t in m['tasks']:
    scene = ROOT / 'assets/scenes' / t['scene']; jug = t['target']
    g = scene_geometry(scene, (jug, 'grey_bin', 'table'))
    C = {n: bounds_corners(g[n]['lower'], g[n]['upper'], g[n]['pose'], g[n]['scale']) for n in g}
    issues = flat_layout_issues({jug: C[jug], 'grey_bin': C['grey_bin']}, C['table'], pair_clearance=0.02, edge_clearance=0.01)
    stage = Usd.Stage.Open(str(scene)); cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
    r = cache.ComputeWorldBound(stage.GetPrimAtPath(f'/world/{jug}')).ComputeAlignedRange()
    c = (np.array(r.GetMin()) + np.array(r.GetMax()))[:2] / 2
    E = np.array([json.load(open(f))['measurements']['composed_target_center_xy'] for f in
                  glob.glob(str(ROOT / f'output/simple_pnp_v2_validation/zoneA/generation/pnp_*_{jug}_*.json'))])
    d = float(np.min(np.linalg.norm(E - c, axis=1))); worst = min(worst, d)
    res = resolve_selected_task(t['class_name'], ['jugs_pnp_train'], task_root=ROOT / 'robolab/tasks')
    if issues or d < 0.025: bad += 1; print(t['task'], issues, d)
print('tasks', len(m['tasks']), 'bad', bad, 'min eval distance from composed USD', round(worst, 4), 'resolver ok, e.g.', res)
