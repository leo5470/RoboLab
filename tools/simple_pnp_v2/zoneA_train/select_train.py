"""Convert jugs_pnp training candidates to v1 construction, screen, and split 10 human / 40 MimicGen / spares.
Run with tools/simple_pnp_v2/usd_python.sh (needs pxr)."""
import sys, json, glob, hashlib, numpy as np
from pathlib import Path
ROOT = Path('/tmp2/leocheng/forks/RoboLab'); sys.path.insert(0, str(ROOT))
from robolab.core.omy_teleop.target_sampler import scene_geometry
from robolab.core.scenes.placement import bounds_corners, flat_layout_issues, footprint_separation
V = ROOT / 'output/simple_pnp_v2_validation'; O = V / 'zoneA_train'
JUGS = {230: 'milkjug_a01', 231: 'milkjug_a02', 232: 'milkjug_a03', 283: 'utilityjug_a01', 284: 'utilityjug_a02'}
EVAL_SEP, SELF_SEP, N_HUMAN, N_MIMIC = 0.025, 0.025, 10, 40
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def maximin(F, k, chosen=()):
    chosen = list(chosen); rest = [i for i in range(len(F)) if i not in chosen]
    if not chosen:  # start at the point farthest from the centroid
        i = max(rest, key=lambda i: np.linalg.norm(F[i] - F.mean(0))); chosen.append(i); rest.remove(i)
    while len(chosen) < k and rest:
        d = np.min(np.linalg.norm(F[rest][:, None] - F[chosen][None], axis=2), 1)
        i = rest[int(np.argmax(d))]; chosen.append(i); rest.remove(i)
    return chosen

summary = {}
for k, jug in JUGS.items():
    ref_scene = ROOT / f'assets/scenes/simple_pnp/pnp_{k}_{jug}_00.usda'
    geo = scene_geometry(ref_scene, (jug, 'grey_bin', 'table'))
    table = bounds_corners(geo['table']['lower'], geo['table']['upper'], geo['table']['pose'], geo['table']['scale'])
    corners = lambda n, pose: bounds_corners(geo[n]['lower'], geo[n]['upper'], pose, geo[n]['scale'])
    E = np.array([json.load(open(f))['measurements']['composed_target_center_xy']
                  for f in glob.glob(str(V / f'zoneA/generation/pnp_{k}_{jug}_*.json'))])
    rows, rejected = [], []
    for f in sorted(glob.glob(str(O / f'generation/pnp_{k}_{jug}_*.json'))):
        r = json.load(open(f))
        if r['status'] != 'authored':
            continue
        acc = [t for t in r['tries'] if t.get('accepted')][0]
        t, b = r['target_pose'], r['bin_pose']
        poses = {jug: [t['translate'][0], t['translate'][1], geo[jug]['pose'][2], *t['orient']],
                 'grey_bin': [b['translate'][0], b['translate'][1], geo['grey_bin']['pose'][2], *b['orient']]}
        objs = {n: corners(n, poses[n]) for n in poses}
        issues = flat_layout_issues(objs, table, pair_clearance=0.02, edge_clearance=0.01)
        c = np.array(r['measurements']['composed_target_center_xy'])
        row = {'id': f'jugs_pnp_train_{k}_{r["layout"]:03d}', 'layout': r['layout'], 'poses': poses,
               'target_center_xy': c.tolist(), 'bin_center_xy': r['measurements']['composed_bin_center_xy'],
               'delta_deg': acc['delta_deg'], 'target_yaw_deg': r['target_yaw_deg'],
               'eval_min_m': round(float(np.min(np.linalg.norm(E - c, axis=1))), 4),
               'pair_gap_m': round(footprint_separation(objs[jug], objs['grey_bin']), 6),
               'v2_record': str(Path(f).relative_to(ROOT)), 'v2_record_sha256': sha(f)}
        (rejected if issues else rows).append(row | ({'v1_issues': issues} if issues else {}))
    C = np.array([r['target_center_xy'] for r in rows])
    D = np.linalg.norm(C[:, None] - C[None], axis=2) + np.eye(len(C))
    assert min(r['eval_min_m'] for r in rows) >= EVAL_SEP and D.min() >= SELF_SEP - 1e-9, (jug, D.min())
    # Spread over the zone and the handle offset: 45 deg of delta weighs like 0.14 m (half the zone width).
    F = np.c_[C, np.array([r['delta_deg'] for r in rows]) / 45 * 0.14]
    order = maximin(F, len(rows))
    human = order[:N_HUMAN]
    mimic = maximin(F, N_HUMAN + N_MIMIC, human)[N_HUMAN:]
    spares = [i for i in maximin(F, len(rows), human + mimic) if i not in human + mimic]
    for role, idx in (('human', human), ('mimicgen', mimic), ('spare', spares)):
        for i in idx: rows[i]['role'] = role
    summary[jug] = dict(candidates=len(rows) + len(rejected), v1_rejected=len(rejected), human=len(human),
                        mimicgen=len(mimic), spares=len(spares), min_eval_m=min(r['eval_min_m'] for r in rows),
                        min_train_m=round(float(D.min()), 4))
    out = {'schema_version': 1, 'construction': 'simple_pnp_v1', 'suite': 'jugs_pnp (training layouts)',
           'object': jug, 'container': 'grey_bin',
           'rules': {'zone': {'x': [0.455, 0.7375], 'y': [0.1125, 0.3875]}, 'eval_separation_m': 0.025,
                     'eval_separation_planned_m': 0.027, 'train_separation_m': 0.025,
                     'distance': 'jug footprint centre XY', 'v1_screen': 'flat_layout_issues pair 0.02 / edge 0.01, legacy bounds',
                     'sampler': 'frozen v2 generator + 5 mm reach map + zone/eval/train masks (scratchpad gen_train.py)'},
           'scenes': [{'path': str(ref_scene.relative_to(ROOT)), 'sha256': sha(ref_scene)}], 'geometry': geo,
           'counts': summary[jug], 'targets': [rows[i] for i in human + mimic + spares], 'v1_rejected': rejected}
    (O / 'selection').mkdir(exist_ok=True)
    (O / f'selection/{jug}.json').write_text(json.dumps(out, indent=1))
print(json.dumps(summary, indent=1))
