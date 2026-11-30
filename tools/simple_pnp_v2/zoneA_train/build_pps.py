#!/usr/bin/env python3
"""Build a training-ready T50 PPS file for one zoneA_train object (human + pool MimicGen demos).

    .venv/bin/python output/simple_pnp_v2_validation/zoneA_train/build_pps.py JUG [--device cuda:1]

Uses the coverage-set export path (scripts/omy_coverage_sets.py export_chunk) on our demos:
1. rows: each recorded training layout's first successful human attempt, plus each MimicGen layout's successful
   demo; assessed by final_dataset.gather_candidates with the standard quality thresholds (LIMITS). Pool
   generations are admitted only with allow_pool_sources=True and when the demo has one recorded parent.
2. pool: final_dataset.export -> ROOT/pools/T50/SESSION (verify_pool).
3. training: automatic_dataset.process_one renders cameras -> ROOT/training/SESSION/training.hdf5 (verify_final).
4. PPS: pps_hdf5.export_session -> ROOT/pps/T50/SESSION/{pps.hdf5, manifest.json, validation.json} (verify_session).
ROOT = output/omy_pps/jugs_pnp_train/JUG; SESSION = jugs_pnp_train_JUG_human. Every stage is skipped when its
verified output exists. Stops before rendering if fewer than TOTAL demos pass the gates.
"""
import argparse, glob, json, os, re, sys, time
from collections import Counter
from pathlib import Path
import h5py

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from robolab.core.omy_teleop.final_dataset import export, gather_candidates, read_json  # noqa: E402
from robolab.core.omy_teleop.pipeline import LIMITS, atomic_json, freeze_training_plan, training_options, verify_pool  # noqa: E402
from robolab.core.omy_postprocess import pps_hdf5  # noqa: E402
from robolab.core.omy_postprocess.automatic_dataset import process_one, verify_final  # noqa: E402

Z = REPO / 'output/simple_pnp_v2_validation/zoneA_train'


def successes(path):
    with h5py.File(path) as h:
        return [k for k in sorted(h.get('data', {}), key=lambda n: int(n.split('_')[1])) if h['data'][k].attrs.get('success')]



def current_instruction(class_names):
    """The one default instruction of these jugs_pnp_train task classes, read from source (no imports)."""
    import ast
    found = set()
    for path in (REPO / 'robolab/tasks/jugs_pnp_train').glob('*.py'):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef) and node.name in class_names:
                for stmt in node.body:
                    target = stmt.targets[0] if isinstance(stmt, ast.Assign) else getattr(stmt, 'target', None)
                    if isinstance(target, ast.Name) and target.id == 'instruction':
                        value = ast.literal_eval(stmt.value)
                        found.add(value['default'] if isinstance(value, dict) else value)
    if len(found) != 1:
        raise SystemExit(f'expected one current instruction for {len(class_names)} tasks, found {sorted(found)}')
    return found.pop()

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('jug'); ap.add_argument('--device', default='cuda:1'); ap.add_argument('--total', type=int, default=50)
    args = ap.parse_args()
    jug, total = args.jug, args.total
    session = f'jugs_pnp_train_{jug}_human'
    root = REPO / 'output/omy_pps/jugs_pnp_train' / jug
    roots = {'collected': (REPO / 'output/omy_teleop').resolve(), 'generated': (REPO / f'output/omy_mimicgen/jugs_pnp_train_{jug}').resolve(),
             'training': root / 'training', 'cache': root / 'cache'}
    pool_dir, pps_root = root / 'pools/T50' / session, root / 'pps/T50'
    rows_m = [t for t in read_json(REPO / 'robolab/tasks/jugs_pnp_train/manifest.json')['tasks'] if t.get('alias', t['target']) == jug]
    tasks = {t['layout']: t['class_name'] for t in rows_m}
    family_task = {re.sub(r'\d{3}Task$', '', t) for t in tasks.values()}
    assert len(family_task) == 1, family_task
    family_task = family_task.pop()
    sel = read_json(Z / f'selection/{jug}.json')['targets']

    if not (pool_dir / 'dataset.json').exists():
        recordings, human_layouts = {}, []
        # Objects with more than 10 recorded humans (T50 pools allow <= 10 collected) name the 10 to keep.
        keep_path = Z / f'targets/{jug}_pps_humans.json'
        keep = set(read_json(keep_path)['humans']) if keep_path.exists() else None
        dropped = set(read_json(keep_path)['recorded']) - keep if keep_path.exists() else set()
        for t in sel:
            if t['layout'] in dropped:
                human_layouts.append(t['layout'])  # recorded human used only as a MimicGen source; no training row
                continue
            for f in sorted(glob.glob(str(REPO / f"output/omy_teleop/jugs_pnp_train_{jug}*/**/{tasks[t['layout']]}/**/omy_demos.hdf5"), recursive=True)):
                ok = successes(f)
                if ok:
                    recordings[str(Path(f).resolve())] = {'kind': 'collected', 'session': session, 'accepted': [ok[0]],
                                                          'layout': t['layout']}
                    human_layouts.append(t['layout']); break
        for t in sel:
            if t['layout'] in human_layouts:
                continue
            f = roots['generated'] / t['id'] / 'omy_demos.hdf5'
            if not f.exists():
                continue
            ok = successes(f)
            if not ok:
                continue
            with h5py.File(f) as h:
                parent = json.loads(h['data'][ok[0]].attrs['mimicgen_source'])['source']
            recordings[str(f.resolve())] = {'kind': 'generated', 'session': session, 'accepted': [ok[0]], 'job_id': t['id'],
                                            'layout': t['layout'], 'parent_source': str(Path(parent['file']).parent),
                                            'parent_episode': parent['episode']}
        family = rows_m[0]['target']
        rows, rejected = gather_candidates(recordings, family, LIMITS, allow_pool_sources=True)
        kinds = Counter(r['kind'] for r in rows)
        print(f'{jug}: admitted {dict(kinds)}; rejected {len(rejected)}', flush=True)
        for r in rejected:
            print('  rejected', r.get('episode'), Path(r['file']).parent.name, r['reasons'], flush=True)
        if len(rows) < total:
            atomic_json(root / 'rejected.json', {'rows': len(rows), 'rejected': rejected})
            raise SystemExit(f'{jug}: only {len(rows)} of {total} demos pass the gates; see {root / "rejected.json"}')
        # Humans first, then generated in selection order; keep exactly TOTAL.
        order = {t['layout']: i for i, t in enumerate(sel)}
        rows.sort(key=lambda r: (r['kind'] != 'collected', order[recordings[r['file']]['layout']]))
        rows = rows[:total]
        kinds = Counter(r['kind'] for r in rows)
        manifest = {'schema_version': 1, 'status': 'complete', 'session': session, 'family': family, 'thresholds': LIMITS,
                    'generation_mode': 'pool_nearest_neighbor_object', 'generator_profile': 'p4', 'arm': 'T50',
                    'selected_count': len(rows), 'counts_by_kind': dict(kinds),
                    'layouts': {'suite': 'jugs_pnp_train', 'zone': {'x': [0.455, 0.7375], 'y': [0.1125, 0.3875]},
                                'separation_m': {'from_eval': 0.025, 'between_training': 0.025}, 'selection': str(Z / f'selection/{jug}.json')},
                    'method': 'zoneA_train: every training layout once; human teleop (first successful attempt per layout) + '
                              'one MimicGen demo per remaining layout at its exact pose (p4, source pool of the screened human '
                              'recordings, nearest_neighbor_object nn-k 3; each demo has one recorded parent)'}
        export(pool_dir, rows, manifest)
    pool = verify_pool(pool_dir, total)
    humans = pool['counts_by_kind'].get('collected', 0)
    print(f'{jug}: pool {pool_dir} {pool["counts_by_kind"]}', flush=True)

    # Prompt from the current task files, not the recordings' env_cfg.json: the milkjug_a01/a02 humans were
    # recorded before the 2026-11-27 plain-name rewrite and still store the old prompt.
    prompt = current_instruction(set(tasks.values()))
    print(f'{jug}: prompt {prompt!r}', flush=True)
    freeze_training_plan(pool, roots, total, humans, instruction=prompt)
    training = roots['training'] / session
    if not training.exists():
        process_one(session, roots['collected'], roots['generated'], roots['training'], roots['cache'],
                    count=total, collected_count=humans, device=args.device)
    final = verify_final(training, training_options(session, roots, total, humans))
    if {r['fingerprint'] for r in final['episodes']} != {r['fingerprint'] for r in pool['episodes']}:
        raise SystemExit('training file does not match the pool')
    pps = pps_root / session
    if not pps.exists():
        pps_hdf5.export_session(pool_dir, training, pps_root, task=family_task)
    exported = pps_hdf5.verify_session(pps, pool_dir, training)
    atomic_json(root / 'done.json', {'pps': str(pps), 'sha256': exported['sha256'], 'episodes': total,
                                     'counts_by_kind': pool['counts_by_kind'], 'task': family_task, 'verified_unix_s': time.time()})
    print(f'{jug}: PPS {pps / pps_hdf5.FILE_NAME} verified ({total} episodes, {pool["counts_by_kind"]})', flush=True)


if __name__ == '__main__':
    main()
