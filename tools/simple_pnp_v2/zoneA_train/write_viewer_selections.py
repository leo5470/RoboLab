#!/usr/bin/env python3
"""Write output/omy_mimicgen/jugs_pnp_train_<obj>/selection.json for the demo-library viewer.

Lists exactly the generated episodes admitted to the object's T50 PPS training pool
(output/omy_pps/jugs_pnp_train/<obj>/pools/T50/*/dataset.json), so the viewer shows what was trained on.
Task = the generated demo's target layout (training manifest class name). Viewer-only; touches no training data.
"images": the export's full-resolution render (cache/*/rendered/*/<episode>/images.hdf5, matched by the source file
and episode its manifest records), so the video worker encodes those frames instead of re-rendering; the worker
still checks that render's source/config hashes and render settings before using it.
"""
import glob, json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
man = json.load(open(REPO / 'robolab/tasks/jugs_pnp_train/manifest.json'))['tasks']
LABEL = {}  # viewer family: {name}_{object_id}, e.g. milkjug_a01_230, mug_301
for _t in man:
    LABEL.setdefault(_t.get('alias', _t['target']), f"{_t['target']}_{_t['catalog_index']:03d}")
def rendered(obj):
    out = {}
    for m in glob.glob(str(REPO / f'output/omy_pps/jugs_pnp_train/{obj}/cache/*/rendered/*/*/manifest.json')):
        j = json.load(open(m)); images = Path(m).parent / 'images.hdf5'
        if j.get('status') == 'rendered_for_review' and images.is_file():
            out[(str(Path(j['source']).resolve()), j['profile'].get('source_group'))] = str(images)
    return out


for pool in sorted(glob.glob(str(REPO / 'output/omy_pps/jugs_pnp_train/*/pools/T50/*/dataset.json'))):
    obj = Path(pool).parts[-5]
    if len(sys.argv) > 1 and obj not in sys.argv[1:]:
        continue
    tasks = {t['layout']: t['class_name'] for t in man if t.get('alias', t['target']) == obj}
    gen = [e for e in json.load(open(pool))['episodes'] if e['kind'] == 'generated']
    run = REPO / f'output/omy_mimicgen/jugs_pnp_train_{obj}'
    eps, cache = [], rendered(obj)
    for e in gen:
        f = Path(e.get('source_file') or e['file']).resolve()
        assert f.is_relative_to(run) and f.is_file(), f
        eps.append({'file': str(f), 'episode': e['episode'], 'family': LABEL[obj],
                    'task': tasks[e['layout']], 'job_id': e['job_id'], 'layout': e['layout'],
                    'anchor_task': e['task'],
                    **({'images': cache[(str(f), 'data/' + e['episode'])]} if (str(f), 'data/' + e['episode']) in cache else {})})
    out = {'schema_version': 1, 'note': 'viewer selection: generated episodes of the T50 PPS training pool',
           'pool': pool, 'selected_count': len(eps), 'episodes': eps}
    (run / 'selection.json').write_text(json.dumps(out, indent=1))
    print(obj, len(eps), 'with cached frames', sum('images' in e for e in eps), run / 'selection.json')

# Human recordings: opt every jugs_pnp_train_* teleop folder into videos and point recordings that the
# training export rendered at those frames (library_labels.json "videos"/"images"; family etc. kept).
human_cache = {}
for obj_dir in sorted((REPO / 'output/omy_pps/jugs_pnp_train').iterdir()):
    if obj_dir.is_dir():
        human_cache.update({k: v for k, v in rendered(obj_dir.name).items() if '/omy_teleop/' in k[0]})
for labels_path in sorted(REPO.glob('output/omy_teleop/jugs_pnp_train_*/library_labels.json')):
    labels = json.loads(labels_path.read_text())
    folder = str(labels_path.parent.resolve()) + '/'
    labels['videos'] = True
    labels['images'] = {f'{src}::{grp}': img for (src, grp), img in sorted(human_cache.items()) if src.startswith(folder)}
    labels_path.write_text(json.dumps(labels, indent=1))
    print(labels_path.parent.name, 'videos on, cached frames', len(labels['images']))
