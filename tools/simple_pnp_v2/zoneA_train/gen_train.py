"""Training-layout candidates for jugs_pnp: frozen v2 sampler + zone + separation masks.
argv[1] = reach map; eval records from zoneA/generation. Separation from eval >= EVAL_SEP,
from accepted training candidates of the same jug >= SELF_SEP (unconditional, jug position only)."""
import sys, json, glob, numpy as np
from pathlib import Path
ROOT = Path('/tmp2/leocheng/forks/RoboLab'); sys.path[:0] = [str(ROOT / 'tools/simple_pnp_v2')]
import generate_scenes as G
REACH = sys.argv.pop(1)
import os; PACK = os.environ.get('PACK') == '1'
ZONE = dict(x=(0.455, 0.7375), y=(0.1125, 0.3875)); EVAL_SEP, SELF_SEP = 0.027, 0.025
EVAL = {}
for f in glob.glob(str(ROOT / 'output/simple_pnp_v2_validation/zoneA/generation/*.json')):
    r = json.load(open(f)); EVAL.setdefault(r['prim_name'], []).append(r['measurements']['composed_target_center_xy'])
EVAL = {k: np.array(v) for k, v in EVAL.items()}
_Reach = G.Reach; G.Reach = lambda path: _Reach(REACH)
_mask = G.Generator.target_mask
def target_mask(self, P, yaw, entry, b, refs, accepted, handle):
    m, sep = _mask(self, P, yaw, entry, b, refs, accepted, handle)
    # Eval-only novelty rules (v2 vs v1 production) do not apply to new training layouts;
    # v2_diversity is replaced by the unconditional train_separation below.
    for k in ("v1_target_novelty", "v1_offset_novelty", "v2_diversity"):
        m[k] = np.ones(len(P), bool)
    m["zone"] = (P[:,0]>=ZONE['x'][0])&(P[:,0]<=ZONE['x'][1])&(P[:,1]>=ZONE['y'][0])&(P[:,1]<=ZONE['y'][1])
    E = EVAL[entry['prim_name']]
    m["eval_separation"] = np.min(np.linalg.norm(P[:,None]-E[None], axis=-1), 1) >= EVAL_SEP
    s = np.ones(len(P), bool)
    for a in accepted:
        s &= np.linalg.norm(P - a["target_center_xy"], axis=1) >= SELF_SEP
    m["train_separation"] = s
    if PACK and len(P) > 1:  # dense fill: keep only the first feasible cell in x-then-y scan order
        ok = np.all(list(m.values()), 0); keep = np.zeros(len(P), bool)
        idx = np.flatnonzero(ok)
        if len(idx):
            keep[idx[np.lexsort((P[idx, 1], P[idx, 0]))[0]]] = True
        m["scan_pack"] = keep | ~ok
    return m, sep
G.Generator.target_mask = target_mask
_bin = G.Generator.bin_mask
def bin_mask(self, P, entry, refs):
    m = _bin(self, P, entry, refs); m["v1_bin_novelty"] = np.ones(len(P), bool); return m
G.Generator.bin_mask = bin_mask
G.main()
