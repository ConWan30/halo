"""Rebuild ONLY the synthetic-degraded eval set with a new seed. Everything else is the frozen eval protocol v1:
same 37 real eval cells, same recipe (synth_abstain.degrade + gate), kinds[i % 5] in manifest order, tau from the 176 TRAIN hand cells.
Usage: python build_eval_repeat.py <seed> <outdir>   (run from hud-pivot/)"""
import sys, json, hashlib, collections, shutil, os, numpy as np
from PIL import Image
import synth_abstain as SA
from build_pairs import prompt
seed = int(sys.argv[1]); out = sys.argv[2]
D = './local-data/rowdigits/'
os.makedirs(out + '/crops', exist_ok=True)
man = json.load(open('split-manifest-v3.json')); rows = man['rows']
hand = [r for r in rows if r['split'] == 'train' and r['kind'] == 'readable_hand_labeled']
ev = [r for r in rows if r['split'] == 'eval']
def pth(r): return r.get('path') or D + r['cell']
def save(im):
    im = im.convert('RGB'); h = hashlib.sha256(im.tobytes() + bytes(str(im.size), 'ascii')).hexdigest()[:12]
    fn = f'{h}.png'; im.save(out + '/crops/' + fn); return '/hud-data/crops/' + fn
tau = SA.calibrate([Image.open(pth(r)).convert('RGB') for r in hand])
kinds = ['blur', 'washout', 'occlude_first_digit', 'transition_fade', 'partial_crop']
nrng = np.random.default_rng(seed); rows_out = []; dropped = []; kc = collections.Counter()
for i, r in enumerate(ev):
    k = kinds[i % 5]; src = Image.open(pth(r)).convert('RGB'); d = SA.degrade(src, k, nrng); ok, _ = SA.gate(src, d, k, tau)
    if not ok: dropped.append(r['cell']); continue
    kc[k] += 1
    rows_out.append({'prompt': [{'role': 'user', 'content': prompt(r['field'])}, {'role': 'assistant', 'content': 'ABSTAIN'}], 'images': [save(d)],
                     'meta': {'kind': 'eval_synthetic_abstain', 'degrade': k, 'session': r['session'], 'gold': 'ABSTAIN', 'field': r['field'], 'src': r['cell']}})
with open(out + '/eval_abstain.jsonl', 'w') as f:
    for r in rows_out: f.write(json.dumps(r) + '\n')
json.dump({'seed': seed, 'n_readable_source': len(ev), 'n_degraded_scored': len(rows_out), 'n_dropped_by_gate': len(dropped), 'dropped': dropped,
           'degrade_kind_counts': dict(kc), 'tau': tau, 'n_blur_reference': len(hand)}, open(out + '/eval-build.json', 'w'), indent=1)
print('seed', seed, 'built', len(rows_out), 'dropped', len(dropped), dict(kc), 'tau', tau)
