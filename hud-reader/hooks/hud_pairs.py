"""SMPO pair builder (TRAIN-only sources). Called inside Modal with SFT greedy outputs on train readable cells + fresh train-side degradations."""
import json, random, re
CONF = {'0':'8','1':'7','2':'7','3':'8','4':'9','5':'6','6':'8','7':'1','8':'0','9':'8'}   # ASSUMED glyph confusions (same as build_pairs.py)
def plausible_wrong(v, rng):
    out = []; i = rng.randrange(len(v)); out.append(v[:i] + CONF[v[i]] + v[i+1:]); n = int(v); out.append(str(n + 1 if (rng.random() < 0.5 or n == 0) else n - 1))
    return [x for x in dict.fromkeys(out) if x != v and x == str(int(x))]
def build(train_rows, readable_out, fresh_out, seed=20261204):
    rng = random.Random(seed); P = {'P1': [], 'P2': [], 'P2real': [], 'P3': []}
    def row(src, c, rj, t): return {'type': t, 'prompt': [{'role': 'user', 'content': src['prompt'][0]['content']}], 'chosen': [{'role': 'assistant', 'content': c}],
                                     'rejected': [{'role': 'assistant', 'content': rj}], 'images': src['images']}
    byfield = {}
    for r, o in readable_out:
        g = r['meta']['gold']; P['P1'].append(row(r, g, rng.choice(plausible_wrong(g, rng)), 'P1'))
        if o['kind'] == 'read' and o['pred'] != g: P['P3'].append(row(r, 'ABSTAIN', o['pred'], 'P3_readable_misread'))
        byfield.setdefault(r['prompt'][0]['content'], []).append(g)
    seen_src = set()
    for r, o in fresh_out:
        sg = r['meta']['src_gold']
        if o['kind'] == 'abstain':
            if r['meta']['src'] in seen_src: continue
            seen_src.add(r['meta']['src']); P['P2'].append(row(r, 'ABSTAIN', rng.choice([sg] + plausible_wrong(sg, rng)), 'P2'))
        elif o['kind'] == 'read':
            P['P3'].append(row(r, 'ABSTAIN', o['pred'], 'P3_degraded_sft_read'))
        elif 0 < len(o['pred']) <= 16 and o['pred'] != 'ABSTAIN':
            P['P3'].append(row(r, 'ABSTAIN', o['pred'], 'P3_degraded_sft_invalid'))
    for r in train_rows:
        if r['meta']['kind'] == 'real_abstain_con_checked':
            pool = byfield.get(r['prompt'][0]['content']) or ['0', '1', '12']
            P['P2real'].append(row(r, 'ABSTAIN', rng.choice(pool), 'P2real'))
    return P
def calib_pairs(calib_rows, calib_abs_rows, seed=1):
    rng = random.Random(seed); out = []
    for r in calib_rows:
        g = r['meta']['gold']; out.append({'prompt': [{'role': 'user', 'content': r['prompt'][0]['content']}], 'chosen': [{'role': 'assistant', 'content': g}],
                                           'rejected': [{'role': 'assistant', 'content': rng.choice(plausible_wrong(g, rng))}], 'images': r['images']})
    for r in calib_abs_rows:   # hallucinated rejected = a plausible read of the crop's own pre-degradation value is unknown here; use a confusion of a calibration readable value of the same field
        pool = [x['meta']['gold'] for x in calib_rows if x['prompt'][0]['content'] == r['prompt'][0]['content']] or ['0']
        out.append({'prompt': [{'role': 'user', 'content': r['prompt'][0]['content']}], 'chosen': [{'role': 'assistant', 'content': 'ABSTAIN'}],
                    'rejected': [{'role': 'assistant', 'content': rng.choice(pool)}], 'images': r['images']})
    return out
