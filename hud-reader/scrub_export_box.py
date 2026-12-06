"""Box-side scrubbed exporter for the Halo HUD number cells (local only: no network, no upload).
Implements SCRUB-SPEC.md for the real cells of split-manifest-v3.json.
Usage: python3 scrub_export_box.py --manifest <split-manifest-v3.json> --out <export root> [--mask-list masks.json]
Layout written under <out>:
  images/<12 hex>.png        re-encoded PNGs, no ancillary chunks (this is the directory leakage_check.py is run on)
  manifest.csv               opaque_id,field,value,split   (nothing else)
  private/                   salt, opaque_id->source map, export rows, report.json (NEVER published, NEVER committed)
Rules enforced (a violation rejects/holds the crop, it is never "fixed" by shifting a mask):
  size: longest side <= 400, shortest >= 8; 1280x720-class frames refused
  held: cells listed in the manifest's `held` (left-edge ink) are never exported
  automated edge rule (readable cells only; ABSTAIN fades have no stable ink): ink in column 0 -> HOLD (left edge);
     left margin < 2 px -> REJECT; ink in bottom row -> REJECT; ink in top row -> FLAG (kept, per spec: tall digits touch it)
  masks (optional mask list {cell: [[x0,y0,x1,y1],...]}): solid fill (never blur), must end left of a guard line 3 px left of the first digit
"""
import argparse, csv, hashlib, json, os, secrets, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_abstain as SA

FORBID = ['081652', '083253', '091204', '133629', '201029', '073204', '211713', 'T-0018']

def edge_info(im):
    m = SA.ink_mask(im); cols = np.where(m.any(0))[0]; rows = np.where(m.any(1))[0]
    if len(cols) == 0: return None
    return dict(left=int(cols[0]), right=int(im.size[0]-1-cols[-1]), top=int(rows[0]), bottom=int(im.size[1]-1-rows[-1]), first_digit_x=int(cols[0]))

def apply_masks(im, boxes, first_digit_x):
    out = im.copy(); px = out.load()
    for (x0, y0, x1, y1) in boxes:
        if x1 > first_digit_x - 3: raise SystemExit(f'mask enters the first-digit guard band ({x1} > {first_digit_x-3}); re-cut, do not shift')
        for x in range(max(0, x0-2), x1+3):
            for y in range(max(0, y0-2), min(im.size[1], y1+3)): px[x, y] = (0, 0, 0)
    return out

def fresh_png(im, path):
    clean = Image.fromarray(np.array(im.convert('RGB')), 'RGB')   # fresh image from raw pixels only: no tEXt/iTXt/EXIF/ICC
    clean.save(path, optimize=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--manifest', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--mask-list'); a = ap.parse_args()
    man = json.load(open(a.manifest)); rows = man['rows']; held = set(man.get('held', []))
    masks = json.load(open(a.mask_list)) if a.mask_list else {}
    img_dir = os.path.join(a.out, 'images'); priv = os.path.join(a.out, 'private')
    os.makedirs(img_dir, exist_ok=True); os.makedirs(priv, exist_ok=True)
    sp = os.path.join(priv, 'salt.private')
    if not os.path.exists(sp):
        with open(sp, 'w') as f: f.write(secrets.token_hex(16))
        os.chmod(sp, 0o600)
    salt = open(sp).read().strip()
    exported, flagged, dropped, excluded = [], [], [], []
    for r in rows:
        blob = json.dumps(r)
        bad = [f for f in FORBID if f in blob]
        if bad: excluded.append((r['cell'], 'forbidden id ' + ','.join(bad))); continue
        if r['cell'] in held: dropped.append((r['cell'], 'HELD left-edge ink (manifest held list)')); continue
        im = Image.open(r['path']).convert('RGB')
        if im.size == (1280, 720) or max(im.size) > 400 or min(im.size) < 8: dropped.append((r['cell'], f'REJECT non-tight crop {im.size}')); continue
        flag = None
        if r['kind'].startswith('readable'):
            e = edge_info(im)
            if e is None: dropped.append((r['cell'], 'REJECT no ink found')); continue
            if e['left'] == 0: dropped.append((r['cell'], 'HOLD left-edge ink (column 0), same rule as the spec 6')); continue
            if e['left'] < 2: dropped.append((r['cell'], f"REJECT left margin {e['left']} px < 2")); continue
            if e['bottom'] == 0: dropped.append((r['cell'], 'REJECT ink in bottom row')); continue
            if e['top'] == 0: flag = 'top-row ink (flagged, not held)'
            if r['cell'] in masks: im = apply_masks(im, masks[r['cell']], e['first_digit_x'])
        oid = hashlib.sha256((salt + r['cell']).encode()).hexdigest()[:12]
        fresh_png(im, os.path.join(img_dir, oid + '.png'))
        field = r['field'] if r['field'] != 'abstain' else r.get('field_pos', 'UNKNOWN')
        exported.append(dict(opaque_id=oid, field=field, value=r['value'], split=r['split'], _cell=r['cell'], _session=r['session'], _kind=r['kind'], _size=list(im.size), _flag=flag))
        if flag: flagged.append((r['cell'], oid, flag))
    assert len({e['opaque_id'] for e in exported}) == len(exported), 'opaque id collision'
    with open(os.path.join(a.out, 'manifest.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['opaque_id', 'field', 'value', 'split'])
        for e in sorted(exported, key=lambda e: e['opaque_id']): w.writerow([e['opaque_id'], e['field'], e['value'], e['split']])
    json.dump({e['opaque_id']: {k[1:]: v for k, v in e.items() if k.startswith('_')} for e in exported}, open(os.path.join(priv, 'export-map.private.json'), 'w'), indent=1)
    keep = {e['_cell'] for e in exported}
    json.dump({'rows': [r for r in rows if r['cell'] in keep]}, open(os.path.join(priv, 'export-rows.private.json'), 'w'), indent=1)
    rep = dict(exported=len(exported), dropped=dropped, excluded=excluded, flagged=flagged, masks_applied=len(masks))
    json.dump(rep, open(os.path.join(priv, 'report.json'), 'w'), indent=1)
    from collections import Counter
    print('exported', len(exported)); print('by split', dict(Counter(e['split'] for e in exported)))
    print('by field', dict(sorted(Counter(e['field'] for e in exported).items())))
    print('by split x field', {f'{s}/{f}': n for (s, f), n in sorted(Counter((e['split'], e['field']) for e in exported).items())})
    print('by kind', dict(Counter(e['_kind'] for e in exported)))
    print('sizes', dict(Counter(tuple(e['_size']) for e in exported)))
    print('masks applied', len(masks), '(mask list', 'given' if a.mask_list else 'EMPTY: none given', ')')
    print('excluded (forbidden ids):', excluded or 'none')
    print('dropped/held/rejected:'); [print(' -', c, '|', why) for c, why in dropped]
    print('flagged (kept):'); [print(' -', c, oid, why) for c, oid, why in flagged]
main()
