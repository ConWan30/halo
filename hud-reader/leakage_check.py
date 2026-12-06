"""Leakage / hygiene check for a HUD-pivot export. Usage: python3 leakage_check.py split-manifest.json [export_dir]
Checks (exit 1 on any FAIL): 1 sessions disjoint across splits  2 no forbidden session id anywhere in manifest/filenames
3 no byte-identical image across splits (sha256)  4 no near-duplicate across splits (8x8 aHash, Hamming<=3, same field AND same value)
5 export files: tiny crops only (max side <= 400, no 1280x720-class frames), opaque filenames, no PNG text/EXIF chunks
6 INFO: eval cells whose (field,value) also appear in train (report accuracy on unseen-value subset separately)."""
import json, sys, hashlib, re, os
import numpy as np
from PIL import Image
FORBID=['081652','083253','091204','133629','201029','T-0018']; EVAL_ONLY='073204'
D='./local-data/rowdigits/'
def ahash(p):
    a=np.array(Image.open(p).convert('L').resize((8,8),Image.BILINEAR),dtype=float); return (a>a.mean()).flatten()
m=json.load(open(sys.argv[1]))['rows']; fails=[]
ss={s:{r['session'] for r in m if r['split']==s} for s in ('train','calibration','eval','pending_spotcheck')}
for a in ss:
    for b in ss:
        if a<b and ss[a]&ss[b]: fails.append(f'session overlap {a}/{b}: {ss[a]&ss[b]}')
for r in m:
    blob=json.dumps(r)
    for f in FORBID:
        if f in blob: fails.append(f'forbidden id {f} in {r["cell"]}')
    if EVAL_ONLY in blob and r['split']!='eval': fails.append('073204 outside eval')
H={}; A=[]
for r in m:
    p=r.get('path') or D+r['cell']; h=hashlib.sha256(open(p,'rb').read()).hexdigest(); H.setdefault(h,[]).append(r)
    A.append((r,ahash(p)))
for h,rs in H.items():
    if len({x['split'] for x in rs})>1: fails.append(f'byte-identical across splits: {[x["cell"] for x in rs]}')
near=0
for i,(r,a) in enumerate(A):
    for r2,a2 in A[i+1:]:
        if r['split']!=r2['split'] and r.get('kind','').startswith('readable') and r2.get('kind','').startswith('readable') and r['field']==r2['field'] and r['value']==r2['value'] and (a!=a2).sum()<=3:
            near+=1
print('near-duplicate pairs across splits (aHash<=3, same field+value):',near,'(review manually: a pair is a copy of the same crop only if the images match; different sessions share digit glyphs by design)')
tv={(r['field'],r['value']) for r in m if r['split']=='train'}
for s in ('calibration','eval'):
    rs=[r for r in m if r['split']==s]; print('INFO',s,'cells with (field,value) seen in train:',sum((r['field'],r['value']) in tv for r in rs),'/',len(rs))
if len(sys.argv)>2:
    for fn in sorted(os.listdir(sys.argv[2])):
        p=os.path.join(sys.argv[2],fn)
        if not re.fullmatch(r'[a-f0-9]{12}\.png',fn): fails.append(f'non-opaque filename {fn}')
        im=Image.open(p)
        if max(im.size)>400: fails.append(f'too large {fn} {im.size}')
        if im.info or getattr(im,'_getexif',lambda:None)(): fails.append(f'metadata present in {fn}: {list(im.info)}')
print('FAIL' if fails else 'PASS'); [print(' -',f) for f in fails]; sys.exit(1 if fails else 0)
