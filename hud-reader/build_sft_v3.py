"""Build the HUD smoke-run data from split-manifest-v3.json (train + calibration only; eval is NOT opened).
train.jsonl: readable hand cells (176) + readable reader-mined cells Con checked (40) + synthetic ABSTAIN variants of the hand cells
  (blur/washout/occlude/fade/partial, legibility-gated, tau from TRAIN cells only) + Con-checked real ABSTAIN crops (19).
calib.jsonl: 31 readable calibration cells (092413) -> eval_loss monitor + greedy read.
calib_abstain.jsonl: degraded versions of those same calibration cells (same gate, tau from TRAIN) -> abstain-behavior check.
Images are copied to run-hud1/data/crops/ under opaque sha256-prefix names."""
import json, hashlib, random, collections, shutil, numpy as np
from PIL import Image
import synth_abstain as SA
from build_pairs import prompt
OUT='run-hud1/data/'; D='./local-data/rowdigits/'; SEED=20261204
man=json.load(open('split-manifest-v3.json')); rows=man['rows']
FORB=('073204','133629','211713','081652','083253','091204')
assert not any(f in json.dumps(rows) for f in FORB)
assert not any(r['split']=='eval' for r in rows if r['split']!='eval')
def pth(r): return r.get('path') or D+r['cell']
def save(im):
    im=im.convert('RGB'); h=hashlib.sha256(im.tobytes()+bytes(str(im.size),'ascii')).hexdigest()[:12]; fn=f'{h}.png'; im.save(OUT+'crops/'+fn); return '/hud-data/crops/'+fn
def row(field,ans,img,meta): return {'prompt':[{'role':'user','content':prompt(field)},{'role':'assistant','content':ans}],'images':[img],'meta':meta}
tr=[r for r in rows if r['split']=='train']; hand=[r for r in tr if r['kind']=='readable_hand_labeled']
mined=[r for r in tr if r['kind']=='readable_reader_mined']; real=[r for r in tr if r['kind']=='real_abstain_candidate']
tau=SA.calibrate([Image.open(pth(r)).convert('RGB') for r in hand]); print('tau',tau)
nrng=np.random.default_rng(SEED); kinds=['blur','washout','occlude_first_digit','transition_fade','partial_crop']
train=[]; gated=collections.Counter()
for r in hand+mined:
    train.append(row(r['field'],r['value'],save(Image.open(pth(r))),{'kind':r['kind'],'session':r['session'],'gold':r['value']}))
for i,r in enumerate(hand):
    k=kinds[i%5]; src=Image.open(pth(r)).convert('RGB'); d=SA.degrade(src,k,nrng); ok,_=SA.gate(src,d,k,tau)
    if not ok: gated[k]+=1; continue
    train.append(row(r['field'],'ABSTAIN',save(d),{'kind':'synthetic_abstain','degrade':k,'session':r['session'],'gold':'ABSTAIN'}))
for r in real:
    train.append(row(r['field_pos'],'ABSTAIN',save(Image.open(pth(r))),{'kind':'real_abstain_con_checked','session':r['session'],'gold':'ABSTAIN'}))
random.Random(SEED).shuffle(train)
cal=[r for r in rows if r['split']=='calibration']; calib=[]; calib_abs=[]
nrng2=np.random.default_rng(SEED+1)
for i,r in enumerate(cal):
    calib.append(row(r['field'],r['value'],save(Image.open(pth(r))),{'kind':'calibration_readable','session':r['session'],'gold':r['value']}))
    k=kinds[i%5]; src=Image.open(pth(r)).convert('RGB'); d=SA.degrade(src,k,nrng2); ok,_=SA.gate(src,d,k,tau)
    if ok: calib_abs.append(row(r['field'],'ABSTAIN',save(d),{'kind':'calibration_synthetic_abstain','degrade':k,'session':r['session'],'gold':'ABSTAIN'}))
for n,rs in (('train',train),('calib',calib),('calib_abstain',calib_abs)):
    with open(OUT+n+'.jsonl','w') as f:
        for r in rs: f.write(json.dumps(r)+'\n')
c=collections.Counter(r['meta']['kind'] for r in train); print('train',len(train),dict(c),'gated out',dict(gated))
print('calib',len(calib),'calib_abstain',len(calib_abs))
