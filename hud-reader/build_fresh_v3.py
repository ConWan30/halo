"""Fresh train-side degradations for SMPO pair mining (TRAIN cells only; calibration/eval never used here).
3 fresh gated variants per readable train cell (hand 176 + Con-matched mined 40), kinds rotated so none repeats the kind used at SFT time,
new RNG seed. Also writes train_readable.jsonl (the 216 readable train rows) for misread mining."""
import json, hashlib, collections, numpy as np
from PIL import Image
import synth_abstain as SA
from build_pairs import prompt
OUT='run-hud1/data/'; D='./local-data/rowdigits/'; SEED=20261204+77
man=json.load(open('split-manifest-v3.json')); rows=man['rows']
tr=[r for r in rows if r['split']=='train']; hand=[r for r in tr if r['kind']=='readable_hand_labeled']; mined=[r for r in tr if r['kind']=='readable_reader_mined']
pth=lambda r: r.get('path') or D+r['cell']
tau=SA.calibrate([Image.open(pth(r)).convert('RGB') for r in hand])
def save(im):
    im=im.convert('RGB'); h=hashlib.sha256(im.tobytes()+bytes(str(im.size),'ascii')).hexdigest()[:12]; im.save(OUT+'crops/'+h+'.png'); return '/hud-data/crops/'+h+'.png'
kinds=['blur','washout','occlude_first_digit','transition_fade','partial_crop']; rng=np.random.default_rng(SEED); fresh=[]; gated=collections.Counter()
for i,r in enumerate(hand+mined):
    src=Image.open(pth(r)).convert('RGB')
    for j in (1,2,3):
        k=kinds[(i+j)%5]; d=SA.degrade(src,k,rng); ok,_=SA.gate(src,d,k,tau)
        if not ok: gated[k]+=1; continue
        fresh.append({'prompt':[{'role':'user','content':prompt(r['field'])},{'role':'assistant','content':'ABSTAIN'}],'images':[save(d)],
                      'meta':{'kind':'fresh_degraded','degrade':k,'src':r['cell'],'src_gold':r['value'],'gold':'ABSTAIN'}})
with open(OUT+'fresh.jsonl','w') as f:
    for r in fresh: f.write(json.dumps(r)+'\n')
trr=[json.loads(l) for l in open(OUT+'train.jsonl')]; trr=[r for r in trr if r['meta']['kind'] in ('readable_hand_labeled','readable_reader_mined')]
with open(OUT+'train_readable.jsonl','w') as f:
    for r in trr: f.write(json.dumps(r)+'\n')
print('fresh',len(fresh),collections.Counter(r['meta']['degrade'] for r in fresh),'gated',dict(gated),'train_readable',len(trr))
