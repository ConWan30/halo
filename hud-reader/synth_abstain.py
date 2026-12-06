"""Synthetic ABSTAIN seeds + automatic legibility gate (local, CPU, no network).
Kinds: blur, washout, transition_fade (photometric), occlude_first_digit, partial_crop (geometric).
GATE (set from the seeds themselves, TRAIN cells only; eval/calibration/073204 never touched):
  photometric kinds must be at least as degraded as the BLUR reference seeds on BOTH
     C = ink/background contrast ratio (vs. source cell) and E = edge energy ratio (vs. source), each on a 1px-prefiltered image;
     tau_C, tau_E = MAX over the blur seeds of the train cells (the accepted unreadable reference, T17).
  geometric kinds must remove >= 95% (occlusion of first digit) / >= 50% (partial crop of last digit) of the target digit's ink pixels.
A seed that fails is dropped, never loosened."""
import numpy as np
from PIL import Image, ImageFilter

def _otsu(a):
    h,_=np.histogram(a,bins=256,range=(0,256)); t=h.sum(); s=(np.arange(256)*h).sum(); b=wb=best=th=0
    for i in range(256):
        wb+=h[i]
        if wb==0: continue
        wf=t-wb
        if wf==0: break
        b+=i*h[i]; m=b/wb; mf=(s-b)/wf; v=wb*wf*(m-mf)**2
        if v>best: best=v; th=i
    ink=a>th
    return ~ink if ink.mean()>0.5 else ink

def ink_mask(im): return _otsu(np.array(im.convert('L')).astype(float))

def digit_runs(mask):
    cols=mask.any(0); runs=[]; s=None
    for x,v in enumerate(cols):
        if v and s is None: s=x
        if not v and s is not None: runs.append((s,x-1)); s=None
    if s is not None: runs.append((s,len(cols)-1))
    return runs

def bg_color(im):
    a=np.array(im.convert('RGB')); m=ink_mask(im); return tuple(int(v) for v in np.median(a[~m],axis=0))

def degrade(im, kind, rng):
    im=im.convert('RGB'); a=np.array(im).astype(float)
    if kind=='blur':
        return im.filter(ImageFilter.GaussianBlur(2.2))
    if kind in ('washout','transition_fade'):
        tgt=np.array((236,236,236) if kind=='washout' else (8,8,8),float)
        out=a*0.02+tgt*0.98                      # ink/background contrast reduced to 2%
        out=out+rng.normal(0,4.0,out.shape)      # noise at or above the remaining ~2-4 level signal
        return Image.fromarray(np.clip(out,0,255).astype(np.uint8))
    m=ink_mask(im); runs=digit_runs(m); bg=bg_color(im); out=im.copy(); px=out.load()
    if kind=='occlude_first_digit':
        c0,c1=runs[0]; c0=max(0,c0-2); c1=min(im.size[0]-1,c1+2)      # covers the whole first digit +-2 px
        fill=(205,205,212)                                              # bright opaque occluder, far from dark bg (lum ~27) and from ink (~110)
        for x in range(c0,c1+1):
            for y in range(im.size[1]): px[x,y]=fill
        return out
    if kind=='partial_crop':
        c0,c1=runs[-1]; cut=(c0+c1)//2                                   # cut through the middle of the last digit
        for x in range(cut,im.size[0]):
            for y in range(im.size[1]): px[x,y]=bg
        return out
    raise ValueError(kind)

def _pre(im): return np.array(im.convert('L').filter(ImageFilter.GaussianBlur(1.0))).astype(float)
def metrics(src, seed):
    m=ink_mask(src); s=_pre(src); d=_pre(seed)
    cs=abs(s[m].mean()-s[~m].mean()); cd=abs(d[m].mean()-d[~m].mean())
    es=np.hypot(*np.gradient(s)).mean(); ed=np.hypot(*np.gradient(d)).mean()
    return {'C':float(cd/max(cs,1e-6)),'E':float(ed/max(es,1e-6))}

def geometric_removed(src, seed, kind):
    m=ink_mask(src); runs=digit_runs(m); c0,c1=runs[0] if kind=='occlude_first_digit' else runs[-1]
    region=m[:,c0:c1+1]
    sa=np.array(seed.convert('RGB')).astype(int); sb=np.array(src.convert('RGB')).astype(int)
    changed=(sa!=sb).any(2)[:,c0:c1+1]&region       # source ink pixels of the target digit that the seed overwrote
    return float(changed.sum()/max(region.sum(),1))

def calibrate(train_images, seed=1):
    """tau from blur seeds on TRAIN cells only."""
    rng=np.random.default_rng(seed); ms=[metrics(im,degrade(im,'blur',rng)) for im in train_images]
    return {'tau_C':max(x['C'] for x in ms),'tau_E':max(x['E'] for x in ms),'n_blur_reference':len(ms),
            'blur_C_median':float(np.median([x['C'] for x in ms])),'blur_E_median':float(np.median([x['E'] for x in ms]))}

def gate(src, seed, kind, tau):
    if kind=='blur': return True, {}
    if kind in ('washout','transition_fade'):
        m=metrics(src,seed); return (m['C']<=tau['tau_C'] and m['E']<=tau['tau_E']), m
    r=geometric_removed(src,seed,kind); need=0.95 if kind=='occlude_first_digit' else 0.50
    return r>=need, {'removed_ink_fraction':r}
