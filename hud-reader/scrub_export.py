"""Scrub exporter (local). Input: list of allowed number-cell crops. Output: opaque-named PNGs with ALL metadata dropped,
plus export-map.private.json (opaque id -> source cell; NEVER published). Refuses anything that is not a tight crop."""
import json, sys, hashlib, os
from PIL import Image
def export(cells, src_dir, out_dir, salt):
    os.makedirs(out_dir, exist_ok=True); m={}
    for c in cells:
        im=Image.open(os.path.join(src_dir,c)).convert('RGB')
        if max(im.size)>400 or min(im.size)<8: raise SystemExit(f'refuse non-tight crop {c} {im.size}')
        oid=hashlib.sha256((salt+c).encode()).hexdigest()[:12]
        clean=Image.new('RGB',im.size); clean.putdata(list(im.getdata()))   # fresh image: no text chunks / EXIF / ICC
        clean.save(os.path.join(out_dir,oid+'.png'),optimize=True); m[oid]=c
    json.dump(m,open(os.path.join(out_dir,'..','export-map.private.json'),'w'),indent=1); return m
if __name__=='__main__':
    man=json.load(open('split-manifest.json'))['rows']; cells=[r['cell'] for r in man][:12]
    export(cells,'./local-data/rowdigits/','scrub-test/export','dec4-local-salt')
    print('exported',len(cells))
