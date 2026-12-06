"""Split v3 (Con's blind reads 2026-12-04, con-reads-20261204.csv). Built from split-manifest-v2.json.
- N27 (6c45046c598d.png, 194037): Con read 13, key said ABSTAIN -> dropped from training entirely (not relabeled).
- 145809 readable_reader_mined cells Con read and that matched -> train.
- real_abstain_candidate cells Con saw (N sheet) and read '?' (matched) -> train; every other candidate (never seen) -> excluded.
- calibration (092413) and eval (202724) rows unchanged."""
import json,csv,collections
m=json.load(open('split-manifest-v2.json')); rows=m['rows']; cells={r['cell']:r for r in rows}
key=list(csv.DictReader(open('spotcheck2-key.csv'))); reads=dict(csv.reader(open('con-reads-20261204.csv')))
def norm(l): return 'ABSTAIN' if l=='ABSTAIN' else l
verified={}; dropped=[]
for k in key:
    rd=reads[k['spot_id']]; rd='ABSTAIN' if rd=='?' else rd
    if rd==k['label']: verified[k['source_cell']]=k['spot_id']
    else: dropped.append({'spot_id':k['spot_id'],'cell':k['source_cell'],'key':k['label'],'con_read':rd})
out=[];excl=[];dropped_cells={d['cell'] for d in dropped}
for r in rows:
    r=dict(r); kind=r.get('kind','readable_hand_labeled')
    if r['cell'] in dropped_cells: r['split']='dropped_mismatch'; excl.append(r); continue
    if kind=='real_abstain_candidate' or kind=='readable_reader_mined':
        if r['cell'] in verified:
            r['split']='train'; r['label_source']=f"Con blind read {verified[r['cell']]} matched key (2026-12-04)"
        else:
            r['split']='excluded_unchecked'; excl.append(r); continue
    out.append(r)
man={'rule':m['rule'],'version':'v3','rows':out,'held':m['held'],'excluded_not_in_training':[{'cell':r['cell'],'session':r['session'],'kind':r.get('kind'),'why':r['split']} for r in excl],'dropped_mismatch':dropped}
json.dump(man,open('split-manifest-v3.json','w'),indent=1)
c=collections.Counter((r['split'],r.get('kind','readable_hand_labeled')) for r in out); print(dict(c))
print('excluded',collections.Counter(e['why'] for e in man['excluded_not_in_training']),'dropped',dropped)
