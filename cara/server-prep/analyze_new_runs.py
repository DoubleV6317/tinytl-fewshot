"""Check all 30 server results and report prespecified paired descriptive contrasts."""
import csv
import json
import math
from pathlib import Path
import statistics
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]

def load(lane):
    with (ROOT/'server-prep'/lane).open() as f:
        rows=list(csv.DictReader(f))
    results=[]
    for row in rows:
        r=json.loads((ROOT/'runs'/row['name']/'result.json').read_text())
        assert not r['diverged'] and math.isfinite(r['test_top1'])
        assert r['tag']=='r43' and r['epochs']==50 and r['val_every']==5
        for key in ['dataset','arm','head_init']:
            assert r[key]==row[key]
        for key in ['k','seed','batch']:
            assert r[key]==int(row[key])
        results.append(r)
    return results

def contrast(label, pairs):
    diffs=[]
    for a,b in pairs:
        for key in ['dataset','k','seed','subset_sha1','head_init_sha1','frozen_sha1','code_sha1','versions']:
            assert a[key]==b[key],(label,key,a[key],b[key])
        diffs.append(a['test_top1']-b['test_top1'])
    n=len(diffs); mean=statistics.mean(diffs);sd=statistics.stdev(diffs)
    hw=float(t.ppf(.965,n-1))*sd/math.sqrt(n)
    return dict(label=label,n=n,mean_difference_pp=mean,sd_difference_pp=sd,
                paired_t_93pct_interval_pp=[mean-hw,mean+hw],per_seed_difference_pp=diffs,
                exploratory=True,multiplicity_adjusted=False)

def main():
    c=load('lane-A-C-paired.csv'); b=load('lane-B-batch-paired.csv')
    output=[]
    for ds,k in [('aircraft',10),('flowers102',5)]:
        def select(seed,init):
            return next(r for r in c if (r['dataset'],r['k'],r['seed'],r['head_init'])==(ds,k,seed,init))
        output.append(contrast(f'{ds} k{k}: C imprint - C random',
                              [(select(s,'imprint'),select(s,'random')) for s in range(5)]))
    def select_batch(seed,batch):
        return next(r for r in b if r['seed']==seed and r['batch']==batch)
    output.append(contrast('flowers102 k5: LB b1 (lr 3e-4) - LB b8 (lr 8e-4)',
                           [(select_batch(s,1),select_batch(s,8)) for s in range(5)]))
    payload=dict(formal_results=len(c)+len(b),contrasts=output,
                 note='Final-epoch test accuracy. New server cohort only. Batch contrast compares the specified learning-rate recipes, not batch size alone.')
    path=ROOT/'provenance'/'paired-results.json'
    path.write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))

if __name__=='__main__':
    main()
