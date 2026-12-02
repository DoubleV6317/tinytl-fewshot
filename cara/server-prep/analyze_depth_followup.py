"""Validate the new paired cohort and report depth contrasts without pooling older cohorts."""
import csv
import json
import math
from pathlib import Path
import statistics
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]

def main():
    rows=list(csv.DictReader((ROOT/'server-prep/01-aircraft-k10.csv').open()))
    results={}
    for row in rows:
        r=json.loads((ROOT/'runs'/row['name']/'result.json').read_text())
        assert not r['diverged'] and math.isfinite(r['test_top1'])
        for key in ['dataset','arm','head_init','tag','name']:assert r[key]==row[key]
        for key in ['k','batch','seed','epochs','val_every']:assert r[key]==int(row[key])
        assert r['steps']==6250 and r['n_train_images']==1000 and r['lr']==4e-4
        results[(r['seed'],r['arm'])]=r
    assert len(results)==15
    for seed in range(5,10):
        a=results[(seed,'LB')]
        for arm in ['T3','T4']:
            b=results[(seed,arm)]
            for key in ['subset_sha1','head_init_sha1','code_sha1','versions']:
                assert a[key]==b[key],(seed,arm,key)
    output=[]
    for a,b in [('T3','LB'),('T3','T4'),('T4','LB')]:
        d=[results[(s,a)]['test_top1']-results[(s,b)]['test_top1'] for s in range(5,10)]
        m=statistics.mean(d);sd=statistics.stdev(d);h=float(t.ppf(.965,4))*sd/math.sqrt(5)
        item=dict(comparison=f'{a} - {b}',n=5,mean_difference_pp=m,
                  paired_t_93pct_interval_pp=[m-h,m+h],per_seed_difference_pp=d,
                  exploratory=True,multiplicity_adjusted=False)
        if b=='LB':
            item['loss_less_than_2pp_supported']=(m-h)>-2
            item['loss_greater_than_2pp_supported']=(m+h)<-2
        else:item['positive_gain_supported']=(m-h)>0
        output.append(item)
    arms={a:dict(test_top1_mean=statistics.mean(results[(s,a)]['test_top1'] for s in range(5,10)),
                 test_top1_sd=statistics.stdev(results[(s,a)]['test_top1'] for s in range(5,10)),
                 mean_train_minutes=statistics.mean(results[(s,a)]['train_seconds']/60 for s in range(5,10)))
          for a in ['LB','T3','T4']}
    payload=dict(formal_runs=15,seeds=list(range(5,10)),pairing_checks='passed',arms=arms,
                 contrasts=output,note='New r43 cohort only. Do not automatically pool old software/hardware cohorts. No automatic additional seeds.')
    (ROOT/'provenance/depth-study-results.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))

if __name__=='__main__':main()
