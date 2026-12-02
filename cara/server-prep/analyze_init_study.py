"""Paired 2x2 initialization-by-batch contrasts for the new common-LR cohort."""
import csv,json,math,statistics
from pathlib import Path
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
def main():
    rows=list(csv.DictReader((ROOT/'server-prep/init-study.csv').open()));results={}
    for row in rows:
        r=json.loads((ROOT/'runs'/row['name']/'result.json').read_text())
        assert not r['diverged'] and math.isfinite(r['test_top1'])
        assert (r['dataset'],r['k'],r['arm'],r['lr'],r['epochs'],r['head_init'])==('aircraft',5,'LB',3e-4,50,'random')
        assert r['lite_init']==row['lite_init'] and r['n_train_images']==500
        assert r['steps']==(25000 if r['batch']==1 else 3150)
        results[(r['seed'],r['lite_init'],r['batch'])]=r
    assert len(results)==20
    for seed in range(5):
        baseline=results[(seed,'pretrained',8)]
        for mode in ['pretrained','reinit']:
            for batch in [1,8]:
                r=results[(seed,mode,batch)]
                for key in ['subset_sha1','head_init_sha1','backbone_frozen_sha1','code_sha1','versions']:
                    assert r[key]==baseline[key],(seed,mode,batch,key)
                assert r['lite_init_record']['backbone_init_sha1']==baseline['lite_init_record']['backbone_init_sha1']
            assert results[(seed,mode,1)]['lite_init_record']['lite_init_sha1']==results[(seed,mode,8)]['lite_init_record']['lite_init_sha1']
        assert results[(seed,'reinit',1)]['lite_init_record']['lite_init_sha1']!=baseline['lite_init_record']['lite_init_sha1']
    def summarize(label,d):
        m=statistics.mean(d);sd=statistics.stdev(d);h=float(t.ppf(.965,4))*sd/math.sqrt(5)
        return dict(comparison=label,n=5,mean_difference_pp=m,paired_t_93pct_interval_pp=[m-h,m+h],per_seed_difference_pp=d,exploratory=True,multiplicity_adjusted=False)
    def acc(s,mode,b):return results[(s,mode,b)]['test_top1']
    contrasts=[]
    for mode in ['pretrained','reinit']:
        contrasts.append(summarize(f'{mode}: b1 - b8',[acc(s,mode,1)-acc(s,mode,8) for s in range(5)]))
    contrasts.append(summarize('interaction: (reinit b1 - b8) - (pretrained b1 - b8)',
        [(acc(s,'reinit',1)-acc(s,'reinit',8))-(acc(s,'pretrained',1)-acc(s,'pretrained',8)) for s in range(5)]))
    for batch in [1,8]:
        contrasts.append(summarize(f'b{batch}: reinit - pretrained',[acc(s,'reinit',batch)-acc(s,'pretrained',batch) for s in range(5)]))
    groups={f'{mode}-b{batch}':dict(test_top1_mean=statistics.mean(acc(s,mode,batch) for s in range(5)),
        test_top1_sd=statistics.stdev(acc(s,mode,batch) for s in range(5)),
        mean_train_minutes=statistics.mean(results[(s,mode,batch)]['train_seconds']/60 for s in range(5)))
        for mode in ['pretrained','reinit'] for batch in [1,8]}
    payload=dict(formal_runs=20,pairing_checks='passed',groups=groups,contrasts=contrasts,
        note='Same LR 3e-4 and 50 epochs in all four groups. Batch changes optimizer-step count; the interaction describes this fixed-epoch protocol. No pooling with previous different-LR cohorts.')
    (ROOT/'provenance/init-study-results.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))
if __name__=='__main__':main()
