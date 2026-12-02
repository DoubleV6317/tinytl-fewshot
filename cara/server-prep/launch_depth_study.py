"""Run the 15 Aircraft k10 depth follow-ups on at most two GPUs; no GitHub use."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu-a',required=True)
    p.add_argument('--gpu-b',required=True)
    args=p.parse_args()
    os.chdir(ROOT)
    locks=[]
    for name in ['two-gpu.lock','depth-study.lock']:
        f=(ROOT/'provenance'/name).open('a')
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.append(f)
    gpus=[]
    for gpu in [args.gpu_a,args.gpu_b]:
        gpus.append(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip())
    assert len(set(gpus))==2,'Two distinct physical GPUs are required'
    status=dict(started_utc=utc(),max_gpus=2,gpus=gpus,formal_runs=15,seeds=list(range(5,10)))
    path=ROOT/'provenance/depth-study-status.json'
    workers=[]
    def update(stage,**kw):
        status.update(stage=stage,updated_utc=utc(),**kw)
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=2));tmp.replace(path)
        print(utc(),stage,kw,flush=True)
    try:
        update('preflight')
        assert (ROOT/'provenance/PREPARATION_COMPLETE').exists()
        master=ROOT/'server-prep/01-aircraft-k10.csv'
        rows=list(csv.DictReader(master.open()))
        assert len(rows)==15
        assert {(int(r['seed']),r['arm']) for r in rows}=={(s,a) for s in range(5,10) for a in ['LB','T3','T4']}
        for r in rows:
            assert (r['dataset'],r['k'],r['batch'],r['epochs'],r['val_every'],r['head_init'],r['tag'])==('aircraft','10','8','50','5','random','r43')
            assert float(r['lr'])==4e-4
        existing=[]
        for r in rows:
            f=ROOT/'runs'/r['name']/'result.json'
            if not f.exists():continue
            result=json.loads(f.read_text())
            assert not result['diverged']
            for key in ['name','dataset','arm','head_init','tag']:
                assert result[key]==r[key],(key,r['name'])
            for key in ['k','batch','seed','epochs','val_every']:
                assert result[key]==int(r[key]),(key,r['name'])
            assert result['lr']==float(r['lr'])
            assert result['versions']['torch']=='2.5.1+cu124'
            existing.append(r['name'])
        design=dict(recorded_before_launch_utc=utc(),dataset='aircraft',k=10,
                    arms=['LB','T3','T4'],seeds=list(range(5,10)),batch=8,lr=4e-4,
                    epochs=50,val_every=5,head_init='random',evaluation='final epoch',
                    primary='T3 - LB test top1 (pp), noninferiority margin -2 pp',
                    secondary='T3 - T4 test top1 (pp)',
                    statistical_plan='Report paired two-sided 93% t intervals over five new seeds; exploratory follow-up; no multiplicity correction; no automatic extra seeds.',
                    cohort='New r43 seeds 5-9 only; older seed results remain separate.',
                    gpu_assignment='All three arms for each seed stay on one GPU; GPU A seeds 5/7/9, GPU B seeds 6/8.',
                    master_sha256=hashlib.sha256(master.read_bytes()).hexdigest(),
                    existing_completed=existing)
        design_path=ROOT/'provenance/depth-study-design.json'
        if not design_path.exists():design_path.write_text(json.dumps(design,indent=2))
        update('preparing_shared_cache_and_data',existing_completed=len(existing),remaining=15-len(existing))
        os.environ['CUDA_VISIBLE_DEVICES']=''
        os.environ['OMP_NUM_THREADS']='4'
        os.environ['OPENBLAS_NUM_THREADS']='1'
        import torch
        import torchvision
        import sklearn
        assert torch.__version__=='2.5.1+cu124'
        assert torchvision.__version__=='0.20.1+cu124'
        assert sklearn.__version__=='1.5.2'
        torch.set_num_threads(4)
        from depth_common import build_net,set_trainable,quantize_frozen
        from fewshot_depth import data_roots
        for arm in ['LB','T3','T4']:
            net=build_net(100)
            set_trainable(net,arm)
            count,new=quantize_frozen(net)
            print('Cache ready',arm,count,new,flush=True)
            del net
        for seed in range(5,10):data_roots('aircraft',10,seed)
        update('training')
        lanes=['depth-lane-A.csv','depth-lane-B.csv']
        expected=[{5,7,9},{6,8}]
        for i,(lane,gpu) in enumerate(zip(lanes,gpus)):
            data=list(csv.DictReader((ROOT/'server-prep'/lane).open()))
            assert {int(r['seed']) for r in data}==expected[i]
            assert {r['name'] for r in data}=={r['name'] for r in rows if int(r['seed']) in expected[i]}
            log=(ROOT/'logs'/f'depth-study-lane-{i+1}.log').open('a')
            cmd=[sys.executable,'-u','server-prep/run_manifest.py','server-prep/'+lane,'--gpu',gpu,'--execute']
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            workers.append((child,log))
        while any(c.poll() is None for c,_ in workers):
            for c,_ in workers:
                if c.poll() not in (None,0):raise RuntimeError(f'Worker {c.pid} failed: {c.returncode}')
            completed=sum((ROOT/'runs'/r['name']/'result.json').exists() for r in rows)
            if status.get('completed')!=completed:update('training',completed=completed,remaining=15-completed)
            time.sleep(10)
        for c,log in workers:
            log.close()
            if c.returncode:raise RuntimeError(f'Worker failed: {c.returncode}')
        subprocess.run([sys.executable,'server-prep/analyze_depth_followup.py'],check=True)
        update('complete',completed=15,remaining=0)
    except BaseException as e:
        for c,_ in workers:
            if c.poll() is None:os.killpg(c.pid,signal.SIGTERM)
        update('failed',error=str(e))
        raise

if __name__=='__main__':main()
