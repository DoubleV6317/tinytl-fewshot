"""Launch only C/imprinting and Flowers batch studies, on exactly two specified GPUs."""
import argparse
import csv
import datetime
import fcntl
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu-a', required=True)
    p.add_argument('--gpu-b', required=True)
    args = p.parse_args()
    assert args.gpu_a != args.gpu_b
    os.chdir(ROOT)
    (ROOT/'logs').mkdir(exist_ok=True)
    (ROOT/'provenance').mkdir(exist_ok=True)
    lock = (ROOT/'provenance'/'two-gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = ROOT/'provenance'/'two-gpu-status.json'
    status = dict(started_utc=stamp(), stage='waiting_for_preparation',
                  max_gpus=2, gpu_a=args.gpu_a, gpu_b=args.gpu_b,
                  excluded='Aircraft k10 LB/T3/T4 depth comparison is handled by classmate')
    def update(stage, **kw):
        status.update(stage=stage,updated_utc=stamp(),**kw)
        tmp = status_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(status,indent=2))
        tmp.replace(status_path)
        print(stamp(),stage,kw,flush=True)
    processes = []
    try:
        update('waiting_for_preparation')
        deadline = time.monotonic()+3*3600
        while not (ROOT/'provenance'/'PREPARATION_COMPLETE').exists():
            alive = subprocess.run(['tmux','has-session','-t','tinytl-test11-prep'],capture_output=True).returncode==0
            if not alive:
                raise RuntimeError('Preparation stopped before completion; inspect logs/preparation.log')
            if time.monotonic()>deadline:
                raise RuntimeError('Preparation exceeded 3 hours; stopped without launching GPUs')
            time.sleep(15)
        update('preparing_shared_cache_and_data')
        # No GPU use during cache and dataset initialization; avoids concurrent writes.
        os.environ['CUDA_VISIBLE_DEVICES']=''
        os.environ['OMP_NUM_THREADS']='4'
        os.environ['OPENBLAS_NUM_THREADS']='1'
        import torch
        torch.set_num_threads(4)
        from depth_common import build_net, set_trainable, quantize_frozen
        from fewshot_depth import data_roots
        for classes in (100,102):
            net = build_net(classes)
            set_trainable(net,'S16-21')
            count,new = quantize_frozen(net)
            print('Prepared quantization cache',classes,count,new,flush=True)
            del net
        for ds,k in [('aircraft',10),('flowers102',5)]:
            for seed in range(5):
                data_roots(ds,k,seed)
        rows = {}
        for lane in ('lane-A-C-paired.csv','lane-B-batch-paired.csv'):
            rows[lane]=list(csv.DictReader((ROOT/'server-prep'/lane).open()))
        assert len(rows['lane-A-C-paired.csv'])==20
        assert len(rows['lane-B-batch-paired.csv'])==10
        update('smoke_tests')
        runner = str(ROOT/'server-prep'/'run_manifest.py')
        gpus = [args.gpu_a,args.gpu_b]
        def launch(manifests, phase):
            children=[]
            for i,(manifest,gpu) in enumerate(zip(manifests,gpus)):
                log=(ROOT/'logs'/f'{phase}-lane-{i+1}.log').open('a')
                cmd=[sys.executable,'-u',runner,str(ROOT/'server-prep'/manifest),'--gpu',gpu,'--execute']
                child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy(),start_new_session=True)
                children.append((child,log))
                processes.append(child)
            return children
        def finish(children):
            while any(child.poll() is None for child,_ in children):
                for child,_ in children:
                    if child.poll() not in (None,0):
                        raise RuntimeError(f'Worker {child.pid} failed with status {child.returncode}; inspect lane logs')
                time.sleep(5)
            for child,log in children:
                log.close()
                if child.returncode:
                    raise RuntimeError(f'Worker {child.pid} failed with status {child.returncode}')
        finish(launch(['smoke-C-imprint.csv','smoke-flowers-b1.csv'],'smoke'))
        update('training', formal_runs=30, smoke_runs=2)
        finish(launch(['lane-A-C-paired.csv','lane-B-batch-paired.csv'],'training'))
        subprocess.run([sys.executable,'server-prep/analyze_new_runs.py'],check=True)
        update('complete')
    except BaseException as e:
        # Stop only our own workers if a lane fails; never touch other users' jobs.
        for proc in processes:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
        update('failed',error=str(e))
        raise

if __name__=='__main__':
    main()
