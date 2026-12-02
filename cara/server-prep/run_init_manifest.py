"""Explicit single-GPU launcher; original trainer and historical results stay untouched."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depth_common import run_name

def main():
    p = argparse.ArgumentParser()
    p.add_argument('manifest', type=Path)
    p.add_argument('--gpu', required=True, help='Physical GPU index or UUID; must be idle before each run')
    p.add_argument('--execute', action='store_true', help='Without this flag only print planned commands')
    args = p.parse_args()
    rows = list(csv.DictReader(args.manifest.open()))
    for r in rows:
        assert r['dataset'] == 'aircraft' and r['k'] == '5' and r['arm'] == 'LB'
        assert r['lite_init'] in ('pretrained','reinit')
        assert ('init-' + r['lite_init']) in r['tag']
        assert r['head_init'] in ('random', 'imprint')
        expected = run_name(r['dataset'], int(r['k']), r['arm'], int(r['batch']), float(r['lr']),
                            int(r['seed']), int(r['epochs']), int(r['val_every']), r['tag'], r['head_init'])
        assert r['name'] == expected, (r['name'], expected)
    for r in rows:
        cmd = [sys.executable, '-u', 'fewshot_init.py']
        for key in ['dataset','k','arm','batch','lr','seed','epochs','val_every','head_init','tag','lite_init']:
            cmd += ['--'+key, r[key]]
        print(' '.join(cmd), flush=True)
        if not args.execute:
            continue
        if (ROOT/'runs'/r['name']/'result.json').exists():
            previous=json.loads((ROOT/'runs'/r['name']/'result.json').read_text())
            assert previous['lite_init']==r['lite_init'] and not previous['diverged']
            print('SKIP completed',r['name'],flush=True)
            continue
        for attempt in range(60):
            query = subprocess.check_output(['nvidia-smi','-i',args.gpu,
                '--query-gpu=uuid,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
            uuid, name, free, util = [x.strip() for x in query.split(',')]
            if int(free)>=20000 and int(util)<=10:
                break
            print('Waiting for selected GPU to become idle:',query,flush=True)
            time.sleep(15)
        else:
            raise RuntimeError('Selected GPU remained busy for 15 minutes: '+query)
        logs = ROOT/'logs'; logs.mkdir(exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
        provenance = dict(command=cmd,gpu=query,manifest=str(args.manifest),
                          started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (logs/(r['name']+'.launch.json')).write_text(json.dumps(provenance,indent=2))
        with (logs/(r['name']+'.out.log')).open('w') as out, (logs/(r['name']+'.err.log')).open('w') as err:
            subprocess.run(cmd,cwd=ROOT,env=env,stdout=out,stderr=err,check=True)
        result = json.loads((ROOT/'runs'/r['name']/'result.json').read_text())
        assert result['name']==r['name'] and not result['diverged']
        print('DONE',r['name'],result['test_top1'],flush=True)

if __name__ == '__main__':
    main()
