"""Prepare, smoke-check, and launch the 20-run initialization factorial on two GPUs."""
import argparse,csv,datetime,fcntl,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu-a',required=True);p.add_argument('--gpu-b',required=True);args=p.parse_args()
    os.chdir(ROOT);locks=[];workers=[]
    for name in ['two-gpu.lock','init-study.lock']:
        f=(ROOT/'provenance'/name).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    gpus=[subprocess.check_output(['nvidia-smi','-i',g,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip() for g in [args.gpu_a,args.gpu_b]]
    assert len(set(gpus))==2
    status=dict(started_utc=utc(),formal_runs=20,smoke_runs=2,max_gpus=2,gpus=gpus)
    path=ROOT/'provenance/init-study-status.json'
    def update(stage,**kw):
        status.update(stage=stage,updated_utc=utc(),**kw);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=2));tmp.replace(path)
        print(utc(),stage,kw,flush=True)
    try:
        update('preflight')
        rows=list(csv.DictReader((ROOT/'server-prep/init-study.csv').open()))
        assert len(rows)==20
        assert {(int(r['seed']),r['lite_init'],int(r['batch'])) for r in rows}=={(s,m,b) for s in range(5) for m in ['pretrained','reinit'] for b in [1,8]}
        for r in rows:
            assert (r['dataset'],r['k'],r['arm'],r['epochs'],r['val_every'],r['head_init'])==('aircraft','5','LB','50','5','random')
            assert float(r['lr'])==3e-4
        design=dict(recorded_before_launch_utc=utc(),dataset='aircraft',k=5,arm='LB',seeds=list(range(5)),
            lite_init=['pretrained','reinit'],batch=[1,8],lr=3e-4,epochs=50,head_init='random',
            primary='(reinit b1-b8) - (pretrained b1-b8) paired test-accuracy difference',
            note='Exploratory fixed-epoch 2x2; 93% paired t intervals, no multiplicity correction, no automatic extra seeds. Batch changes step count. Only lite residual modules are reset using the official initializer and zero final normalization scale.',
            seed_assignment={'gpu_a':[0,2,4],'gpu_b':[1,3]},
            source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['fewshot_init.py','init_common.py','depth_common.py','server-prep/init-study.csv']})
        design_path=ROOT/'provenance/init-study-design.json'
        if design_path.exists():assert json.loads(design_path.read_text())['source_sha256']==design['source_sha256']
        else:design_path.write_text(json.dumps(design,indent=2))
        os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='1'
        import torch,torchvision,sklearn
        assert torch.__version__=='2.5.1+cu124' and torchvision.__version__=='0.20.1+cu124' and sklearn.__version__=='1.5.2'
        torch.set_num_threads(4)
        from depth_common import build_net,set_trainable,quantize_frozen,sha1_tensors
        from init_common import initialize_lite,backbone_sha1
        from fewshot_init import data_roots
        update('validating_initializer_and_data')
        checks={}
        for mode in ['pretrained','reinit']:
            torch.manual_seed(0);net=build_net(100);record=initialize_lite(net,mode,0)
            set_trainable(net,'LB');count,new=quantize_frozen(net)
            checks[mode]=dict(record=record,head=sha1_tensors(net.classifier.parameters()),backbone_frozen=backbone_sha1(net,True))
            print('CPU initialization check',mode,count,new,record,flush=True);del net
        assert checks['pretrained']['head']==checks['reinit']['head']
        assert checks['pretrained']['backbone_frozen']==checks['reinit']['backbone_frozen']
        assert checks['pretrained']['record']['lite_init_sha1']!=checks['reinit']['record']['lite_init_sha1']
        (ROOT/'provenance/init-study-cpu-checks.json').write_text(json.dumps(checks,indent=2))
        for seed in range(5):data_roots('aircraft',5,seed)
        def run_pair(manifests,phase):
            children=[]
            for i,(manifest,gpu) in enumerate(zip(manifests,gpus)):
                log=(ROOT/'logs'/f'init-study-{phase}-lane-{i+1}.log').open('a')
                child=subprocess.Popen([sys.executable,'-u','server-prep/run_init_manifest.py','server-prep/'+manifest,'--gpu',gpu,'--execute'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                children.append((child,log));workers.append(child)
            while any(c.poll() is None for c,_ in children):
                for c,_ in children:
                    if c.poll() not in (None,0):raise RuntimeError(f'Worker {c.pid} failed: {c.returncode}')
                if phase=='formal':
                    done=sum((ROOT/'runs'/r['name']/'result.json').exists() for r in rows)
                    if status.get('completed')!=done:update('training',completed=done,remaining=20-done)
                time.sleep(10)
            for c,log in children:
                log.close()
                if c.returncode:raise RuntimeError(f'Worker failed: {c.returncode}')
        update('smoke_tests')
        run_pair(['init-smoke-A.csv','init-smoke-B.csv'],'smoke')
        update('training',completed=0,remaining=20)
        run_pair(['init-lane-A.csv','init-lane-B.csv'],'formal')
        subprocess.run([sys.executable,'server-prep/analyze_init_study.py'],check=True)
        update('complete',completed=20,remaining=0)
    except BaseException as e:
        for c in workers:
            if c.poll() is None:os.killpg(c.pid,signal.SIGTERM)
        update('failed',error=str(e));raise
if __name__=='__main__':main()
