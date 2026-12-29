"""Full-budget replications. Preserve every run, including guard failures."""
from pathlib import Path
import sys,os,subprocess,json,time
here=Path(__file__).resolve().parent
base=here.parent
os.chdir(base.parents[1])
sys.path[:0]=[str(base.parents[1]),str(base)]
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',TNK1_DESC_CACHE='512')
def train(seed):
    import local_features as lf
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    import torch
    torch.set_num_threads(3)
    print(time.ctime(),seed,torch.cuda.get_device_name(0),flush=True)
    from rl_min.run_rl import main
    prior=base/'processed/rl_min'
    lf.enable()
    try:
        return main(['--version','v3','--config',str(base/'retry_lr1e5/config.yaml'),'--device','cuda','--prior',str(prior/'prior.pt'),'--vocab',str(prior/'vocab.txt'),'--scorer','pipeline','--out',str(here/f'seed_{seed}'),'--algo','dap','--seed',str(seed)])
    finally:lf.pool.shutdown()
if __name__=='__main__':
    if len(sys.argv)>1:sys.exit(train(int(sys.argv[1])))
    for seed in (101,202):
        path=here/f'seed_{seed}/meta.json'
        if not path.exists():
            print(time.ctime(),'starting',seed,flush=True)
            with (here/f'seed_{seed}.log').open('a') as f:
                rc=subprocess.call([sys.executable,'-u',__file__,str(seed)],stdout=f,stderr=subprocess.STDOUT)
            if not path.exists():raise RuntimeError((seed,rc))
        meta=json.loads(path.read_text())
        print(time.ctime(),seed,meta['status'],meta['completed_steps'],flush=True)
    if (here/'controls.py').exists():
        subprocess.run([sys.executable,'-u',str(here/'controls.py')],check=True)
