from pathlib import Path
import os,sys,time,json,hashlib,ctypes,msvcrt
root=Path(__file__).resolve().parent
ie=root.parent
base=ie.parent
repo=base.parents[1]
os.chdir(repo)
sys.path[:0]=[str(repo),str(base),str(ie)]
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',TNK1_DESC_CACHE='512')
cfg=str(base/'retry_lr1e5/config.yaml')
def msg(*args):print(time.ctime(),*args,flush=True)
def save(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2))
    temp.replace(path)
def store(path,frame):
    tmp=path.with_suffix('.tmp')
    frame.to_parquet(tmp,index=False)
    tmp.replace(path)
def progress(folder,stage,n,total):
    save(folder/(stage+'_progress.json'),dict(time=time.ctime(),stage=stage,finished=n,total=total))
    msg(stage,n,total)
def context(seed):
    import torch
    torch.set_num_threads(3)
    from tnk1.context import Ctx
    from rl_min.artifacts import checked_agent,verify_configured_prior
    from tnk1.rl.scorer import Scorer
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    ctx=Ctx(cfg,'v3','cuda')
    assert not ctx.subsampled and len(ctx.df)==1103498
    v=ctx.proc/'rl_min/vocab.txt'
    verify_configured_prior(ctx.cfg)
    agent=ie/f'seed_{seed}/agent.pt'
    m=checked_agent(agent,v,ctx)
    assert m['seed']==seed and m['completed_steps']==1000 and m['dap_config']['lr']==1e-5
    assert ctx.cfg['al']['pool_size']==200000 and ctx.cfg['al']['exploit_min_sel']==1.5
    sc=Scorer.from_context(ctx)
    ctx.cfg['rl'].update({k:m['calibration'][k] for k in ('pot_c','sel_c')})
    msg('validated',seed,torch.cuda.get_device_name(),m['agent_sha256'])
    return ctx,sc,m,agent,v
def sample(seed,folder):
    import torch,pandas as pd
    from rl_min.model import SmilesRNN
    from rl_min.vocab import Vocabulary
    c,sc,m,agent,v=context(seed)
    meta=dict(hash=m['agent_sha256'],identity=m['scoring_identity'],sampling=m['dap_config'],sampling_seed=1,batch=512,goal=200000)
    info=folder/'identity.json'
    if info.exists():assert json.loads(info.read_text())==meta
    else:save(info,meta)
    del sc,c
    torch.manual_seed(1)
    vocab=Vocabulary.load(v)
    model=SmilesRNN.load(agent,'cuda')
    model.check_vocab(vocab)
    ck=folder/'generation.pt'
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        assert state['hash']==m['agent_sha256']
        torch.cuda.set_rng_state(state['cuda'])
        torch.set_rng_state(state['cpu'])
        draws=state['draws']
        uniq=dict.fromkeys(state['smiles'])
    else:draws=0;uniq={}
    with torch.no_grad():
        while len(uniq)<200000:
            start=len(uniq)
            for _ in range(128):
                seq,_=model.sample_with(vocab,512,max_len=m['dap_config']['max_len'],device='cuda',temperature=m['dap_config']['temperature'])
                strings=vocab.decode_generated(seq)
                draws+=len(strings)
                for s in strings:
                    s=(s or '').strip()
                    if s:uniq[s]=None
                    if len(uniq)==200000:break
                if len(uniq)==200000:break
            torch.save(dict(hash=m['agent_sha256'],draws=draws,smiles=list(uniq),cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state()),folder/'generation.tmp')
            (folder/'generation.tmp').replace(ck)
            progress(folder,'sample',len(uniq),200000)
            if draws>30000000 or start==len(uniq):raise RuntimeError('sampling stalled, checkpoint retained')
    assert len(uniq)==200000
    pd.Series(list(uniq),name='smiles').to_csv(folder/'draws.csv',index=False)
    save(folder/'sampling.json',dict(raw_draws=draws,unique_smiles=len(uniq),sample_seed=1))
def one(s):
    from scripts.run_stage8_cycle import _std_one
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return _std_one(s)
def standard(seed,folder):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    x=pd.read_csv(folder/'draws.csv',keep_default_na=False).smiles.tolist()
    assert len(set(x))==len(x)==200000
    chunks=folder/'standard_chunks'
    chunks.mkdir(exist_ok=True)
    parts=[]
    with ProcessPoolExecutor(max_workers=max(1,4-int(os.environ.get('QUEUE_TRY','1')))) as pool:
        for start in range(0,len(x),4096):
            path=chunks/f'{start}.parquet'
            if not path.exists():
                z=[v for v in pool.map(one,x[start:start+4096],chunksize=32) if v]
                store(path,pd.DataFrame(z,columns=['smiles','inchikey','inchikey_block1','scaffold']))
            parts.append(path)
            progress(folder,'standard',min(len(x),start+4096),len(x))
    d=pd.concat([pd.read_parquet(p) for p in parts],ignore_index=True)
    u=d.drop_duplicates('inchikey_block1')
    keys=pd.read_parquet(base/'processed/kinome_long_v3.parquet',columns=['inchikey_block1']).inchikey_block1
    g=u[~u.inchikey_block1.isin(keys)].reset_index(drop=True)
    assert len(g)>0 and g.inchikey_block1.is_unique and g.smiles.notna().all()
    store(folder/'unmeasured.parquet',g)
    save(folder/'standard.json',dict(standardized=len(d),unique_connectivity=len(u),unmeasured=len(g)))
def score(seed,folder):
    import numpy as np,pandas as pd,local_features as lf
    from tnk1.rl.reward import tpp_select
    from tnk1.utils.common import sha256_file
    c,sc,m,agent,v=context(seed)
    identity=json.loads((folder/'identity.json').read_text())
    assert m['scoring_identity']==identity['identity'] and m['agent_sha256']==identity['hash']
    del c
    path=folder/'unmeasured.parquet'
    digest=hashlib.sha256((sha256_file(path)+json.dumps(m['calibration'],sort_keys=True)).encode()).hexdigest()
    chunks=folder/('scores_'+digest[:16])
    chunks.mkdir(exist_ok=True)
    d=pd.read_parquet(path)
    lf.enable()
    try:
        parts=[]
        for start in range(0,len(d),512):
            p=chunks/f'{start}.parquet'
            frame=d.iloc[start:start+512].copy().reset_index(drop=True)
            if not p.exists():
                z=sc.score(frame.smiles.tolist(),advance=False)
                for k,v in z.items():frame[k]=v
                frame['in_domain']=(frame.d_lat<=sc.ad.d_thr_lat)&(frame.d_fp<=sc.ad.d_thr_fp)
                frame['lower'],frame['upper']=sc.cal.interval(frame.mu,np.hypot(frame.sigma_epi,frame.sigma_ale))
                gate,rep=tpp_select(frame,sc.cfg['tpp'])
                assert not rep['skipped'] and np.isfinite(frame[['mu','mu_sel','R']]).all().all()
                frame['profile']=gate&(frame.R>0)
                frame['activity_margin']=frame.scorable&(frame.mu>=6)&(frame.mu_sel>=1.5)
                store(p,frame)
            parts.append(p)
            progress(folder,'score',start+len(frame),len(d))
    finally:lf.pool.shutdown()
    g=pd.concat([pd.read_parquet(p) for p in parts],ignore_index=True)
    assert g.smiles.equals(d.smiles) or g.smiles.tolist()==d.smiles.tolist()
    store(folder/'scored.parquet',g)
    g.to_csv(folder/'scored.csv',index=False)
    save(folder/'score.json',dict(scored=len(g),profile=int(g.profile.sum()),absolute=int(g.activity_margin.sum()),margin=int((g.mu_sel>=1.5).sum()),best=float(g.loc[g.scorable,'mu_sel'].max())))
def launch(task):
    name,_,s=task.partition('_')
    seed=int(s or 0)
    folder=root/str(seed)
    folder.mkdir(exist_ok=True)
    if name in ('sample','standard','score'):return globals()[name](seed,folder)
    from remaining import execute
    execute(name,seed,folder)
if __name__=='__main__':
    with (root/'worker.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        launch(sys.argv[1])
