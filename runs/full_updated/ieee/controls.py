"""Run matched screens on a fixed bundle. Do not sample rejected agents."""
import sys,time,json,os
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parent
sys.path[:0]=[str(base.parents[1]),str(base)]
os.chdir(base.parents[1])
import local_features as lf
def standard(x):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    from scripts.run_stage8_cycle import _std_one
    return _std_one(x)
def run():
    import torch,numpy as np,pandas as pd
    from rdkit import RDLogger
    from rl_min.artifacts import checked_agent,verify_configured_prior
    from rl_min.model import SmilesRNN
    from rl_min.vocab import Vocabulary
    from tnk1.context import Ctx
    from tnk1.rl.scorer import Scorer
    from tnk1.rl.reward import tpp_select
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(3)
    ctx=Ctx(str(base/'retry_lr1e5/config.yaml'),'v3','cuda')
    verify_configured_prior(ctx.cfg)
    folder=ctx.proc/'rl_min'
    vocab=Vocabulary.load(folder/'vocab.txt')
    seeds=[42,101,202]
    agents={}
    logs=[]
    for s in seeds:
        path=(ctx.runs/'rl_min' if s==42 else here/f'seed_{s}')/'agent.pt'
        m=json.loads(path.with_name('meta.json').read_text())
        assert m['seed']==s and m['dap_config']['lr']==1e-5 and m['dap_config']['sigma']==120
        logs.append(dict(seed=s,status=m['status'],updates=m['completed_steps'],reward=m['agent_evaluation']['score_mean'],**m['degeneracy']['tail']))
        if m['status']=='complete':
            checked_agent(path,folder/'vocab.txt',ctx)
            agents[s]=path
    pd.DataFrame(logs).to_csv(here/'replications.csv',index=False)
    centers=json.loads(agents[42].with_name('meta.json').read_text())['calibration']
    ctx.cfg['rl'].update({k:centers[k] for k in ('pot_c','sel_c')})
    measured=set(ctx.df.inchikey_block1)
    sc=Scorer.from_context(ctx)
    del ctx
    prior=SmilesRNN.load(folder/'prior.pt','cuda').eval()
    library=pd.read_parquet('data/features/unique_molecules_788k.parquet',columns=['canonical_smiles'])
    @torch.no_grad()
    def draw(m,seed):
        torch.manual_seed(seed)
        samples=[]
        for _ in range(4):
            seq,_=m.sample_with(vocab,512,128,'cuda',1.)
            samples.extend(vocab.decode_generated(seq))
        return samples
    lf.enable()
    results=[]
    try:
        for s in seeds:
            seed=23000+s
            arms={'prior':draw(prior,seed),'library':library.canonical_smiles.sample(2048,random_state=seed).tolist()}
            if s in agents:arms['agent']=draw(SmilesRNN.load(agents[s],'cuda').eval(),seed)
            for name,x in arms.items():
                print(time.ctime(),s,name,flush=True)
                assert len(x)==2048
                path=here/f'control_{s}_{name}.parquet'
                if not path.exists():
                    d=pd.DataFrame([v for v in lf.pool.map(standard,x,chunksize=16) if v]).drop_duplicates('inchikey_block1').reset_index(drop=True)
                    d['measured']=d.inchikey_block1.isin(measured)
                    scores=sc.score(d.smiles.tolist(),advance=False)
                    for k,v in scores.items():d[k]=v
                    d['domain']=(d.d_lat<=sc.ad.d_thr_lat)&(d.d_fp<=sc.ad.d_thr_fp)
                    d['profile']=tpp_select(d,sc.cfg['tpp'])[0]&(d.R>0)
                    d.to_parquet(path,index=False)
                d=pd.read_parquet(path)
                a=d[~d.measured]
                g=a[a.profile]
                results.append(dict(seed=s,arm=name,draws=len(x),distinct=len(d),reward_per_draw=d.R.sum()/len(x),scaffolds=d.scaffold.nunique(),unmeasured=len(a),profile=len(g),supported=int(g.domain.sum()),positive_supported=int((g.domain&(g.mu_sel>0)).sum()),strict=int((g.domain&(g.mu>=6)&(g.mu_sel>=1.5)).sum())))
                pd.DataFrame(results).to_csv(here/'controls.csv',index=False)
    finally:lf.pool.shutdown()
    print('finished',time.ctime())
if __name__=='__main__':run()
