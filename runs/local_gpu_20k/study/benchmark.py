from pathlib import Path
import sys,os,json,hashlib
out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root))
import local_features
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from tnk1.baselines.models import KNNTanimoto
from tnk1.baselines.features import morgan_count
from tnk1.evaluation.retrieval import training_similarity,summarize,panel_coverage
from tnk1.utils.common import verify_locked,sha256_file
from tnk1.context import Ctx
from scripts.run_stage4_uq import read_oof
from tnk1.zoo.deployment import load_scoring_stack
from tnk1.models.data import assay_index
from tnk1.uq.decomposition import decompose
from tnk1.uq.calibration import Calibrator
from scipy.stats import spearmanr
def save(name,thing):
    (out/name).write_text(json.dumps(thing,indent=2,allow_nan=False))
c=Ctx(str(root/'generation.yaml'),'v3','cpu')
d=read_oof(c,c.runs/'stage4_oof_predictions.csv').rename(columns={'mu':'DeepEnsemble'})
d['train_similarity']=training_similarity(d)
table=c.proc/'kinome_long_v3.parquet'
assert verify_locked(table)==c.sha
allrows=pd.read_parquet(table,columns=['inchikey_block1','smiles','standard_type','uniprot_id','censored','pact','scaffold'])
target=allrows[allrows.uniprot_id==c.tnk1]
assert set(target.inchikey_block1)==c.dev_keys|c.test_keys
assert len(d)==len(target[target.inchikey_block1.isin(c.dev_keys)&target.censored.eq(0)])
meta=dict(dataset=c.sha,splits=sha256_file(c.proc/'splits_v3.json'),rows=len(allrows),kinases=allrows.uniprot_id.nunique(),structures=allrows.inchikey_block1.nunique(),tnk1=len(target),neural_training_cap=20000)
save('freeze.json',meta)
allrows.groupby(['uniprot_id','standard_type','censored'],dropna=False).size().to_csv(out/'freeze_counts.csv')
save('panel.json',panel_coverage(d,allrows,c.cfg['offtarget_panel'],1.5))
def rf():
    return RandomForestRegressor(n_estimators=500,max_features=.3,random_state=42,n_jobs=3)
def preds(X,y,train,test):
    return {k:m.fit(X[train],y[train]).predict(X[test]) for k,m in [('rf_fp',rf()),('knn',KNNTanimoto())]}
X=morgan_count(d.smiles)
for f in c.splits['cv']:
    hold=d.fold.eq(f['outer'])
    train=d.key.isin(f['train'])
    assert (train==~hold).all()
    for model,p in preds(X,d.y.values,train,hold).items():d.loc[hold,model]=p
    sub=train&~d.key.isin(f['inner'][0]['val'])
    d.loc[hold,'rf_inner_excluded']=rf().fit(X[sub],d.y.values[sub]).predict(X[hold])
d.to_csv(out/'paired_oof.csv',index=False)
models=['DeepEnsemble','rf_fp','knn','rf_inner_excluded']
report=summarize(d,models)
save('retrieval.json',report)
loo=[]
for g in d.scaffold.unique():
    result=summarize(d[d.scaffold!=g],models)[1]
    loo.append([g,result['budget_used'],result['models']['rf_fp']['hits'],result['models']['DeepEnsemble']['hits']])
pd.DataFrame(loo,columns=['removed_scaffold','budget','rf_hits','neural_hits']).to_csv(out/'ranking_sensitivity.csv',index=False)
scores=[]
def metrics(task,frame,names):
    for group in ['pooled','IC50','KD']:
        a=frame if group=='pooled' else frame[frame.assay.str.upper()==group]
        if len(a)<2:continue
        for name in names:
            y=a.y.values; p=a[name].values
            scores.append(dict(task=task,endpoint=group,model=name,n=len(a),rmse=np.mean((p-y)**2)**.5,mae=np.abs(p-y).mean(),rho=spearmanr(y,p).statistic))
    pd.DataFrame(scores).to_csv(out/'metrics.csv',index=False)
metrics('TNK1_cv',d,models)
for f,part in d.groupby('fold'):metrics(f'TNK1_fold{f}',part,models)
rng=np.random.default_rng(42)
groups=d.groupby('scaffold')
sq=d.assign(r=(d.rf_fp-d.y)**2,n=(d.DeepEnsemble-d.y)**2,count=1).groupby('scaffold')[['r','n','count']].sum().values
a,b,n=sq[rng.integers(len(sq),size=(5000,len(sq)))].sum(1).T
save('rmse_sensitivity.json',dict(rf_minus_neural=np.quantile(np.sqrt(a/n)-np.sqrt(b/n),[.025,.5,.975]).tolist(),scope='scaffold bootstrap of fixed development predictions, no refitting'))
ens,cal,ad=load_scoring_stack(c)
te=c.tnk1_rows(c.test_keys,censored=False).copy().rename(columns={'standard_type':'assay','pact':'y'})
sm=list(te.smiles)
stats=decompose(*ens.predict_members(sm,[c.tnk1],assay_index(te.assay)))
te['DeepEnsemble']=stats['mu'][:,0]
sd=stats['sigma_tot'][:,0]
te['sigma']=sd
te['in_ad']=ad.in_domain(ens.latent(sm),morgan_count(sm))
for key,model in [('rf_fp',rf()),('knn',KNNTanimoto())]:
    te[key]=model.fit(X,d.y).predict(morgan_count(sm))
metrics('TNK1_historical_test',te,models[:3])
intervals=[]
for name,radius in [('raw90',1.644853627*sd),('temperature90',1.644853627*cal.sigma(sd)),('calibrated90',cal.interval(te.DeepEnsemble,sd)[1]-te.DeepEnsemble)]:
    te[name]=radius
    for label,mask in [('all',np.ones(len(te),bool)),('inside',te.in_ad),('outside',~te.in_ad),('IC50',te.assay.eq('IC50')),('Kd',te.assay.eq('Kd'))]:
        a=te[mask]
        if len(a):
            err=(a.y-a.DeepEnsemble).abs()
            intervals.append(dict(method=name,stratum=label,n=len(a),coverage=(err<=a[name]).mean(),width=2*a[name].mean(),mae=err.mean()))
pd.DataFrame(intervals).to_csv(out/'calibration.csv',index=False)
te.to_csv(out/'historical_test.csv',index=False)
print(meta,report[1]['models'])
# Secondary controls on the first three configured focus kinases, exact IC50 only.
for gene in ['SRC','ABL1','LCK']:
    uid=c.cfg['targets']['focus_kinases'][gene]
    a=allrows[(allrows.uniprot_id==uid)&allrows.censored.eq(0)&allrows.standard_type.eq('IC50')&~allrows.inchikey_block1.isin(c.test_keys)]
    a=a.drop_duplicates('inchikey_block1').sample(n=127,random_state=42).reset_index(drop=True).rename(columns={'pact':'y','standard_type':'assay'})
    X=morgan_count(a.smiles)
    for f,(tr,va) in enumerate(GroupKFold(5).split(X,groups=a.scaffold)):
        a.loc[va,'fold']=f
        for name,p in preds(X,a.y.values,tr,va).items():a.loc[va,name]=p
        a.loc[va,'fp_mlp']=MLPRegressor(hidden_layer_sizes=(64,),solver='lbfgs',alpha=1,random_state=42,max_iter=400).fit(X[tr],a.y.values[tr]).predict(X[va])
    a.to_csv(out/f'{gene}_oof.csv',index=False)
    metrics(gene,a,['knn','rf_fp','fp_mlp'])
    print(gene)
