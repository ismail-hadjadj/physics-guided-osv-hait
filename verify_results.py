from pathlib import Path
import re,itertools,hashlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parent
E=R/'evidence'
for row in pd.read_csv(E/'score_provenance.csv').itertuples():
 assert hashlib.sha256((R/row.file).read_bytes()).hexdigest()==row.release_sha256,row.file
rows=[]; vals=[]
for p in sorted(E.rglob('*.npz')):
 with np.load(p,allow_pickle=False) as a:
  assert set(a.files)=={'distance','label','pair_type'}
  d,y,t=a['distance'],a['label'],a['pair_type']
  assert np.isfinite(d).all() and np.array_equal(y==1,t=='positive')
  th=np.linspace(max(0,d.min()-.05),d.max()+.05,4096)
  frr=1-np.searchsorted(np.sort(d[y==1]),th,side='left')/sum(y==1)
  r={}
  for k,mask in [('skilled',np.isin(t,['skilled','skilled_forgery'])),('random',np.isin(t,['random','random_negative'])),('combined',y==0)]:
   far=np.searchsorted(np.sort(d[mask]),th,side='left')/sum(mask)
   diff=far-frr; ix=np.where(np.diff(np.sign(diff)))[0]; i=ix[0] if len(ix) else np.argmin(abs(diff)); w=diff[i]/(diff[i]-diff[i+1]) if len(ix) else 0
   r[k+'_eer']=(far[i]+frr[i]+w*((far[i+1]+frr[i+1])-(far[i]+frr[i])))/2 if len(ix) else (far[i]+frr[i])/2
   r[k+'_auc_rank']=roc_auc_score(y[mask|(y==1)],-d[mask|(y==1)])
  for target in [.01,.05]:
   ix=np.where(np.isclose(frr,target,atol=1e-9))[0]; i=np.where(frr>=target)[0][-1]; r['far_at_frr'+str(int(target*100))]=far[ix].mean() if len(ix) else far[i]+(frr[i]-target)/(frr[i]-frr[i+1])*(far[i+1]-far[i])
  if 'final_test' in p.parts:
   sub,fold=re.fullmatch(r'(.+)_((?:fold|seed)_\d+)_raw_scores',p.stem).groups(); rows.append(dict(protocol=p.parent.name,subgroup=sub,fold_or_seed=fold,n_pairs=len(d),**r))
  else: vals.append(dict(variant_id=p.parent.parent.name,fold=int(p.parent.name.split('_')[-1]),**{k:r[k+'_auc_rank'] for k in ['skilled','random','combined']}))
a=pd.DataFrame(rows); v=pd.DataFrame(vals)
def compare(a,b,keys,cols,tol=1e-10):
 m=a.merge(b,on=keys,validate='one_to_one',suffixes=('','_ref')); assert len(m)==len(a)==len(b)
 for k in cols: np.testing.assert_allclose(m[k],m[k+'_ref'],atol=tol,rtol=0,err_msg=k)
compare(a,pd.read_csv(E/'R3_2_Per_Run.csv'),['protocol','subgroup','fold_or_seed'],[c for c in a if c not in ['protocol','subgroup','fold_or_seed']]); compare(v,pd.read_csv(E/'R4_Validation_Independent_Per_Run.csv'),['variant_id','fold'],['skilled','random','combined'])
b=a[a.protocol=='ABLATION'].pivot(index='fold_or_seed',columns='subgroup',values='skilled_eer'); names=sorted(b.columns); out=[]
for family in ['ADJ','OFAT']:
 rr=[]
 for i in range(1,7):
  x=np.round((b[names[i]]-b[names[i-1 if family=='ADJ' else 0]]).to_numpy(),12); z=x*100; sd=z.std(ddof=1); se=sd/np.sqrt(5); t=z.mean()/se if se else 0; p=2*stats.t.sf(abs(t),4) if se else 1
  nz=x[x!=0]; ranks=stats.rankdata(abs(nz)); obs=abs(np.dot(np.sign(nz),ranks)); perm=np.mean([abs(np.dot(s,ranks))>=obs-1e-12 for s in itertools.product([-1,1],repeat=len(nz))]); rr.append(dict(id=f'{family}-{i:02}',delta=z.mean(),low=z.mean()-stats.t.ppf(.975,4)*se,high=z.mean()+stats.t.ppf(.975,4)*se,t=t,p=p,wilcoxon_permutation_p=perm,dz=z.mean()/sd if sd else 0))
 ps=np.array([r['p'] for r in rr]); o=np.argsort(ps); adj=np.empty(6); adj[o]=np.minimum(1,np.maximum.accumulate(ps[o]*np.arange(6,0,-1)))
 for r,h in zip(rr,adj):r['holm']=h
 out+=rr
s=pd.DataFrame(out); compare(s,pd.read_csv(E/'R4_S2.csv'),['id'],[c for c in s if c!='id'],1e-8)
print(f'PASS: {len(a)} test arrays ({a.n_pairs.sum()} records), {len(v)} validation arrays, {len(s)} contrasts; reference values match.')
