"""Fair rule (predicted Manipuri AND score >= threshold) on the strict folds and on the 188 dated phone photographs."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, pandas as pd, bvrb_lib as B
from scipy.special import logsumexp
from scipy.stats import binomtest
from sklearn.cluster import AgglomerativeClustering
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI; O=[i for i in range(8) if i!=n]; S=lambda r,s,m:sorted(B.load_cv(f'{L}{r}/results/strict/seed{s}','A',m),key=lambda d:int(d['fold']))
lp=lambda D,k:np.mean([np.log(np.clip(B.softmax(d[k+'_logits'],B.fit_temperature(d['val_logits'],d['val_y'])),1e-12,1)) for d in D],0); od=lambda l:logsumexp(l[:,O],axis=1)-l[:,n]
sim=pd.read_csv(H+'/similarity.csv' if os.path.exists(H+'/similarity.csv') else H+'/../results/similarity.csv').set_index('image_id'); K=('val','test','hn')
def systems(D3,S3):
    d=D3[0]; e=lambda q:logsumexp(d[q+'_logits'],axis=1); t=lambda q:d[q+'_logits'].argmax(1)!=n; o={'Energy, one model':{q:(t(q),e(q)) for q in K}}
    for nm,D in (('Global log-odds',[d]),('Three seeds log-odds',S3),('Three views log-odds',D3)):
        if D is not None: o[nm]={q:(np.ones(len(d[q+'_logits']),bool),od(lp(D,q))) for q in K}
    return o
def thr(v,gv,a): x=np.sort(np.where(v['val'][0],v['val'][1],-np.inf)[gv]); return x[int(np.floor(a*(len(x)+1)))-1]
g,s,t,a,b=S('bvrb-09a-strict',42,'convnext_small'),S('bvrb-09a-strict',42,'convnext_small+srcaug'),S('bvrb-09b-strict',42,'convnext_small+patch'),S('bvrb-09a-strict',7,'convnext_small'),S('bvrb-09b-strict',2024,'convnext_small')
rows=[]; keep={}
for f in range(5):
    d=g[f]; gv,gt=d['val_y']!=n,d['test_y']!=n; c=sim.votes.loc[d['hn_ids']].values<=1
    for nm,v in systems([g[f],s[f],t[f]],[g[f],a[f],b[f]]).items():
        o=dict(system=nm)
        for al in (.05,.1): tau=thr(v,gv,al); A={q:v[q][0]&(v[q][1]>=tau) for q in K}; p=int(round(100-100*al)); o.update({f'gen{p}':A['test'][gt].mean(),f'la{p}':A['hn'].mean(),f'conf{p}':A['hn'][c].mean()}); keep.setdefault((nm,p),[]).append(A['hn'])
        rows.append(o)
T=pd.DataFrame(rows).groupby('system',sort=False).agg(['mean','std']); T.columns=['_'.join(x) for x in T.columns]; T.to_csv(H+'/fair_strict.csv'); print((100*T).round(1).to_string())
Z=np.load(L+'bvrb-08-hybrid-gate/results/dinov2_features.npz',allow_pickle=True); F=dict(zip(Z['ids'],Z['X'])); cl=AgglomerativeClustering(None,metric='cosine',linkage='average',distance_threshold=.35).fit_predict(np.stack([F[i] for i in g[0]['hn_ids']])); me=[np.where(cl==u)[0] for u in np.unique(cl)]; R=np.random.default_rng(8)
x=np.mean(keep[('Energy, one model',95)],0)-np.mean(keep[('Three views log-odds',95)],0); q=[x[np.concatenate([me[j] for j in R.integers(0,len(me),len(me))])].mean() for _ in range(5000)]; print('strict: Energy minus three views %.1f [%.1f, %.1f]'%(100*x.mean(),*(100*np.percentile(q,[2.5,97.5]))))
meta=B.load_metadata(B.CFG(data_root=H+'/../data/BVRB-Manipuri-v2')).set_index('image_id'); P=lambda p:np.load(L+p,allow_pickle=True); G=P('bvrb-07-session-disjoint/results/session_disjoint/lolo_all_own_photos.npz'); V=[G,P('bvrb-09a-strict/results/session_disjoint/lolo_all_own_photos_srcaug.npz'),P('bvrb-09b-strict/results/session_disjoint/lolo_all_own_photos_patch.npz')]
q=(meta.loc[G['test_ids'],'capture_date'].astype(str).str.match('2026-')).values; y=G['test_y']; N=L+'bvrb-12-features-control/results/newplace_seeds/seed%d.npz'; C=[G,np.load(N%7,allow_pickle=True),np.load(N%2024,allow_pickle=True)] if os.path.exists(N%2024) else None; gg=q&(y!=n); ok={}
for nm,v in systems(V,C).items():
    tau=thr(v,G['val_y']!=n,.05); print('new places',nm,'genuine pass %.1f look-alikes %.1f'%(100*(v['test'][0]&(v['test'][1]>=tau))[gg].mean(),100*(v['hn'][0]&(v['hn'][1]>=tau)).mean()))
for nm,D in (('one model',[G]),('three seeds',C),('three views',V)):
    if D is not None: ok[nm]=(lp(D,'test').argmax(1)==y)[q]; print('new places accuracy',nm,ok[nm].sum(),q.sum(),'%.1f'%(100*ok[nm].mean()))
if C:
    u,w=int((ok['three seeds']&~ok['three views']).sum()),int((~ok['three seeds']&ok['three views']).sum()); print('three seeds vs three views McNemar',u,w,binomtest(min(u,w),u+w).pvalue); print('single seeds',[int((d['test_logits'].argmax(1)==y)[q].sum()) for d in C])
