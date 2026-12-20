"""Fair rule for every score: accept only if the predicted class is Manipuri AND the score passes a threshold set so that the combined rule keeps the
target share of genuine validation images. Reported on all 85 look-alikes and on the 68 confirmed in the blind check."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, pandas as pd, bvrb_lib as B
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI; O=[i for i in range(8) if i!=n]; ld=lambda p,m:sorted(B.load_cv(L+p,'A',m),key=lambda d:int(d['fold']))
cfg=B.CFG(data_root=H+'/../data/BVRB-Manipuri-v2'); df=B.load_metadata(cfg); sim=pd.read_csv(H+'/similarity.csv' if os.path.exists(H+'/similarity.csv') else H+'/../results/similarity.csv').set_index('image_id'); Z=np.load(L+'bvrb-08-hybrid-gate/results/dinov2_features.npz',allow_pickle=True); FX=dict(zip(Z['ids'],Z['X']))
g=ld('bvrb-02a-results/results','convnext_small'); s=ld('bvrb-05-textile/results','convnext_small+srcaug'); t=ld('bvrb-05-textile/results','convnext_small+patch'); s7=ld('bvrb-01d-seeds/results/seed7','convnext_small'); s24=ld('bvrb-01d-seeds/results/seed2024','convnext_small'); bi=ld('bvrb-10-binary/results/binary','convnext_small')
lp=lambda D,k:np.mean([np.log(np.clip(B.softmax(d[k+'_logits'],B.fit_temperature(d['val_logits'],d['val_y'])),1e-12,1)) for d in D],0); od=lambda l:logsumexp(l[:,O],axis=1)-l[:,n]
FT=L+'bvrb-12-features-control/results/finetuned_features/fold%d.npz'
def knn(x,X): x=x/np.linalg.norm(x,axis=1,keepdims=True); X=X/np.linalg.norm(X,axis=1,keepdims=True); return -np.sort(1-x@X.T,axis=1)[:,:10].mean(1)
def maha(x,X,y):
    mu={c:X[y==c].mean(0) for c in np.unique(y)}; P=LedoitWolf().fit(np.concatenate([X[y==c]-mu[c] for c in mu])).precision_; return -np.min([np.einsum('ij,jk,ik->i',x-m,P,x-m) for m in mu.values()],0)
rows=[]; keep={}
for f,d in enumerate(g):
    k=int(d['fold']); S={}; top=lambda l:l.argmax(1)!=n; K=('val','test','hn'); base={q:d[q+'_logits'].argmax(1)!=n for q in K}
    S['Top class only']={q:(base[q],np.zeros(len(base[q]))) for q in K}
    S['MSP']={q:(base[q],B.softmax(d[q+'_logits'],B.fit_temperature(d['val_logits'],d['val_y'])).max(1)) for q in K}; S['Energy']={q:(base[q],logsumexp(d[q+'_logits'],axis=1)) for q in K}
    r=np.load(L+f'bvrb-11-react-ash/results/react_ash/fold{k}.npz'); S['ReAct']={q:(base[q],r[q+'_react']) for q in K}; S['ASH-S']={q:(base[q],r[q+'_ash']) for q in K}
    if os.path.exists(FT%k):
        z=np.load(FT%k,allow_pickle=True); m=z['train_y']!=n
        for nm,fn in (('k-NN',lambda x:knn(x,z['train_X'][m])),('Mahalanobis',lambda x:maha(x,z['train_X'][m],z['train_y'][m]))): S[nm]={q:(base[q],fn(z[q+'_X'])) for q in K}
    for nm,D in (('Binary network',[bi[f]]),('Global',[d]),('Source-robust',[s[f]]),('Texture',[t[f]]),('Three seeds',[d,s7[f],s24[f]]),('Three views',[d,s[f],t[f]])):
        l={q:lp(D,q) for q in K}; S[nm+' (log-odds)']={q:(np.ones(len(l[q]),bool),od(l[q])) for q in K}
    c=sim.votes.loc[d['hn_ids']].values<=1; gv,gt=d['val_y']!=n,d['test_y']!=n
    for nm,v in S.items():
        o=dict(method=nm)
        for a in (.05,.1):
            x=np.where(v['val'][0],v['val'][1],-np.inf)[gv]; q=np.sort(x); tau=q[int(np.floor(a*(len(q)+1)))-1]; tau=max(tau,np.min(v['val'][1])-1) if not np.isfinite(tau) else tau
            A={z:v[z][0]&(v[z][1]>=tau) for z in K}; p=int(round(100*(1-a))); o.update({f'gen{p}':A['test'][gt].mean(),f'la{p}':A['hn'].mean(),f'conf{p}':A['hn'][c].mean(),f'oth{p}':A['test'][~gt].mean()}); keep.setdefault((nm,p),[]).append(A['hn'])
        rows.append(o)
T=pd.DataFrame(rows).groupby('method',sort=False).agg(['mean','std']); T.columns=['_'.join(c) for c in T.columns]; T.to_csv(H+'/fair_ood.csv')
print((100*T[[c for c in T if c.endswith('mean')]]).round(1).to_string())
from sklearn.cluster import AgglomerativeClustering
ids=g[0]['hn_ids']; cl=AgglomerativeClustering(None,metric='cosine',linkage='average',distance_threshold=.35).fit_predict(np.stack([FX[i] for i in ids])); conf=sim.votes.loc[ids].values<=1
def ci(a,b,p,m=np.ones(len(ids),bool)):
    x=(np.mean(keep[(a,p)],0)-np.mean(keep[(b,p)],0))[m]; C=cl[m]; me=[np.where(C==u)[0] for u in np.unique(C)]; R=np.random.default_rng(7); q=[x[np.concatenate([me[j] for j in R.integers(0,len(me),len(me))])].mean() for _ in range(5000)]; return '%.1f [%.1f, %.1f]'%(100*x.mean(),*(100*np.percentile(q,[2.5,97.5])))
for a in [m for m in T.index if m not in ('Top class only','Three views (log-odds)')]: print(f"{a} minus three views at 95: all {ci(a,'Three views (log-odds)',95)} | confirmed {ci(a,'Three views (log-odds)',95,conf)}")
for a in ('Energy','ReAct','k-NN','Mahalanobis','MSP'):
    if a in T.index: print(f"{a} minus Global log-odds at 95: {ci(a,'Global (log-odds)',95)}")
