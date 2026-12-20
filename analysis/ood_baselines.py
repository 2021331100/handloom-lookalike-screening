"""Standard OOD scores vs ours, each with a threshold set on genuine validation images (95% / 90% targets). No look-alikes used."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, pandas as pd, bvrb_lib as B
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI; O=[i for i in range(8) if i!=n]
df=B.load_metadata(B.CFG(data_root=H+'/../data/BVRB-Manipuri-v2')); cfg=B.CFG(data_root=H+'/../data/BVRB-Manipuri-v2')
Z=np.load(L+'bvrb-08-hybrid-gate/results/dinov2_features.npz',allow_pickle=True); F=dict(zip(Z['ids'],Z['X']))
ld=lambda p,m:sorted(B.load_cv(L+p,'A',m),key=lambda d:int(d['fold']))
G=ld('bvrb-02a-results/results','convnext_small'); V={'srcaug':ld('bvrb-05-textile/results','convnext_small+srcaug'),'patch':ld('bvrb-05-textile/results','convnext_small+patch')}
X=lambda ids:np.stack([F[i] for i in ids])
rows=[]
for f,d in enumerate(G):
    tr=B.split_for_fold(df,int(d['fold']),cfg)[0]; trg=tr[tr.label!='Non_Manipuri']; Xg=X(trg.image_id); yg=trg.label.map(B.CLASSES.index).values
    T=B.fit_temperature(d['val_logits'],d['val_y'])
    mu={c:Xg[yg==c].mean(0) for c in np.unique(yg)}; P=LedoitWolf().fit(np.concatenate([Xg[yg==c]-mu[c] for c in mu])).precision_
    def sc(name,k):
        z=d[k+'_logits']; ids=d[k+'_ids']; x=X(ids); p=B.softmax(z,T)
        if name=='MSP (max softmax)': return p.max(1)
        if name=='Energy': return logsumexp(z,axis=1)
        if name=='Manipuri log-odds (ours, global)': return logsumexp(np.log(p[:,O]),axis=1)-np.log(p[:,n])
        if name=='k-NN, DINOv2 (k=10)': return -np.sort(1-x@Xg.T,axis=1)[:,:10].mean(1)
        if name=='Mahalanobis, DINOv2': return -np.min([np.einsum('ij,jk,ik->i',x-m,P,x-m) for m in mu.values()],0)
        if name=='Three-view (ours)':
            q=[B.softmax(e[k+'_logits'],B.fit_temperature(e['val_logits'],e['val_y'])) for e in (d,V['srcaug'][f],V['patch'][f])]; lp=np.mean([np.log(np.clip(a,1e-12,1)) for a in q],0); return logsumexp(lp[:,O],axis=1)-lp[:,n]
    for name in ('MSP (max softmax)','Energy','k-NN, DINOv2 (k=10)','Mahalanobis, DINOv2','Manipuri log-odds (ours, global)','Three-view (ours)'):
        sv,st,sh=sc(name,'val'),sc(name,'test'),sc(name,'hn'); gv,gt=d['val_y']!=n,d['test_y']!=n
        r=dict(method=name,fold=f,auroc=roc_auc_score(np.r_[np.ones(gt.sum()),np.zeros(len(sh))],np.r_[st[gt],sh]))
        for a in (.05,.1):
            v=np.sort(sv[gv]); t=v[int(np.floor(a*(len(v)+1)))-1]; r[f'gen{int(100*(1-a))}']=(st[gt]>=t).mean(); r[f'la{int(100*(1-a))}']=(sh>=t).mean(); r[f'oth{int(100*(1-a))}']=(st[~gt]>=t).mean()
        r['hn_ids']=d['hn_ids']; r['acc95']=(sh>=np.sort(sv[gv])[int(np.floor(.05*(gv.sum()+1)))-1]); rows.append(r)
A={m:np.mean([x['acc95'] for x in rows if x['method']==m],0) for m in dict.fromkeys(x['method'] for x in rows)}
r=pd.DataFrame([{k:v for k,v in x.items() if k not in ('hn_ids','acc95')} for x in rows]); t=r.groupby('method',sort=False).agg(['mean','std']).drop(columns='fold'); t.columns=['_'.join(c) for c in t.columns]; t.to_csv(H+'/ood_baselines.csv')
print((t[[c for c in t if c.endswith('mean')]]*100).round(1).to_string())

Zc=np.load(L+'bvrb-08-hybrid-gate/results/dinov2_features.npz',allow_pickle=True)
from sklearn.cluster import AgglomerativeClustering
hid=G[0]['hn_ids']; cl=AgglomerativeClustering(None,metric='cosine',linkage='average',distance_threshold=.35).fit_predict(X(hid)); u=np.unique(cl); mem=[np.where(cl==g)[0] for g in u]
rng=np.random.default_rng(2); dr=[np.concatenate([mem[j] for j in rng.integers(0,len(u),len(u))]) for _ in range(5000)]
for a,b in (('Energy','Manipuri log-odds (ours, global)'),('Energy','Three-view (ours)'),('MSP (max softmax)','Manipuri log-odds (ours, global)')):
    dd=A[a]-A[b]; bs=[dd[i].mean() for i in dr]; print(f'{a} minus {b}: {100*dd.mean():.1f} points, cluster CI {100*np.percentile(bs,2.5):.1f} to {100*np.percentile(bs,97.5):.1f}')
