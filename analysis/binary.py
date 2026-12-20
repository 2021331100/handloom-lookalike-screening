"""Binary baseline (Manipuri vs other textiles) against the eight-class global model and three-view screening, same folds and thresholds."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, pandas as pd, bvrb_lib as B
from scipy.special import logsumexp
from scipy.stats import binomtest
from sklearn.cluster import AgglomerativeClustering
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI; O=[i for i in range(8) if i!=n]; ld=lambda p,m:sorted(B.load_cv(L+p,'A',m),key=lambda d:int(d['fold']))
b=ld('bvrb-10-binary/results/binary','convnext_small'); g=ld('bvrb-02a-results/results','convnext_small'); s=ld('bvrb-05-textile/results','convnext_small+srcaug'); t=ld('bvrb-05-textile/results','convnext_small+patch'); assert len(b)==5
def lp(D,k): return np.mean([np.log(np.clip(B.softmax(d[k],B.fit_temperature(d['val_logits'],d['val_y'])),1e-12,1)) for d in D],0)
S={'binary':[b],'global (8 classes)':[g],'three-view':[g,s,t]}; A={}; C={}; rows=[]
for k,M in S.items():
    o=[]; acc=[]; cor=[]
    for f in range(5):
        D=[m[f] for m in M]; assert (D[0]['test_ids']==g[f]['test_ids']).all() and (D[0]['hn_ids']==g[f]['hn_ids']).all()
        l=[lp(D,x) for x in ('val_logits','test_logits','hn_logits')]; z=[logsumexp(x[:,O],axis=1)-x[:,n] for x in l]; gv,gt=D[0]['val_y']!=n,g[f]['test_y']!=n; r=[((l[1].argmax(1)!=n)==gt).mean(),(l[2].argmax(1)!=n).mean()]; cor.append((l[1].argmax(1)!=n)==gt)
        for a in (.05,.1): v=np.sort(z[0][gv]); tau=v[int(np.floor(a*(len(v)+1)))-1]; r+=[(z[1][gt]>=tau).mean(),(z[2]>=tau).mean()]; acc.append(z[2]>=tau) if a==.05 else None
        o.append(r)
    A[k]=np.mean(acc,0); C[k]=np.concatenate(cor); rows.append([k]+[f'{100*m:.1f} ± {100*q:.1f}' for m,q in zip(np.mean(o,0),np.std(o,0,ddof=1))])
T=pd.DataFrame(rows,columns=['system','binary accuracy','top-class LA','genuine95','LA95','genuine90','LA90']); print(T.to_string(index=False)); T.to_csv(H+'/binary_results.csv',index=False)
Z=np.load(L+'bvrb-08-hybrid-gate/results/dinov2_features.npz',allow_pickle=True); fx=dict(zip(Z['ids'],Z['X'])); cl=AgglomerativeClustering(None,metric='cosine',linkage='average',distance_threshold=.35).fit_predict(np.stack([fx[i] for i in g[0]['hn_ids']])); mem=[np.where(cl==u)[0] for u in np.unique(cl)]; R=np.random.default_rng(6); dr=[np.concatenate([mem[j] for j in R.integers(0,len(mem),len(mem))]) for _ in range(5000)]
for y in ('global (8 classes)','three-view'):
    d=A['binary']-A[y]; q=[d[i].mean() for i in dr]; u,w=int((C['binary']&~C[y]).sum()),int((~C['binary']&C[y]).sum()); print('binary minus',y,'LA95 %.1f CI %.1f to %.1f'%(100*d.mean(),*(100*np.percentile(q,[2.5,97.5]))),'| binary accuracy correct',C['binary'].sum(),C[y].sum(),'p=%.3f'%(binomtest(min(u,w),u+w).pvalue if u+w else 1))
