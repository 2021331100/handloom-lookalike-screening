"""Post-hoc robustness check: do other fusion rules change the three-view result? Main and strict folds, 95%/90% targets."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, pandas as pd, bvrb_lib as B
from scipy.special import logsumexp
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI; O=[i for i in range(8) if i!=n]
ld=lambda p,m:sorted(B.load_cv(L+p,'A',m),key=lambda d:int(d['fold']))
sets={'main':dict(g=ld('bvrb-02a-results/results','convnext_small'),s=ld('bvrb-05-textile/results','convnext_small+srcaug'),t=ld('bvrb-05-textile/results','convnext_small+patch'),s7=ld('bvrb-01d-seeds/results/seed7','convnext_small'),s24=ld('bvrb-01d-seeds/results/seed2024','convnext_small')),
 'strict':dict(g=ld('bvrb-09a-strict/results/strict/seed42','convnext_small'),s=ld('bvrb-09a-strict/results/strict/seed42','convnext_small+srcaug'),t=ld('bvrb-09b-strict/results/strict/seed42','convnext_small+patch'),s7=ld('bvrb-09a-strict/results/strict/seed7','convnext_small'),s24=ld('bvrb-09b-strict/results/strict/seed2024','convnext_small'))}
lo=lambda p:np.log(np.clip(p[:,O].sum(1),1e-12,1))-np.log(np.clip(p[:,n],1e-12,1))
def score(P,rule):
    if rule=='mean log-prob (ours)': l=np.mean([np.log(np.clip(p,1e-12,1)) for p in P],0); return logsumexp(l[:,O],axis=1)-l[:,n]
    if rule=='mean probability': return lo(np.mean(P,0))
    if rule=='mean log-odds': return np.mean([lo(p) for p in P],0)
    if rule=='minimum (all must agree)': return np.min([lo(p) for p in P],0)
    if rule=='maximum (any may accept)': return np.max([lo(p) for p in P],0)
rows=[]
for ds,M in sets.items():
    for sysn,ms in (('three views',('g','s','t')),('three seeds',('g','s7','s24'))):
        for rule in ('mean log-prob (ours)','mean probability','mean log-odds','minimum (all must agree)','maximum (any may accept)'):
            out=[]
            for f in range(5):
                D=[M[m][f] for m in ms]; assert all((d['test_ids']==D[0]['test_ids']).all() and (d['hn_ids']==D[0]['hn_ids']).all() for d in D)
                P={k:[B.softmax(d[k],B.fit_temperature(d['val_logits'],d['val_y'])) for d in D] for k in ('val_logits','test_logits','hn_logits')}
                sv,st,sh=[score(P[k],rule) for k in ('val_logits','test_logits','hn_logits')]; gv,gt=D[0]['val_y']!=n,D[0]['test_y']!=n; r=[]
                for a in (.05,.1): v=np.sort(sv[gv]); t=v[int(np.floor(a*(len(v)+1)))-1]; r+=[(st[gt]>=t).mean(),(sh>=t).mean()]
                out.append(r)
            m=100*np.mean(out,0); rows.append((ds,sysn,rule,*m.round(1)))
T=pd.DataFrame(rows,columns=['folds','system','rule','genuine95','lookalike95','genuine90','lookalike90']); T.to_csv(H+'/fusion_rules.csv',index=False); print(T.to_string(index=False))
