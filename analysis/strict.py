"""Pre-specified replication on strict folds (final epoch, validation only for temperature and threshold) + three-view on unseen places."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, pandas as pd, bvrb_lib as B
from scipy.special import logsumexp
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.cluster import AgglomerativeClustering
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI; O=[i for i in range(8) if i!=n]
S=lambda run,seed,m:sorted(B.load_cv(f'{L}{run}/results/strict/seed{seed}','A',m),key=lambda d:int(d['fold']))
M={'global':S('bvrb-09a-strict',42,'convnext_small'),'srcaug':S('bvrb-09a-strict',42,'convnext_small+srcaug'),'s7':S('bvrb-09a-strict',7,'convnext_small'),'patch':S('bvrb-09b-strict',42,'convnext_small+patch'),'s2024':S('bvrb-09b-strict',2024,'convnext_small')}
print({k:len(v) for k,v in M.items()})
def fuse(D,k): lp=np.mean([np.log(np.clip(B.softmax(d[k],B.fit_temperature(d['val_logits'],d['val_y'])),1e-12,1)) for d in D],0); return lp
C={'Global view':['global'],'Source-robust view':['srcaug'],'Texture view':['patch'],'Global, three seeds (control)':['global','s7','s2024'],'Three-view screening':['global','srcaug','patch']}
R={}
for name,ms in C.items():
    out=[]
    for f in range(5):
        D=[M[m][f] for m in ms]; assert all((d['test_ids']==D[0]['test_ids']).all() and (d['hn_ids']==D[0]['hn_ids']).all() for d in D)
        lv,lt,lh=[fuse(D,k) for k in ('val_logits','test_logits','hn_logits')]; s=[logsumexp(z[:,O],axis=1)-z[:,n] for z in (lv,lt,lh)]
        gv,gt=D[0]['val_y']!=n,D[0]['test_y']!=n; r=dict(y=D[0]['test_y'],p=lt.argmax(1),top=(lh.argmax(1)!=n).mean(),auc=roc_auc_score(np.r_[np.ones(gt.sum()),np.zeros(len(s[2]))],np.r_[s[1][gt],s[2]]))
        for a in (.05,.1):
            v=np.sort(s[0][gv]); t=v[int(np.floor(a*(len(v)+1)))-1]; r[a]=((s[1][gt]>=t).mean(),(s[2]>=t)); r['oth%s'%a]=(s[1][~gt]>=t).mean()
        out.append(r)
    R[name]=out
rows=[]
for k,r in R.items():
    y,p=np.concatenate([x['y'] for x in r]),np.concatenate([x['p'] for x in r]); q=lambda g:(100*np.mean([g(x) for x in r]),100*np.std([g(x) for x in r],ddof=1))
    rows.append(dict(system=k,accuracy=100*(y==p).mean(),macro_f1=100*f1_score(y,p,average='macro'),top=q(lambda x:x['top']),gen95=q(lambda x:x[.05][0]),la95=q(lambda x:x[.05][1].mean()),gen90=q(lambda x:x[.1][0]),la90=q(lambda x:x[.1][1].mean()),auc=np.mean([x['auc'] for x in r]),n_correct=int((y==p).sum())))
T=pd.DataFrame(rows).set_index('system'); print(T.to_string()); T.to_csv(H+'/strict_results.csv')
Z=np.load(L+'bvrb-08-hybrid-gate/results/dinov2_features.npz',allow_pickle=True); fx=dict(zip(Z['ids'],Z['X'])); hid=M['global'][0]['hn_ids']
cl=AgglomerativeClustering(None,metric='cosine',linkage='average',distance_threshold=.35).fit_predict(np.stack([fx[i] for i in hid])); u=np.unique(cl); mem=[np.where(cl==g)[0] for g in u]
rng=np.random.default_rng(3); dr=[np.concatenate([mem[j] for j in rng.integers(0,len(u),len(u))]) for _ in range(5000)]
a5=lambda k,a:np.mean([x[a][1] for x in R[k]],0)
for a in (.05,.1):
    for x,y in (('Global view','Three-view screening'),('Global, three seeds (control)','Three-view screening')):
        d=a5(x,a)-a5(y,a); b=[d[i].mean() for i in dr]; print('target',1-a,x,'minus three-view: %.1f points, cluster CI %.1f to %.1f'%(100*d.mean(),*(100*np.percentile(b,[2.5,97.5]))),'| folds lower', sum(R[y][f][a][1].mean()<R[x][f][a][1].mean() for f in range(5)),'/5')
for x,y in (('Global view','Three-view screening'),('Global, three seeds (control)','Three-view screening')):
    c=[np.concatenate([q['p']==q['y'] for q in R[k]]) for k in (x,y)]; v,w=int((c[0]&~c[1]).sum()),int((~c[0]&c[1]).sum()); print('accuracy',x,'vs three-view',c[0].sum(),c[1].sum(),'p=%.3f'%binomtest(min(v,w),v+w).pvalue)
# unseen places: all own photographs held out
P=L+'bvrb-09a-strict/results/session_disjoint/'; Q=L+'bvrb-09b-strict/results/session_disjoint/'; G7=L+'bvrb-07-session-disjoint/results/session_disjoint/lolo_all_own_photos.npz'
D={'Global view':[np.load(G7,allow_pickle=True)],'Three-view screening':[np.load(G7,allow_pickle=True),np.load(P+'lolo_all_own_photos_srcaug.npz',allow_pickle=True),np.load(Q+'lolo_all_own_photos_patch.npz',allow_pickle=True)]}
for k,v in D.items():
    if 'val_ids' in v[0] and len(v)>1: assert all((x['test_y']==v[0]['test_y']).all() for x in v)
    lv,lt,lh=[fuse(v,z) for z in ('val_logits','test_logits','hn_logits')]; y=v[0]['test_y']; p=lt.argmax(1); rec=[(p[y==c]==c).mean() for c in np.unique(y)]
    s=[logsumexp(z[:,O],axis=1)-z[:,n] for z in (lv,lt,lh)]; gv,gt=v[0]['val_y']!=n,y!=n; t=np.sort(s[0][gv])[int(np.floor(.05*(gv.sum()+1)))-1]
    print('unseen places',k,'acc %.1f bal %.1f'%(100*(y==p).mean(),100*np.mean(rec)),'| genuine accepted at 95%% target %.1f'%(100*(s[1][gt]>=t).mean()),'look-alikes %.1f'%(100*(s[2]>=t).mean()))
