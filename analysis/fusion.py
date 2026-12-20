"""Zero-look-alike fusion: mean log-odds of three ConvNeXt-S views, vs single models and vs a same-size seed ensemble."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, bvrb_lib as B
from scipy.special import logsumexp
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, f1_score
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI; O=[i for i in range(8) if i!=n]
df=B.load_metadata(B.CFG(data_root=H+'/../data/BVRB-Manipuri-v2')).set_index('image_id')
ld=lambda p,m:sorted(B.load_cv(L+p,'A',m),key=lambda d:int(d['fold']))
M={'global':ld('bvrb-02a-results/results','convnext_small'),'srcaug':ld('bvrb-05-textile/results','convnext_small+srcaug'),'patch':ld('bvrb-05-textile/results','convnext_small+patch'),'fgonly':ld('bvrb-05-textile/results','convnext_small+fgonly'),
 's7':ld('bvrb-01d-seeds/results/seed7','convnext_small'),'s2024':ld('bvrb-01d-seeds/results/seed2024','convnext_small'),'vit':ld('bvrb-02a-results/results','vit_base')}
C={'global':['global'],'srcaug':['srcaug'],'patch':['patch'],'3 seeds (control)':['global','s7','s2024'],'global+srcaug+patch':['global','srcaug','patch'],'global+patch':['global','patch'],'srcaug+patch':['srcaug','patch'],'global+vit':['global','vit']}
def run(ms):
    out=[]
    for f in range(5):
        D=[M[m][f] for m in ms]; assert all((d['test_ids']==D[0]['test_ids']).all() and (d['hn_ids']==D[0]['hn_ids']).all() and (d['val_ids']==D[0]['val_ids']).all() for d in D)
        P=[[B.softmax(d[k],B.fit_temperature(d['val_logits'],d['val_y'])) for d in D] for k in ('val_logits','test_logits','hn_logits')]
        lp=[np.mean([np.log(np.clip(p,1e-12,1)) for p in q],0) for q in P]; s=[logsumexp(z[:,O],axis=1)-z[:,n] for z in lp]
        gv,gt=D[0]['val_y']!=n,D[0]['test_y']!=n; hf=df.loc[D[0]['hn_ids'],'hn_fold'].values==f
        r=dict(ids=D[0]['hn_ids'][hf],top=(lp[2].argmax(1)!=n).mean(),top_own=(lp[2].argmax(1)!=n)[hf],y=D[0]['test_y'],p=lp[1].argmax(1),auc=roc_auc_score(np.r_[np.ones(gt.sum()),np.zeros(len(s[2]))],np.r_[s[1][gt],s[2]]))
        for a in (.05,.1):
            v=np.sort(s[0][gv]); t=v[int(np.floor(a*(len(v)+1)))-1]; r[a]=((s[1][gt]>=t).mean(),(s[2]>=t).mean(),(s[2]>=t)[hf],(s[1][~gt]>=t).mean()); r.setdefault('full',{})[a]=(s[2]>=t)
        out.append(r)
    return out
R={k:run(v) for k,v in C.items()}
for k,r in R.items():
    y,p=np.concatenate([x['y'] for x in r]),np.concatenate([x['p'] for x in r]); ms=lambda g:'%5.1f±%4.1f'%(100*np.mean([g(x) for x in r]),100*np.std([g(x) for x in r],ddof=1))
    print(f"{k:22s} acc {100*(y==p).mean():.1f} F1 {100*f1_score(y,p,average='macro'):.1f} | top {ms(lambda x:x['top'])} | 95: gen {ms(lambda x:x[.05][0])} LA {ms(lambda x:x[.05][1])} own {sum(x[.05][2].sum() for x in r)} | 90: gen {ms(lambda x:x[.1][0])} LA {ms(lambda x:x[.1][1])} own {sum(x[.1][2].sum() for x in r)} | AUC {np.mean([x['auc'] for x in r]):.4f}")
def pair(a,b,al=.05):
    x,y=[np.concatenate([q[al][2] for q in R[k]]) for k in (a,b)]; u,w=int((x&~y).sum()),int((~x&y).sum()); print(a,'vs',b,al,u,w,'p=%.4f'%(binomtest(min(u,w),u+w).pvalue if u+w else 1))
for b in ('global+srcaug+patch','3 seeds (control)'): pair('global',b)
pair('3 seeds (control)','global+srcaug+patch')
# image-level: share of the 5 fold models that accept each look-alike; bootstrap over look-alike similarity groups
assert all((d['hn_ids']==M['global'][0]['hn_ids']).all() for d in M['global']); grp=df.loc[M['global'][0]['hn_ids'],'group_id'].values
u=np.unique(grp); mem=[np.where(grp==g)[0] for g in u]; rng=np.random.default_rng(0); draws=[np.concatenate([mem[j] for j in rng.integers(0,len(u),len(u))]) for _ in range(5000)]
a5=lambda k,a:np.mean([x['full'][a] for x in R[k]],0)
for a in (.05,.1):
    for x,y in (('global','global+srcaug+patch'),('3 seeds (control)','global+srcaug+patch'),('global','3 seeds (control)')):
        d=a5(x,a)-a5(y,a); b=[d[i].mean() for i in draws]; print('target',1-a,x,'minus',y,'%.1f points, 95%% CI %.1f to %.1f'%(100*d.mean(),*(100*np.percentile(b,[2.5,97.5]))),'| folds lower:',sum(R[y][f]['full'][a].mean()<R[x][f]['full'][a].mean() for f in range(5)),'/5')
for x,y in (('global','global+srcaug+patch'),('3 seeds (control)','global+srcaug+patch')):
    c=[np.concatenate([q['p']==q['y'] for q in R[k]]) for k in (x,y)]; v,w=int((c[0]&~c[1]).sum()),int((~c[0]&c[1]).sum()); print('accuracy',x,y,c[0].sum(),c[1].sum(),v,w,'p=%.3f'%binomtest(min(v,w),v+w).pvalue)
print('groups among look-alikes',len(u)); z=R['global+srcaug+patch']; print('always accepted at 95:',M['global'][0]['hn_ids'][a5('global+srcaug+patch',.05)>=.6], 'own-fold wilson',B.wilson(4,85),B.wilson(14,85))
import csv
w=csv.writer(open(H+'/fusion_results.csv','w')); w.writerow(['system','accuracy','macro_f1','top_mean','top_sd','gen95','gen95_sd','la95','la95_sd','gen90','gen90_sd','la90','la90_sd'])
for k,r in R.items():
    y,p=np.concatenate([x['y'] for x in r]),np.concatenate([x['p'] for x in r]); q=lambda g:[100*np.mean([g(x) for x in r]),100*np.std([g(x) for x in r],ddof=1)]
    w.writerow([k,100*(y==p).mean(),100*f1_score(y,p,average='macro')]+q(lambda x:x['top'])+q(lambda x:x[.05][0])+q(lambda x:x[.05][1])+q(lambda x:x[.1][0])+q(lambda x:x[.1][1]))
# seller-level dependence: cluster the 85 look-alikes by DINOv2 similarity and bootstrap whole clusters
from sklearn.cluster import AgglomerativeClustering
Z=np.load(L+'bvrb-08-hybrid-gate/results/dinov2_features.npz',allow_pickle=True); fx=dict(zip(Z['ids'],Z['X'])); hid=M['global'][0]['hn_ids']; X=np.stack([fx[i] for i in hid])
for thr in (.25,.35):
    cl=AgglomerativeClustering(None,metric='cosine',linkage='average',distance_threshold=thr).fit_predict(X); u=np.unique(cl); mem=[np.where(cl==g)[0] for g in u]; sz=np.bincount(cl)
    rng=np.random.default_rng(1); dr=[np.concatenate([mem[j] for j in rng.integers(0,len(u),len(u))]) for _ in range(5000)]
    print(f'threshold {thr}: {len(u)} clusters, largest {sz.max()}, singletons {(sz==1).sum()}')
    for x,y in (('global','global+srcaug+patch'),('3 seeds (control)','global+srcaug+patch')):
        d=a5(x,.05)-a5(y,.05); b=[d[i].mean() for i in dr]; print('   ',x,'minus three-view: %.1f points, cluster-bootstrap 95%% CI %.1f to %.1f'%(100*d.mean(),*(100*np.percentile(b,[2.5,97.5]))))
    v=a5('global+srcaug+patch',.05); b=[v[i].mean() for i in dr]; print('    three-view acceptance %.1f%%, CI %.1f to %.1f'%(100*v.mean(),*(100*np.percentile(b,[2.5,97.5]))))
