"""Threshold-free metrics, matched genuine rates, ensemble energy, k-NN/Mahalanobis (DINOv2), and intervals against single-model energy."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, pandas as pd, bvrb_lib as B
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import roc_auc_score
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI; O=[i for i in range(8) if i!=n]; K=('val','test','hn'); ld=lambda p,m:[{k:d[k] for k in (d.files if hasattr(d,'files') else d)} for d in sorted(B.load_cv(L+p,'A',m),key=lambda d:int(d['fold']))]; S=lambda r,s,m:ld(f'{r}/results/strict/seed{s}',m)
cfg=B.CFG(data_root=H+'/../data/BVRB-Manipuri-v2'); df=B.load_metadata(cfg); sim=pd.read_csv(H+'/similarity.csv' if os.path.exists(H+'/similarity.csv') else H+'/../results/similarity.csv').set_index('image_id'); Z=np.load(L+'bvrb-08-hybrid-gate/results/dinov2_features.npz',allow_pickle=True); FX=dict(zip(Z['ids'],Z['X'])); X=lambda i:np.stack([FX[j] for j in i])
cn='convnext_small'; sets={'main':[ld('bvrb-02a-results/results',cn),ld('bvrb-05-textile/results',cn+'+srcaug'),ld('bvrb-05-textile/results',cn+'+patch'),ld('bvrb-01d-seeds/results/seed7',cn),ld('bvrb-01d-seeds/results/seed2024',cn)],'strict':[S('bvrb-09a-strict',42,cn),S('bvrb-09a-strict',42,cn+'+srcaug'),S('bvrb-09b-strict',42,cn+'+patch'),S('bvrb-09a-strict',7,cn),S('bvrb-09b-strict',2024,cn)]}
_c={}
_f=B.fit_temperature
B.fit_temperature=lambda z,y:_c.setdefault((z.tobytes()[:400],z.shape),None) or _c.__setitem__((z.tobytes()[:400],z.shape),_f(z,y)) or _c[(z.tobytes()[:400],z.shape)]
lp=lambda D,q:np.mean([np.log(np.clip(B.softmax(d[q+'_logits'],B.fit_temperature(d['val_logits'],d['val_y'])),1e-12,1)) for d in D],0); od=lambda l:logsumexp(l[:,O],axis=1)-l[:,n]; en=lambda D,q:np.mean([logsumexp(d[q+'_logits'],axis=1) for d in D],0); rows=[]; keep={}
for ds,(g,s,t,a,b) in sets.items():
    for f in range(5):
        d=g[f]; top=lambda D:{q:lp(D,q).argmax(1)!=n for q in K}; one,seeds,views=[d],[d,a[f],b[f]],[d,s[f],t[f]]; V={}
        V['MSP']=(top(one),{q:B.softmax(d[q+'_logits'],B.fit_temperature(d['val_logits'],d['val_y'])).max(1) for q in K}); V['Energy']=(top(one),{q:en(one,q) for q in K}); V['Energy, three seeds']=(top(seeds),{q:en(seeds,q) for q in K}); V['Energy, three views']=(top(views),{q:en(views,q) for q in K})
        for nm,D in (('Log-odds',one),('Log-odds, three seeds',seeds),('Log-odds, three views',views)): V[nm]=({q:np.ones(len(d[q+'_logits']),bool) for q in K},{q:od(lp(D,q)) for q in K})
        if ds=='main':
            tr=B.split_for_fold(df,int(d['fold']),cfg)[0]; tg=tr[tr.label!='Non_Manipuri']; Xg=X(tg.image_id); y=tg.label.values; mu={c:Xg[y==c].mean(0) for c in np.unique(y)}; P=LedoitWolf().fit(np.concatenate([Xg[y==c]-mu[c] for c in mu])).precision_
            V['k-NN']=(top(one),{q:-np.sort(1-X(d[q+'_ids'])@Xg.T,axis=1)[:,:10].mean(1) for q in K}); V['Mahalanobis']=(top(one),{q:-np.min([np.einsum('ij,jk,ik->i',X(d[q+'_ids'])-m,P,X(d[q+'_ids'])-m) for m in mu.values()],0) for q in K})
            r=np.load(L+f"bvrb-11-react-ash/results/react_ash/fold{int(d['fold'])}.npz"); V['ReAct']=(top(one),{q:r[q+'_react'] for q in K}); V['ASH-S']=(top(one),{q:r[q+'_ash'] for q in K})
        gv,gt=d['val_y']!=n,d['test_y']!=n; c=sim.votes.loc[d['hn_ids']].values<=1
        for nm,(tp,sc) in V.items():
            w={q:np.where(tp[q],sc[q],-1e9) for q in K}; o=dict(folds=ds,rule=nm,auroc=roc_auc_score(np.r_[np.ones(gt.sum()),np.zeros(len(w['hn']))],np.r_[w['test'][gt],w['hn']]))
            for al in (.05,.1): v=np.sort(w['val'][gv]); tau=v[int(np.floor(al*(len(v)+1)))-1]; p=int(round(100-100*al)); o.update({f'gen{p}':(w['test'][gt]>=tau).mean(),f'la{p}':(w['hn']>=tau).mean(),f'conf{p}':(w['hn']>=tau)[c].mean()}); keep.setdefault((ds,nm,p),[]).append(w['hn']>=tau)
            z=np.sort(w['test'][gt]); m=z[int(np.floor(.05*len(z)))]; o.update(fpr95=(w['hn']>=m).mean(),fpr95c=(w['hn']>=m)[c].mean()); keep.setdefault((ds,nm,'fpr'),[]).append(w['hn']>=m); rows.append(o)
ids=sets['main'][0][0]['hn_ids']; cl=AgglomerativeClustering(None,metric='cosine',linkage='average',distance_threshold=.35).fit_predict(X(ids)); me=[np.where(cl==u)[0] for u in np.unique(cl)]; R=np.random.default_rng(9); dr=[np.concatenate([me[j] for j in R.integers(0,len(me),len(me))]) for _ in range(5000)]
T=pd.DataFrame(rows).groupby(['folds','rule'],sort=False).agg(['mean','std']); T.columns=['_'.join(x) for x in T.columns]
for ds,nm in T.index:
    for k in (95,'fpr'):
        v=np.mean(keep[(ds,nm,k)],0); q=[v[i].mean() for i in dr]; T.loc[(ds,nm),f'ci_{k}']='[%.1f, %.1f]'%tuple(100*np.percentile(q,[2.5,97.5])); x=v-np.mean(keep[(ds,'Energy',k)],0); q=[x[i].mean() for i in dr]; T.loc[(ds,nm),f'vsE_{k}']='%.1f [%.1f, %.1f]'%(100*x.mean(),*(100*np.percentile(q,[2.5,97.5])))
T.to_csv(H+'/final_checks.csv'); pd.set_option('display.width',260); U=T[['auroc_mean','gen95_mean','la95_mean','conf95_mean','la90_mean','fpr95_mean','fpr95c_mean']]*100; print(pd.concat([U.round(1),T[['ci_95','vsE_95','vsE_fpr']]],axis=1).to_string())
e=np.mean([x for x in keep[('main','Energy',95)]],0); g=sets['main'][0]; pr=np.concatenate([d['hn_logits'].argmax(1)[k] for d,k in zip(g,keep[('main','Energy',95)])]); print('energy-accepted go to',{B.CLASSES[i]:int((pr==i).sum()) for i in np.unique(pr)}); pt=np.concatenate([d['hn_logits'].argmax(1) for d in g]); print('top class',{B.CLASSES[i]:int((pt==i).sum()) for i in np.unique(pt)})
