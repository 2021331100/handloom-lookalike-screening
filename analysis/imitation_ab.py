"""Protocol A vs B for the best model, like-for-like: each imitation scored by one fold model per protocol."""
import sys, os; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, bvrb_lib as B
df=B.load_metadata(B.CFG(data_root=H+'/../data/BVRB-Manipuri-v2'))
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI
A=B.load_cv(L+'bvrb-02a-results/results','A','convnext_small'); Bf=B.load_cv(L+'bvrb-01c-protocol-b/results','B','convnext_small')
hf=df.set_index('image_id').hn_fold
for nm,F in (('A',A),('B',Bf)):
    per=[B.classification_metrics(d['test_logits'],d['test_y']) for d in F]
    print(nm,'acc %.4f±%.4f F1 %.4f±%.4f'%(np.mean([p['accuracy'] for p in per]),np.std([p['accuracy'] for p in per],ddof=1),np.mean([p['macro_f1'] for p in per]),np.std([p['macro_f1'] for p in per],ddof=1)))
    print('  ',{k:v for k,v in B.imitation_report(F,df)[0].items()})
# paired: same imitation, same fold model index k = hn_fold
a={};b={}
for d in A:
    for i,p in zip(d['hn_ids'],d['hn_logits'].argmax(1)):
        if int(hf[i])==int(d['fold']): a[i]=p!=n
for d in Bf:
    for i,p in zip(d['hn_ids'],d['hn_logits'].argmax(1)): b[i]=p!=n
ids=sorted(a); x=np.array([a[i] for i in ids]); y=np.array([b[i] for i in ids]); print(len(ids),len(b),'paired FAR A',x.sum(),x.mean(),B.wilson(int(x.sum()),len(x)),'B',y.sum(),y.mean(),B.wilson(int(y.sum()),len(y)))
from scipy.stats import binomtest; u,v=int((x&~y).sum()),int((~x&y).sum()); print('A-only accepted',u,'B-only',v,'exact McNemar p',binomtest(u,u+v).pvalue)
# cost: other textiles / genuine Manipuri
for nm,F in (('A',A),('B',Bf)):
    Y=np.concatenate([d['test_y'] for d in F]); P=np.concatenate([d['test_logits'].argmax(1) for d in F]); g=Y!=n
    print(nm,'genuine rejected',int((P[g]==n).sum()),'/',g.sum(),'| other textiles accepted',int((P[~g]!=n).sum()),'/',(~g).sum())
# operating point: threshold set on genuine validation images only
for nm,F in (('A',A),('B',Bf)):
    for al in (.05,.10):
        r=[]
        for d in F:
            T=B.fit_temperature(d['val_logits'],d['val_y']); s=lambda z:1-B.softmax(z,T)[:,n]
            v=np.sort(s(d['val_logits'])[d['val_y']!=n]); k=int(np.floor(al*(len(v)+1))); t=v[k-1]
            r.append(((s(d['test_logits'])[d['test_y']!=n]>=t).mean(),(s(d['hn_logits'])>=t).mean(),t))
        r=np.array(r); print(nm,'alpha',al,'genuine accepted %.3f±%.3f imitation FAR %.3f±%.3f'%(r[:,0].mean(),r[:,0].std(ddof=1),r[:,1].mean(),r[:,1].std(ddof=1)),'tau',r[:,2].round(4))
