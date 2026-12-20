"""ReAct and ASH-S on the global model: threshold on genuine validation images, like every other score."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, pandas as pd, bvrb_lib as B
from sklearn.metrics import roc_auc_score
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI; G=sorted(B.load_cv(L+'bvrb-02a-results/results','A','convnext_small'),key=lambda d:int(d['fold'])); rows=[]
for m in ('energy','react','ash'):
    for d in G:
        r=np.load(f"{L}bvrb-11-react-ash/results/react_ash/fold{int(d['fold'])}.npz"); v,t,h=[r[f'{k}_{m}'] for k in ('val','test','hn')]; gv,gt=d['val_y']!=n,d['test_y']!=n; o=dict(method=m,auroc=roc_auc_score(np.r_[np.ones(gt.sum()),np.zeros(len(h))],np.r_[t[gt],h]))
        for a in (.05,.1): q=np.sort(v[gv]); tau=q[int(np.floor(a*(len(q)+1)))-1]; p=int(round(100*(1-a))); o.update({f'gen{p}':(t[gt]>=tau).mean(),f'la{p}':(h>=tau).mean(),f'oth{p}':(t[~gt]>=tau).mean()})
        rows.append(o)
T=pd.DataFrame(rows).groupby('method',sort=False).mean(); T.to_csv(H+'/react_ash.csv'); print((100*T).round(1).to_string())
