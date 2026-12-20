"""Top class vs energy under the fair rule, for every model and seed."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, pandas as pd, bvrb_lib as B
from scipy.special import logsumexp
L=H+'/../kaggle/logs/'; n=B.NON_MANIPURI; sim=pd.read_csv(H+'/similarity.csv' if os.path.exists(H+'/similarity.csv') else H+'/../results/similarity.csv').set_index('image_id')
M={'ConvNeXt-S seed 42':('bvrb-02a-results/results','convnext_small'),'ConvNeXt-S seed 7':('bvrb-01d-seeds/results/seed7','convnext_small'),'ConvNeXt-S seed 2024':('bvrb-01d-seeds/results/seed2024','convnext_small'),'ViT-B/16':('bvrb-02a-results/results','vit_base'),'DINOv2 probe':('bvrb-02a-results/results','dinov2_probe'),'ResNet-50':('bvrb-02a-results/results','resnet50'),'EfficientNet-B0':('bvrb-02a-results/results','efficientnet_b0'),'Scratch CNN':('bvrb-02a-results/results','cnn_scratch'),'Binary ConvNeXt-S':('bvrb-10-binary/results/binary','convnext_small'),'Outlier exposure':('bvrb-13-outlier-exposure/results/outlier_exposure','convnext_small')}
rows=[]
for nm,(p,m) in M.items():
    D=B.load_cv(L+p,'A',m)
    if not D or len(D)<5: continue
    for d in D:
        top={q:d[q+'_logits'].argmax(1)!=n for q in('val','test','hn')}; s={q:logsumexp(d[q+'_logits'],axis=1) for q in top}; gv,gt=d['val_y']!=n,d['test_y']!=n; c=sim.votes.loc[d['hn_ids']].values<=1; x=np.sort(np.where(top['val'],s['val'],-np.inf)[gv]); o=dict(model=nm,acc=(d['test_logits'].argmax(1)==d['test_y']).mean(),top85=top['hn'].mean(),top68=top['hn'][c].mean())
        for a in (.05,.1): t=x[int(np.floor(a*(len(x)+1)))-1]; A={q:top[q]&(s[q]>=t) for q in top}; k=int(round(100-100*a)); o.update({f'gen{k}':A['test'][gt].mean(),f'la{k}':A['hn'].mean(),f'conf{k}':A['hn'][c].mean()})
        rows.append(o)
T=pd.DataFrame(rows).groupby('model',sort=False).agg(['mean','std']); T.columns=['_'.join(c) for c in T.columns]; T.to_csv(H+'/energy_models.csv'); print((100*T[[c for c in T if 'mean' in c]]).round(1).to_string())
