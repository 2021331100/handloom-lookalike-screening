"""How alike are the look-alikes? Nearest-neighbour DINOv2 similarity to genuine items, vs other textiles and vs blind human votes."""
import os,sys; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../notebooks')
import numpy as np, pandas as pd, bvrb_lib as B
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import roc_auc_score
df=B.load_metadata(B.CFG(data_root=H+'/../data/BVRB-Manipuri-v2')).set_index('image_id'); Z=np.load(H+'/../kaggle/logs/bvrb-08-hybrid-gate/results/dinov2_features.npz',allow_pickle=True); F=dict(zip(Z['ids'],Z['X']))
on=df[df.origin=='online']; g=on[on.is_manipuri==1]; G=np.stack([F[i] for i in g.index]); gg=g.group_id.values
def sim(ids,k=5): return np.array([np.sort((G@F[i])[gg!=df.group_id[i]])[-k:].mean() for i in ids])     # own similarity group excluded
L=df.index[df.label==B.HARD_NEG]; N=on.index[on.label=='Non_Manipuri']; sL,sN,sG=sim(L),sim(N),sim(g.index)
for n,s in (('look-alikes',sL),('other textiles (online)',sN),('genuine (online)',sG)): print(f'{n}: n={len(s)} mean {s.mean():.3f} median {np.median(s):.3f}')
print('look-alikes vs other textiles: AUROC %.3f p=%.2g'%(roc_auc_score(np.r_[np.ones(len(sL)),np.zeros(len(sN))],np.r_[sL,sN]),mannwhitneyu(sL,sN).pvalue))
k=pd.read_csv(H+'/../annotation_kappa/PRIVATE_do_not_open/key.csv').set_index('sample_id')
for a in 'ABC': k[a]=pd.read_excel(H+f'/../annotation_kappa/annotator_{a}.xlsx',sheet_name='Label').set_index('ID')['Manipuri?']
h=k[k.label=='Hard_Negative'].set_index('image_id'); v=(h[['A','B','C']]=='Manipuri').sum(axis=1).loc[L].values
print('similarity by human votes:',{int(x):(int((v==x).sum()),round(sL[v==x].mean(),3)) for x in np.unique(v)},'Spearman',spearmanr(sL,v))
# closeness to the class of other textiles, and what predicts acceptance
Nd=np.stack([F[i] for i in df.index[df.label=='Non_Manipuri']]); ng=df.group_id[df.label=='Non_Manipuri'].values
simN=lambda ids,k=5: np.array([np.sort((Nd@F[i])[ng!=df.group_id[i]])[-k:].mean() for i in ids]); nL,nN=simN(L),simN(N)
print(f'similarity to other textiles: look-alikes {nL.mean():.3f}, other textiles {nN.mean():.3f}; p={mannwhitneyu(nL,nN).pvalue:.2g}')
R=sorted(B.load_cv(H+'/../kaggle/logs/bvrb-02a-results/results','A','convnext_small'),key=lambda d:int(d['fold'])); ids=list(R[0]['hn_ids']); acc=np.mean([d['hn_logits'].argmax(1)!=B.NON_MANIPURI for d in R],0); acc=pd.Series(acc,ids).loc[L].values
for n,x in (('similarity to genuine',sL),('similarity to other textiles',nL),('difference (genuine - other)',sL-nL),('human votes',v)): r=spearmanr(x,acc); print(f'acceptance by the model vs {n}: rho {r.statistic:.2f} p={r.pvalue:.3g}')
print('closer to genuine than to other textiles: look-alikes %.2f, other textiles %.2f'%((sL>nL).mean(),(sN>nN).mean()))
pd.DataFrame(dict(image_id=L,sim_genuine=sL,sim_other=nL,votes=v,model_acceptance=acc)).to_csv(H+'/similarity.csv',index=False)
