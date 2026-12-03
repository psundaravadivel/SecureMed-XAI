import numpy as np, pandas as pd, json
from sklearn.metrics import *
from scipy.stats import binomtest
from pathlib import Path
B=str(Path(__file__).resolve().parent.parent)+'/'
R=B+'results/'
z=np.load(B+'analysis/test_predictions.npz',allow_pickle=False)
s=pd.read_csv(B+'split_metadata.csv')
g=pd.Series(z['source']).map(dict(zip(s.source_hash,s.group_id))).values
y=z['cls_true'].astype(int); p=z['cls_prob']; pred=p.argmax(1); tt=z['t_true'].astype(int); tp=z['t_prob']; thr=float(z['thr']); th=(tp>thr).astype(int)
main=np.array(json.load(open(R+'main_eval.json'))['cls_correct'])
print('mismatch vs saved flags',int(((pred==y).astype(int)!=main).sum()))
print('acc',accuracy_score(y,pred),'f1',f1_score(y,pred,average='macro'),'tamper', precision_score(tt,th),recall_score(tt,th),f1_score(tt,th),roc_auc_score(tt,tp))
ug=np.unique(g); idx=[np.where(g==u)[0] for u in ug]
print('clusters',len(ug),'srcs',len(set(z['source'])), 'sizes',np.bincount([len(i) for i in idx]))
M={'acc':lambda i:accuracy_score(y[i],pred[i]),'macro_f1':lambda i:f1_score(y[i],pred[i],average='macro'),'mcc':lambda i:matthews_corrcoef(y[i],pred[i]),
'cls_auc':lambda i:roc_auc_score(y[i],p[i]/p[i].sum(1,keepdims=True),multi_class='ovr'),
't_prec':lambda i:precision_score(tt[i],th[i]),'t_rec':lambda i:recall_score(tt[i],th[i]),'t_f1':lambda i:f1_score(tt[i],th[i]),'t_auc':lambda i:roc_auc_score(tt[i],tp[i])}
rng=np.random.default_rng(42); boot={k:[] for k in M}
for b in range(5000):
    i=np.concatenate([idx[j] for j in rng.integers(0,len(ug),len(ug))])
    for k,f in M.items(): boot[k].append(f(i))
for k,v in boot.items(): print('cluster CI',k,np.percentile(v,[2.5,97.5]).round(4))
auth=tt==0
def signflip(d):
    d=d[d!=0]
    dist={0:1.0}
    for a in np.abs(d):
        n={}
        for k,v in dist.items():
            for q in (k+a,k-a): n[q]=n.get(q,0)+v/2
        dist=n
    return sum(v for k,v in dist.items() if abs(k)>=abs(d.sum())) if len(d) else 1.0
import glob,os
for f in sorted(glob.glob(R+'baseline_*.json'))+sorted(glob.glob(R+'ablation_*.json')):
    c=np.array(json.load(open(f))['cls_correct'])
    diff=(main-c).astype(int); d=np.array([diff[i].sum() for i in idx])
    def mc(m):
        a=int(((main==1)&(c==0)&m).sum()); b=int(((main==0)&(c==1)&m).sum()); return a,b,(binomtest(a,a+b).pvalue if a+b else 1.0)
    bd=[]
    r2=np.random.default_rng(42); sz=np.array([len(i) for i in idx])
    for k in range(5000):
        j=r2.integers(0,len(ug),len(ug)); bd.append(d[j].sum()/sz[j].sum())
    print(os.path.basename(f)[:-5],'acc',round(c.mean(),4),'all',mc(np.ones(289,bool)),'auth',mc(auth),'tam',mc(~auth),'cluster p',round(signflip(d),4),'diff CI',(100*np.percentile(bd,[2.5,97.5])).round(2))
miss=np.where((tt==1)&(th==0))[0]; print('missed',z['ttype'][miss],len(set(g[miss])))
