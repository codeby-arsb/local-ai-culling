import json; import sys; import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from culler.ranking.personalize import fit_model,LIBRARY_FEATURES,FEATURE_NAMES
from culler.cull.moments import natural_key
from culler.cull.predict import learning_features
from culler.ranking.content import content_scores
z=np.load(Path(sys.argv[1])/"emb.npz"); R=[json.loads(x) for x in z["meta"]]
d=pd.DataFrame([{**{k:json.loads(r[4]).get(k) for k in LIBRARY_FEATURES},"shoot":r[0],"fn":r[1],"y":int(r[2] or 0),"burst":r[3] or r[1]} for r in R])
E=z["E"].astype(float); sh=d.shoot.values; Y=d.y.values
def zs(v):
    return (v-v.mean())/(v.std()+1e-9)
prep={}
for s0 in set(sh):
    q=sh==s0; tr=~q; i=np.where(q)[0]
    i=i[sorted(range(q.sum()),key=lambda k:natural_key(d.fn.values[i[k]]))]
    fn=d.fn.values[i].tolist()
    base=zs(fit_model(d[tr],d.y[tr],LIBRARY_FEATURES).score(d.iloc[i]))
    cs=content_scores(fn,E[i],E[tr],Y[tr],sh[tr].tolist()); base=zs(base+zs(np.array([cs[f] for f in fn])))
    X=learning_features(E[i],d.iloc[i][FEATURE_NAMES].astype(float).values)
    gid=[];prev=None;c=-1
    for b in d.burst.values[i]:
        if b!=prev: c+=1; prev=b
        gid.append(c)
    prep[s0]=(fn,Y[i],base,X,np.array(gid),float(Y[tr].mean()))
def run(C=1e-3,every=3,per_moment=None,scale=1.0,temporal=0,trust=80,minfit=15):
    tot=np.zeros(4)  # wrong-good, missed, right-good, keeps
    per={}
    for s0,(fn,y,base,X,gid,rate) in prep.items():
        n=len(fn); G=gid.max()+1; score=base.copy(); seen=np.zeros(n,bool)
        out=np.zeros(4)
        for g in range(G):
            m=np.where(gid==g)[0]
            if g%every==0 and seen.sum()>=minfit and 0<y[seen].sum()<seen.sum():
                Xs=X
                mdl=LogisticRegression(C=C,class_weight="balanced",max_iter=500).fit(Xs[seen],y[seen])
                t=min(1,seen.sum()/trust); score=base*(1-0.5*t)+zs(mdl.decision_function(Xs))*t
            r=rate if seen.sum()<15 else 0.7*y[seen].mean()+0.3*rate
            s=score.copy()
            if temporal and seen.any():
                lastk=[gg for gg in range(max(0,g-temporal),g)]
                recent=np.isin(gid,lastk)
                s=s+ (y[recent].mean()-r)*3 if recent.any() else s
            thr=np.quantile(score,1-min(.9,r*scale))
            guess=np.zeros(len(m),bool)
            if per_moment=="top1":
                k=np.argmax(s[m]); guess[k]=s[m][k]>=thr
            else: guess=s[m]>=thr
            real=y[m].astype(bool)
            out+= [(guess&~real).sum(),(~guess&real).sum(),(guess&real).sum(),real.sum()]
            seen[m]=True
        tot+=out; per[s0[:4]]=int(out[0]+out[1])
    corr=int(tot[0]+tot[1])
    return corr,int(tot[2]),int(tot[0]+tot[2]),per
print("keep none: corrections =",int(Y.sum()))
for kw in [dict(),dict(per_moment="top1"),dict(scale=.5),dict(per_moment="top1",scale=.5),dict(C=1e-2),dict(C=1e-2,per_moment="top1",scale=.5),dict(temporal=5),dict(temporal=5,per_moment="top1"),dict(temporal=10,per_moment="top1",scale=.5),dict(every=1,trust=30,per_moment="top1"),dict(every=1,trust=30,per_moment="top1",temporal=5)]:
    c,right,said,per=run(**kw); print(f"{str(kw):70} corrections {c:4} | said good {said:4}, right {right:4} ({right/max(1,said):.0%})", per)
print("--- similarity to what you kept so far")
def knn(k=5,w=1.0,scale=.5,top1=True,thr_mode="q"):
    tot=np.zeros(4)
    for s0,(fn,y,base,X,gid,rate) in prep.items():
        V=X[:,:-len(FEATURE_NAMES)] if X.shape[1]>len(FEATURE_NAMES) else X
        V=V/np.linalg.norm(V,axis=1,keepdims=True); seen=np.zeros(len(fn),bool)
        for g in range(gid.max()+1):
            m=np.where(gid==g)[0]; s=base.copy()
            kept=np.where(seen&(y==1))[0]; rej=np.where(seen&(y==0))[0]
            if len(kept)>=3 and len(rej)>=3:
                sk=np.sort(V@V[kept].T,axis=1)[:,-min(k,len(kept)):].mean(1); sr=np.sort(V@V[rej].T,axis=1)[:,-min(k,len(rej)):].mean(1)
                s=base+w*zs(sk-sr)
            r=rate if seen.sum()<15 else 0.7*y[seen].mean()+0.3*rate
            thr=np.quantile(s,1-min(.9,r*scale)); guess=np.zeros(len(m),bool)
            if top1: j=np.argmax(s[m]); guess[j]=s[m][j]>=thr
            else: guess=s[m]>=thr
            real=y[m].astype(bool); tot+=[(guess&~real).sum(),(~guess&real).sum(),(guess&real).sum(),real.sum()]
            seen[m]=True
    return int(tot[0]+tot[1]),int(tot[2]),int(tot[0]+tot[2])
for kw in [dict(),dict(w=2),dict(w=3,scale=.3),dict(k=10,w=2),dict(w=2,scale=1)]:
    c,r,s=knn(**kw); print(f"{str(kw):40} corrections {c} | said good {s}, right {r} ({r/max(1,s):.0%})")
