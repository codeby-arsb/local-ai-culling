import json,sys,warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from culler.ranking.personalize import LIBRARY_FEATURES
S=Path(sys.argv[1])
R=[json.loads(x) for x in np.load(S/"emb.npz")["meta"]]
d=pd.DataFrame([{**{k:json.loads(r[4]).get(k) for k in LIBRARY_FEATURES},"shoot":r[0],"fn":r[1],"y":int(r[2] or 0),"burst":r[3]} for r in R])
fs=np.load(S/"face_sharp.npz"); M=fs["M"].astype(float); names=list(fs["names"])
FE=np.load(S/"face_emb.npz")["FE"].astype(float); FE=np.nan_to_num(FE); FE/=np.linalg.norm(FE,axis=1,keepdims=True)+1e-9
B={}
for k,(s,b) in enumerate(zip(d.shoot,d.burst)):
    if b: B.setdefault((s,b),[]).append(k)
mixed={k:np.array(v) for k,v in B.items() if 0<d.y.values[v].sum()<len(v)}
# within-burst relative measures: log ratio to the burst's best/median, so shoots and cameras don't matter
def rel(col,log=True):
    out=np.zeros(len(d))
    for v in B.values():
        x=M[v,col]; x=np.log(x+1e-6) if log else x
        ok=~np.isnan(x)
        if ok.sum(): out[v]=np.where(ok,x-np.nanmedian(x),0)
    return out
def relF(x):
    out=np.zeros(len(d))
    for v in B.values(): out[v]=x[v]-np.nanmean(x[v])
    return np.nan_to_num(out)
REL={n:rel(i,log=n in("face_sharp","eye_sharp","img_sharp","face_area","face_contrast")) for i,n in enumerate(names)}
REL["is_max_eye"]=np.zeros(len(d))
for v in B.values():
    x=np.nan_to_num(M[v,1],nan=-1); REL["is_max_eye"][v]=(x==x.max())&(x>0)
F=d[LIBRARY_FEATURES].astype(float).fillna(0).values; F=(F-F.mean(0))/(F.std(0)+1e-9)
# single-feature check: how often is the sharpest-eyes frame the one you kept
for n in ("eye_sharp","face_sharp","img_sharp","face_bright","face_area"):
    h=t=0
    for v in mixed.values():
        if d.y.values[v].sum()!=1: continue
        x=REL[n][v]; t+=1; h+=d.y.values[v[np.argmax(x)]]
    print(f"  rule 'highest {n}': {h}/{t}")
def evaluate(X,C):
    hit=tot=0;per={}
    for s0 in set(d.shoot):
        P=[];L=[]
        for (s,b),v in mixed.items():
            if s==s0: continue
            keep=v[d.y.values[v]==1]; rej=v[d.y.values[v]==0]
            for a in keep:
                for r in rej: P+=[X[a]-X[r],X[r]-X[a]]; L+=[1,0]
        m=LogisticRegression(C=C,max_iter=3000,fit_intercept=False).fit(np.array(P),L)
        h=t=0
        for (s,b),v in mixed.items():
            if s!=s0 or d.y.values[v].sum()!=1: continue
            t+=1; h+=d.y.values[v[np.argmax(X[v]@m.coef_[0])]]
        hit+=h;tot+=t;per[s0[:4]]=f"{h}/{t}"
    return hit,tot,per,m
FS=np.column_stack([REL[n] for n in names]+[REL["is_max_eye"]]); FS=FS/(FS.std(0)+1e-9)
for name,X in [("face measurements",FS),("face measurements + faces+aesthetic",np.hstack([FS,F])),("all three (+ face close-up)",np.hstack([FS,F,FE*3]))]:
    for C in (0.01,0.1,1):
        h,t,per,m=evaluate(X,C); print(f"{name:38} C={C:<4} kept frame first {h}/{t}",per)
h,t,per,m=evaluate(np.hstack([FS,F]),0.1); print("weights:",dict(zip(names+["is_max_eye"]+LIBRARY_FEATURES,np.round(m.coef_[0],2))))
