import json,sys,random,warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from culler.ranking.personalize import LIBRARY_FEATURES,FEATURE_NAMES
z=np.load(Path(sys.argv[1])/"emb.npz"); R=[json.loads(x) for x in z["meta"]]
d=pd.DataFrame([{**{k:json.loads(r[4]).get(k) for k in LIBRARY_FEATURES},"shoot":r[0],"fn":r[1],"y":int(r[2] or 0),"burst":r[3]} for r in R])
E=z["E"].astype(float); E/=np.linalg.norm(E,axis=1,keepdims=True)
F=d[LIBRARY_FEATURES].astype(float).fillna(0).values; F=(F-F.mean(0))/(F.std(0)+1e-9)
bursts={}
for k,(s,b,y) in enumerate(zip(d.shoot,d.burst,d.y)):
    if b: bursts.setdefault((s,b),[]).append(k)
mixed={k:v for k,v in bursts.items() if 0<d.y.values[v].sum()<len(v)}
print("bursts with a keep and a reject:",len(mixed),"| pairs:",sum(d.y.values[v].sum()*(len(v)-d.y.values[v].sum()) for v in mixed.values()))
def feats(X):
    return X
for name,X in [("CLIP",E),("faces+aesthetic",F),("both",np.hstack([E*10,F]))]:
    for C in (0.01,0.1,1):
        hit=tot=0; chance=0
        for s0 in set(d.shoot):
            P=[];L=[]
            for (s,b),v in mixed.items():
                if s==s0: continue
                v=np.array(v); keep=v[d.y.values[v]==1]; rej=v[d.y.values[v]==0]
                for a in keep:
                    for r in rej:
                        P.append(X[a]-X[r]); L.append(1); P.append(X[r]-X[a]); L.append(0)
            m=LogisticRegression(C=C,max_iter=2000,fit_intercept=False).fit(np.array(P),L)
            for (s,b),v in mixed.items():
                if s!=s0: continue
                v=np.array(v); sc=X[v]@m.coef_[0]
                if d.y.values[v].sum()==1:
                    tot+=1; hit+=d.y.values[v[np.argmax(sc)]]; chance+=1/len(v)
        print(f"{name:16} C={C:<5} one-keep bursts: kept frame ranked first {hit}/{tot} (chance {chance:.0f})")
