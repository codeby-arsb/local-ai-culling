import json,sys,itertools,warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from culler.ranking.personalize import LIBRARY_FEATURES
S=Path(sys.argv[1]); R=[json.loads(x) for x in np.load(S/"emb.npz")["meta"]]
d=pd.DataFrame([{**{k:json.loads(r[4]).get(k) for k in LIBRARY_FEATURES},"shoot":r[0],"y":int(r[2] or 0),"burst":r[3]} for r in R])
F=d[LIBRARY_FEATURES].astype(float).fillna(0).values; F=(F-F.mean(0))/(F.std(0)+1e-9)
B={}
for k,(s,b) in enumerate(zip(d.shoot,d.burst)):
    if b: B.setdefault((s,b),[]).append(k)
mixed={k:np.array(v) for k,v in B.items() if 0<d.y.values[v].sum()<len(v)}
shoots=sorted(set(d.shoot)); y=d.y.values
pairs={s:[] for s in shoots}
for (s,b),v in mixed.items():
    for a in v[y[v]==1]:
        for r in v[y[v]==0]: pairs[s].append(F[a]-F[r])
print("pairs per shoot:",{s[:8]:len(p) for s,p in pairs.items()})
for n in range(1,6):
    hits=[];npairs=[]
    for test in shoots:
        others=[s for s in shoots if s!=test]
        for combo in itertools.combinations(others,n):
            P=np.array([p for s in combo for p in pairs[s]])
            if len(P)<5: continue
            m=LogisticRegression(C=0.1,max_iter=2000,fit_intercept=False).fit(np.vstack([P,-P]),[1]*len(P)+[0]*len(P))
            h=t=0
            for (s,b),v in mixed.items():
                if s!=test or y[v].sum()!=1: continue
                t+=1; h+=y[v[np.argmax(F[v]@m.coef_[0])]]
            hits.append(h/t); npairs.append(len(P))
    print(f"trained on {n} shoot(s): avg {np.mean(npairs):5.0f} choices -> kept frame first {np.mean(hits):.1%} (random 41%)")
