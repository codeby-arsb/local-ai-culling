"""Replay each shoot: the model guesses each moment on its own, is compared with the
photographer's real keeps, then corrected with them before the next moment."""
import json; import sys; import random; import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pathlib import Path
from culler.ranking.personalize import fit_model,LIBRARY_FEATURES,FEATURE_NAMES
from culler.cull.moments import natural_key
from culler.cull.predict import Guesser,learning_features
from culler.ranking.content import content_scores
z=np.load(Path(sys.argv[1])/"emb.npz"); R=[json.loads(x) for x in z["meta"]]
d=pd.DataFrame([{**{k:json.loads(r[4]).get(k) for k in LIBRARY_FEATURES},"shoot":r[0],"fn":r[1],"y":int(r[2] or 0),"burst":r[3] or r[1]} for r in R])
E=z["E"].astype(float); sh=d.shoot.values; Y=d.y.values
def zs(v):
    return (v-v.mean())/(v.std()+1e-9)
names={"a5b982fd":"SAM","fc55b3a6":"attire_show","7a165040":"jalsa","db004fe9":"ooty","8c9cb961":"admission","82ec09ab":"Genesis"}
RULE=sys.argv[2] if len(sys.argv)>2 else "both"
tot={}
for s0 in sorted(set(sh),key=lambda s:(sh==s).sum()):
    q=sh==s0; tr=~q
    i=np.where(q)[0]; i=i[np.argsort([natural_key(f) for f in d.fn.values[i]], kind="stable")] if False else i[sorted(range(q.sum()),key=lambda k:natural_key(d.fn.values[i[k]]))]
    fn=d.fn.values[i].tolist(); y=dict(zip(fn,Y[i]))
    base=zs(fit_model(d[tr],d.y[tr],LIBRARY_FEATURES).score(d.iloc[i]))
    cs=content_scores(fn,E[i],E[tr],Y[tr],sh[tr].tolist()); base=base+zs(np.array([cs[f] for f in fn]))
    g=Guesser(fn,dict(zip(fn,base)),learning_features(E[i],d.iloc[i][FEATURE_NAMES].astype(float).values),float(Y[tr].mean()))
    groups=[]
    for f,b in zip(fn,d.burst.values[i]):
        if groups and groups[-1][0]==b: groups[-1][1].append(f)
        else: groups.append([b,[f]])
    groups=[m for _,m in groups]
    res={k:[0,0,0,0] for k in ("model, no correction","model, corrected","random","keep none")}  # exact, guessed keeps, right keeps, real keeps
    thirds={k:[[0,0] for _ in range(3)] for k in res}
    dec={}; cache={"n":-1}
    frozen=g.guess({})
    for gi,m in enumerate(groups):
        if gi%3==0: cur=g.guess(dec)
        real={f for f in m if y[f]}
        k=round(len(m)*0.0)
        guesses={
          "model, no correction":{f for f in m if frozen[f]["good"]},
          "model, corrected":{f for f in m if cur[f]["good"]},
          "random":{f for f in m if random.random()<Y[tr].mean()},
          "keep none":set()}
        t=min(2,gi*3//len(groups))
        for k,gs in guesses.items():
            r=res[k]; r[0]+=gs==real; r[1]+=len(gs); r[2]+=len(gs&real); r[3]+=len(real)
            thirds[k][t][0]+=gs==real; thirds[k][t][1]+=1
        for f in m: dec[f]="KEEP" if y[f] else "REJECT"
    n=len(groups)
    print(f"\n{names.get(s0[:8],s0)}: {len(fn)} photos, {n} moments, {sum(Y[i])} keeps")
    for k,r in res.items():
        th=" → ".join(f"{a/b:.0%}" for a,b in thirds[k])
        print(f"  {k:22} moments matched {r[0]:4}/{n} ({r[0]/n:.0%}; by thirds {th}) | said good {r[1]:4}, of which yours {r[2]:4} ({r[2]/max(1,r[1]):.0%}) | found {r[2]/max(1,r[3]):.0%} of your keeps")
        T=tot.setdefault(k,[0,0,0,0,0]); T[0]+=r[0]; T[1]+=r[1]; T[2]+=r[2]; T[3]+=r[3]; T[4]+=n
print("\nALL SIX SHOOTS")
for k,T in tot.items(): print(f"  {k:22} moments matched {T[0]}/{T[4]} ({T[0]/T[4]:.0%}) | said good {T[1]}, yours {T[2]} ({T[2]/max(1,T[1]):.0%}) | found {T[2]/T[3]:.0%} of your {T[3]} keeps")
