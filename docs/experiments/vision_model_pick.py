"""Ask a local vision model which frame of each burst a photographer would keep."""
import json,sys,re,time,random
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from culler.engine.io.preview import open_raw_embedded_image
from culler.cull.moments import natural_key
S=Path(sys.argv[1]); LIMIT=int(sys.argv[2]); ORDER=sys.argv[3]  # "fwd" or "rev"
OUT=S/f"vlm_{ORDER}.jsonl"; D=Path("/Volumes/ARSB 1TB/test_datasets"); CACHE=S/"vlm_imgs"; CACHE.mkdir(exist_ok=True)
R=[json.loads(x) for x in np.load(S/"emb.npz")["meta"]]
B={}
for i,r in enumerate(R):
    if r[3]: B.setdefault((r[0],r[3]),[]).append(i)
bursts=[(k,sorted(v,key=lambda i:natural_key(R[i][1]))) for k,v in B.items() if len(v)>1 and sum(int(R[i][2] or 0) for i in v)==1]
random.Random(0).shuffle(bursts); bursts=bursts[:LIMIT]
done={json.loads(l)["burst"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
idx={}
for sh in {k[0] for k,_ in bursts}:
    for p in (D/sh).rglob("*"):
        if p.is_file() and not p.name.startswith("."): idx.setdefault((sh,p.name),p); idx[(sh,f"{p.parent.name}__{p.name}")]=p
def image(i):
    out=CACHE/f"{i}.jpg"
    if not out.exists():
        p=idx[(R[i][0],R[i][1])]
        img=open_raw_embedded_image(p) if p.suffix.lower() in(".arw",".dng",".cr2",".nef",".cr3") else ImageOps.exif_transpose(Image.open(p))
        img=img.convert("RGB"); img.thumbnail((896,896)); img.save(out,quality=90)
    return str(out)
PROMPT=("These {n} photos are frames of the same moment from a photo shoot, numbered 1 to {n} in the order shown. "
        "A professional photographer will keep exactly one of them. Judge like a photographer: the subject's expression "
        "(natural, flattering, not mid-blink or mid-word), eyes, pose and hands, timing of the moment, and focus. "
        "Which number would they keep? Reply with only the number.")
model,processor=load("mlx-community/Qwen3-VL-8B-Instruct-4bit")
with OUT.open("a") as f:
    for n,((sh,b),v) in enumerate(bursts):
        key=f"{sh}|{b}"
        if key in done: continue
        order=v if ORDER=="fwd" else v[::-1]
        order=order[:8]
        paths=[image(i) for i in order]
        prompt=apply_chat_template(processor,model.config,PROMPT.format(n=len(paths)),num_images=len(paths))
        t=time.time(); out=generate(model,processor,prompt,image=paths,max_tokens=5,temperature=0.0,verbose=False)
        text=out.text if hasattr(out,"text") else str(out)
        m=re.search(r"\d+",text); pick=int(m.group())-1 if m else -1
        chosen=order[pick] if 0<=pick<len(order) else None
        rec={"burst":key,"shoot":sh,"frames":len(v),"shown":len(order),"pick":pick,"answer":text.strip(),
             "hit":bool(chosen is not None and int(R[chosen][2] or 0)),"kept_in_shown":any(int(R[i][2] or 0) for i in order),"secs":round(time.time()-t,1)}
        f.write(json.dumps(rec)+"\n"); f.flush()
        print(n,rec["hit"],rec["answer"],rec["secs"],flush=True)
