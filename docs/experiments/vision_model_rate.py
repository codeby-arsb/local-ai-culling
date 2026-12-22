"""Rate each burst photo alone (no position bias), then pick the best of each burst."""
import json,sys,re
from collections import defaultdict
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import prepare_inputs
S=Path(sys.argv[1]); OUT=S/"vlm_rate.jsonl"; C=S/"vlm_imgs"
R=[json.loads(x) for x in np.load(S/"emb.npz")["meta"]]
B=defaultdict(list)
for i,r in enumerate(R):
    if r[3]: B[(r[0],r[3])].append(i)
need=sorted({i for v in B.values() if len(v)>1 and sum(int(R[j][2] or 0) for j in v)==1 for i in v})
done={json.loads(l)["i"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
PROMPT=("You are a professional photographer culling a shoot. Rate this frame from 1 to 9 as a keeper: "
        "flattering natural expression, eyes, pose and hands, timing, focus. Reply with only the digit.")
model,processor=load("mlx-community/Qwen3-VL-8B-Instruct-4bit")
tok=processor.tokenizer
digits=[tok.encode(str(k),add_special_tokens=False)[0] for k in range(1,10)]
prompt=apply_chat_template(processor,model.config,PROMPT,num_images=1)
with OUT.open("a") as f:
    for n,i in enumerate(need):
        if i in done: continue
        inp=prepare_inputs(processor,images=[str(C/f"{i}.jpg")],prompts=[prompt])
        kw={k:v for k,v in inp.items() if k not in("input_ids","pixel_values","attention_mask")}
        out=model(inp["input_ids"],pixel_values=inp["pixel_values"],mask=inp.get("attention_mask"),**kw)
        logits=(out.logits if hasattr(out,"logits") else out)[0,-1]
        p=mx.softmax(logits[mx.array(digits)].astype(mx.float32)); p=np.array(p)
        score=float((p*np.arange(1,10)).sum())  # expected rating: finer than the top digit
        f.write(json.dumps({"i":i,"score":round(score,4)})+"\n"); f.flush()
        if n%50==0: print(n,len(need),round(score,2),flush=True)
