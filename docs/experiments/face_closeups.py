"""CLIP description of the main face crop, for every photo in a multi-frame burst."""
import io,json,sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch, cv2
from PIL import Image, ImageOps
from safetensors.torch import load_file
from culler.ai import aesthetic as A
from culler.ai.faces import get_face_detector, detect_faces_yunet
from culler.engine.io.preview import open_raw_embedded_image
S=Path(sys.argv[1]); D=Path("/Volumes/ARSB 1TB/test_datasets")
z=np.load(S/"emb.npz"); R=[json.loads(x) for x in z["meta"]]
cnt=Counter((r[0],r[3]) for r in R if r[3])
want=[i for i,r in enumerate(R) if r[3] and cnt[(r[0],r[3])]>1]
print("photos in multi-frame bursts:",len(want),flush=True)
idx={}
for sh in {R[i][0] for i in want}:
    for p in (D/sh).rglob("*"):
        if p.is_file() and not p.name.startswith("."): idx.setdefault((sh,p.name),p); idx[(sh,f"{p.parent.name}__{p.name}")]=p
def load(i):
    r=R[i]; p=idx.get((r[0],r[1]))
    if p is None: return None
    try:
        if p.suffix.lower() in(".arw",".dng",".cr2",".nef",".cr3"): img=open_raw_embedded_image(p)
        else: img=ImageOps.exif_transpose(Image.open(p))
        img=img.convert("RGB"); img.thumbnail((2400,2400))
        return np.asarray(img)
    except Exception as e:
        return None
det=get_face_detector(0.7)
def crops(i):
    a=load(i)
    if a is None: return None,0
    bgr=cv2.cvtColor(a,cv2.COLOR_RGB2BGR); f=detect_faces_yunet(bgr,det,0.7,1280)
    if not f: return None,0
    x,y,w,h=f[0]["box"]; m=0.35; side=max(w,h)*(1+2*m); cx,cy=x+w/2,y+h/2
    x1,y1=int(max(0,cx-side/2)),int(max(0,cy-side/2)); x2,y2=int(min(a.shape[1],cx+side/2)),int(min(a.shape[0],cy+side/2))
    c=Image.fromarray(a[y1:y2,x1:x2]).resize((A.INPUT_SIZE,A.INPUT_SIZE),Image.Resampling.BICUBIC)
    arr=(np.asarray(c,dtype=np.float32)/255.0-A._MEAN)/A._STD
    return arr.transpose(2,0,1),len(f)
m=A._build_model(); m.load_state_dict({k:v.to(torch.float16) for k,v in load_file(str(A.ensure_weights())).items()},strict=True,assign=True); m=m.to("mps").eval()
FE=np.full((len(R),768),np.nan,np.float32); NF=np.zeros(len(R),np.int16)
with ThreadPoolExecutor(1) as ex, torch.inference_mode():  # detector is not thread safe
    for b in range(0,len(want),16):
        chunk=want[b:b+16]; L=list(map(crops,chunk))
        for i,(c,n) in zip(chunk,L): NF[i]=n
        g=[(i,c) for i,(c,n) in zip(chunk,L) if c is not None]
        if g: FE[[i for i,_ in g]]=m(torch.from_numpy(np.stack([c for _,c in g])).to("mps",torch.float16))[1].float().cpu().numpy()
        if b%320==0: print(b,flush=True)
np.savez(S/"face_emb.npz",FE=FE,NF=NF); print("done; with a face:",int((~np.isnan(FE[:,0])).sum()))
