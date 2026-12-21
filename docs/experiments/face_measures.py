"""Full-resolution face measurements for every photo in a multi-frame burst."""
import json,sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageOps
from culler.ai.faces import get_face_detector, detect_faces_yunet
from culler.engine.io.preview import open_raw_embedded_image
S=Path(sys.argv[1]); D=Path("/Volumes/ARSB 1TB/test_datasets")
R=[json.loads(x) for x in np.load(S/"emb.npz")["meta"]]
cnt=Counter((r[0],r[3]) for r in R if r[3])
want=[i for i,r in enumerate(R) if r[3] and cnt[(r[0],r[3])]>1]
idx={}
for sh in {R[i][0] for i in want}:
    for p in (D/sh).rglob("*"):
        if p.is_file() and not p.name.startswith("."): idx.setdefault((sh,p.name),p); idx[(sh,f"{p.parent.name}__{p.name}")]=p
def load(i):
    r=R[i]; p=idx.get((r[0],r[1]))
    if p is None: return None
    try:
        img=open_raw_embedded_image(p) if p.suffix.lower() in(".arw",".dng",".cr2",".nef",".cr3") else ImageOps.exif_transpose(Image.open(p))
        return cv2.cvtColor(np.asarray(img.convert("RGB")),cv2.COLOR_RGB2BGR)
    except Exception: return None
def sharp(g):
    if g.size==0: return np.nan
    g=cv2.resize(g,(256,int(256*g.shape[0]/max(1,g.shape[1]))),interpolation=cv2.INTER_AREA)  # same scale for every face
    return float(cv2.Laplacian(g,cv2.CV_64F).var())
det=get_face_detector(0.7)
NAMES=["face_sharp","eye_sharp","face_bright","face_contrast","face_area","face_cx","face_cy","n_faces","img_sharp"]
M=np.full((len(R),len(NAMES)),np.nan,np.float32)
with ThreadPoolExecutor(4) as ex:
    def batches():
        for b in range(0,len(want),8):
            yield from zip(want[b:b+8],ex.map(load,want[b:b+8]))
    for n,(i,bgr) in enumerate(batches()):
        if bgr is None: continue
        h,w=bgr.shape[:2]; gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        small=cv2.resize(gray,(1024,int(1024*h/w)),interpolation=cv2.INTER_AREA); img_sharp=float(cv2.Laplacian(small,cv2.CV_64F).var())
        f=detect_faces_yunet(bgr,det,0.7,1280)
        if not f: M[i]=[np.nan]*7+[0,img_sharp]; continue
        x,y,bw,bh=[int(v) for v in f[0]["box"]]; face=gray[y:y+bh,x:x+bw]; eyes=gray[y+int(bh*.2):y+int(bh*.55),x:x+bw]
        M[i]=[sharp(face),sharp(eyes),float(face.mean()),float(face.std()),bw*bh/(w*h),(x+bw/2)/w,(y+bh/2)/h,len(f),img_sharp]
        if n%300==0: print(n,len(want),flush=True)
np.savez(S/"face_sharp.npz",M=M,names=NAMES); print("done",int((~np.isnan(M[:,0])).sum()),flush=True)
