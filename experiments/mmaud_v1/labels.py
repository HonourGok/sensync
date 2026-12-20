"""Stage 2: project Leica GT into the left fisheye image via (Leica->radar rigid fit) + CAD radar->camera; measure label error against
the darkest compact blob near the projection (black-hat), on held-out (odd) 10 s blocks."""
import json, os, sys, glob, cv2, numpy as np
from cam import load_cam, project, T_CR
from common import *
A=json.load(open("align_radar.json")); cam=load_cam()
K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21))
def cam_xyz(s,g):
    a=A[s]["age"]; R=np.array(a["R"]); t=np.array(a["t"]); return (g-t)@R+T_CR      # det = R^T (gt - t); export axes = optical
def blob_near(gray,uv,r=60):
    u,v=int(uv[0]),int(uv[1]); x0,y0=max(u-r,0),max(v-r,0); x1,y1=min(u+r,1280),min(v+r,960)
    if x1-x0<10 or y1-y0<10: return None
    bh=cv2.morphologyEx(gray[y0:y1,x0:x1],cv2.MORPH_BLACKHAT,K); m=bh.max()
    if m<25: return None
    yy,xx=np.unravel_index(bh.argmax(),bh.shape); return (int(x0+xx),int(y0+yy),float(m))
def run(s, max_img=None):
    Tg,G=load_gt(s); ims=sorted(glob.glob(f"imgL/{s}/*.jpg"))[:max_img]; rows=[]
    for p in ims:
        ti=float(os.path.basename(p)[:-4]); g,ok=gt_at(Tg,G,np.array([ti]))
        if not ok[0]: continue
        Pc=cam_xyz(s,g); uv,vis=project(Pc,cam)
        rng=float(np.linalg.norm(Pc)); rec=dict(t=ti,u=float(uv[0,0]),v=float(uv[0,1]),vis=bool(vis[0]),range=rng,block=int((ti-Tg[0])//10)%2)
        if vis[0]:
            b=blob_near(cv2.imread(p,cv2.IMREAD_GRAYSCALE),uv[0])
            if b: rec.update(bu=b[0],bv=b[1],bh=b[2],err=float(np.hypot(b[0]-uv[0,0],b[1]-uv[0,1])))
        rows.append(rec)
    return rows
if __name__=="__main__":
    out={}
    for s in sys.argv[1:] or SEQS:
        rows=run(s); out[s]=rows; e=np.array([r["err"] for r in rows if "err" in r])
        print(s,"imgs",len(rows),"visible",sum(r["vis"] for r in rows),"blob found",len(e),"err px pct 25/50/75/90",np.percentile(e,[25,50,75,90]).round(1) if len(e) else None,flush=True)
        json.dump(rows,open(f"labels_{s}.json","w"))
