"""Run the trained drone detector + image tracker on a folder of frames (static, upward-looking camera; file names = timestamps in s).
Output: detections.csv (per frame: best candidate, score, tracked position, velocity px/s, position predicted 1 s ahead) and demo.mp4.
Usage: python run_model.py <frames_dir> [--thr 0.5] [--max N]"""
import sys, glob, os, argparse, csv, numpy as np, cv2, torch
import candidates as C
from cnn import Net, predict
ap=argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("--thr",type=float,default=0.5); ap.add_argument("--max",type=int,default=0)
ap.add_argument("--out",default="."); a=ap.parse_args()
ims=sorted(glob.glob(os.path.join(a.frames,"*.jpg"))+glob.glob(os.path.join(a.frames,"*.png")),key=lambda p:float(os.path.basename(p).rsplit(".",1)[0]))
if a.max: ims=ims[:a.max]
m=Net(4,2); m.load_state_dict(torch.load(os.path.join(os.path.dirname(__file__) or ".","drone_cnn.pt"))); m.eval()
C.BG=C.static_bg(ims[::max(len(ims)//60,1)])
class KF:                                   # constant-velocity Kalman filter in the image (px), chi-square gate, 3 s track timeout
    def __init__(s,q=150.0,r=3.0): s.x=None; s.q=q; s.r=r; s.last=-1e9
    def step(s,t,z):
        if s.x is not None:
            dt=t-s.t; F=np.eye(4); F[:2,2:]=np.eye(2)*dt; G=np.r_[np.eye(2)*dt*dt/2,np.eye(2)*dt]; s.x=F@s.x; s.P=F@s.P@F.T+G@G.T*s.q**2; s.t=t
        if z is None: return
        if s.x is None or t-s.last>3.0: s.x=np.r_[z,0,0]; s.P=np.diag([9,9,4e4,4e4]); s.t=t; s.last=t; return
        H=np.c_[np.eye(2),np.zeros((2,2))]; y=z-s.x[:2]; S=H@s.P@H.T+np.eye(2)*s.r**2
        if y@np.linalg.solve(S,y)>13.8: return
        K=s.P@H.T@np.linalg.inv(S); s.x=s.x+K@y; s.P=(np.eye(4)-K@H)@s.P; s.last=t
kf=KF(); prev=None; rows=[]; os.makedirs(a.out,exist_ok=True)
vw=cv2.VideoWriter(os.path.join(a.out,"demo.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),8,(1280,960))
for p in ims:
    t=float(os.path.basename(p).rsplit(".",1)[0]); im=cv2.imread(p)[:, :1280]
    x,y,g,bh,df=C.cands(im,prev); prev=g; z=None; sc=0.0
    if len(x):
        _,cr=C.feats(im,g,bh,df,x,y); pr=predict(m,cr)[:,1]; j=int(pr.argmax()); sc=float(pr[j])
        if sc>=a.thr: z=np.array([x[j],y[j]],float)
    kf.step(t,z); alive=kf.x is not None and t-kf.last<=3.0
    r=dict(t=t,det_u=z[0] if z is not None else "",det_v=z[1] if z is not None else "",score=round(sc,3))
    if alive:
        u,v,du,dv=kf.x; r.update(trk_u=round(u,1),trk_v=round(v,1),vel_px_s=round(float(np.hypot(du,dv)),1),pred1s_u=round(u+du,1),pred1s_v=round(v+dv,1))
        cv2.circle(im,(int(u),int(v)),16,(0,255,0),2); cv2.arrowedLine(im,(int(u),int(v)),(int(u+du),int(v+dv)),(0,165,255),2,tipLength=0.2)
    if z is not None: cv2.drawMarker(im,(int(z[0]),int(z[1])),(0,0,255),cv2.MARKER_TILTED_CROSS,14,2)
    cv2.putText(im,f"t={t:.2f}  p={sc:.2f}",(20,40),0,1.0,(255,255,255),2); vw.write(im); rows.append(r)
vw.release()
keys=["t","det_u","det_v","score","trk_u","trk_v","vel_px_s","pred1s_u","pred1s_v"]
with open(os.path.join(a.out,"detections.csv"),"w",newline="") as f: w=csv.DictWriter(f,keys); w.writeheader(); w.writerows(rows)
print("frames",len(rows),"with detection",sum(r["det_u"]!="" for r in rows),"tracked",sum("trk_u" in r for r in rows))
