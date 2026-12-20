"""Stage 5: single-target tracking + where-will-it-go prediction (sensor-only inputs, Leica GT only for scoring).
State x = [p(3), v(3)] in the Leica frame, constant-velocity EKF. Measurements (asynchronous, processed in time order):
  radar 3D centroid (sensync-aligned time; sigma 0.25 m)  and  image pixel of the best CNN candidate (camera clock -> Leica clock;
  omni+radtan projection, sigma 3 px). Chi-square gates reject wrong detections. Modes: fusion / radar_only / image_only
  (bearing-only, initialised at 15 m) and radar time 'aligned' vs 'raw' (header stamps). CNN scores are leave-one-sequence-out."""
import json, numpy as np
from scipy.spatial.transform import Rotation as Rot
from cam import load_cam, project
from common import *
cam=load_cam(); CC=json.load(open("cam_calib.json")); AR=json.load(open("align_radar.json"))
def cam_pose(s):
    p=np.array(CC[s]["p"]); return Rot.from_rotvec(p[:3]).as_matrix(),p[3:6],p[6]
def h_pix(x,Rm,T): return project((Rm@x[:3]+T)[None],cam)[0][0]
def measurements(s, radar_time="aligned", img_thr=0.5):
    Rm,T,lag=cam_pose(s); M=[]
    r=np.load(f"radar_fus_{s}.npz"); d=np.load(f"radar_det_{s}.npz"); a=AR[s]["age"]
    g=d["c"]@np.array(a["R"]).T+np.array(a["t"])
    tr=r["tcam"]-lag if radar_time=="aligned" else d["t"]           # Leica clock
    for t,gg in zip(tr,g): M.append((t,"radar",gg))
    c=np.load(f"cand_{s}.npz"); L=json.load(open(f"lab_{s}.json")); p=np.load(f"pcnn_{s}.npy"); img=c["img"]
    o=np.lexsort((p,img)); last=np.r_[img[o][1:]!=img[o][:-1],True]; k=o[last]
    for j in k:
        if p[j]>=img_thr: M.append((L[img[j]]["t"]-lag,"image",c["pos"][j].astype(float)))
    M.sort(key=lambda m:m[0]); return M,(Rm,T,lag)
class EKF:
    def __init__(s,q): s.x=None; s.P=None; s.t=None; s.q=q
    def predict(s,t):
        dt=t-s.t
        if dt<=0: return
        F=np.eye(6); F[:3,3:]=np.eye(3)*dt; G=np.r_[np.eye(3)*dt*dt/2,np.eye(3)*dt]
        s.x=F@s.x; s.P=F@s.P@F.T+G@G.T*s.q**2; s.t=t
    def update(s,z,H,R,hx,gate):
        y=z-hx; S=H@s.P@H.T+R; d2=float(y@np.linalg.solve(S,y))
        if d2>gate: return False
        K=s.P@H.T@np.linalg.inv(S); s.x=s.x+K@y; I=np.eye(6)-K@H; s.P=I@s.P@I.T+K@R@K.T; s.P=(s.P+s.P.T)/2; return True
def run(s, mode="fusion", radar_time="aligned", q=2.0, sig_r=0.25, sig_px=3.0, init_range=15.0, sig_vr=0.5):
    M,(Rm,T,lag)=measurements(s,radar_time); f=EKF(q); out=[]; miss=0; last_r=-1e9
    for t,kind,z in M:
        if kind=="radar" and mode=="image_only": continue
        if kind=="image" and mode=="radar_only": continue
        if f.x is None:
            if kind=="radar": f.x=np.r_[z,0,0,0]; f.P=np.diag([0.3**2]*3+[3.0**2]*3); f.t=t
            elif mode=="image_only":                                 # bearing-only start: ray through the pixel at init_range
                best=None
                for r_ in np.linspace(3,30,271):
                    pass
                # invert projection numerically along the camera ray
                from scipy.optimize import least_squares
                X=least_squares(lambda v:h_pix(np.r_[v,0,0,0],Rm,T)-z,np.r_[0,0,init_range]).x
                ray=X-(-Rm.T@T); ray/=np.linalg.norm(ray); p0=-Rm.T@T+ray*init_range
                f.x=np.r_[p0,0,0,0]; f.P=np.diag([8.0**2]*3+[3.0**2]*3); f.t=t
            continue
        if t-f.t>3.0:                                                 # lost for >3 s: restart on next radar (image-only: keep coasting)
            if mode!="image_only": f.x=None; continue
        f.predict(t)
        if kind=="radar":
            ok=f.update(z,np.c_[np.eye(3),np.zeros((3,3))],np.eye(3)*sig_r**2,f.x[:3],16.3)
            if not ok and t-last_r>1.5:                               # long radar gap + disagreement: the bearing-only drift is wrong, re-anchor
                f.x[:3]=z; f.P[:3,:3]=np.eye(3)*sig_r**2; f.P[3:,3:]=np.eye(3)*2.0**2; ok=True
            if ok: last_r=t
        else:
            hx=h_pix(f.x,Rm,T); H=np.zeros((2,6)); e=1e-3
            for i in range(3):
                dx=np.zeros(6); dx[i]=e; H[:,i]=(h_pix(f.x+dx,Rm,T)-hx)/e
            ok=f.update(z,H,np.eye(2)*sig_px**2,hx,13.8)
            if ok and t-last_r>0.5 and mode=="fusion":                # range is unobservable from bearings: pseudo-measure radial speed ~ 0
                c0=-Rm.T@T; u=f.x[:3]-c0; u/=np.linalg.norm(u); Hr=np.r_[np.zeros(3),u][None]
                f.update(np.zeros(1),Hr,np.eye(1)*sig_vr**2,Hr@f.x,1e9)
        miss+=not ok
        out.append((t,*f.x,*np.sqrt(np.abs(np.diag(f.P)[:3])),kind=="radar",ok))
    return np.array(out,float),miss
