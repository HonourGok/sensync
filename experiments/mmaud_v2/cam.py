import numpy as np, yaml, json
def load_cam(side="left"):
    import glob
    y=yaml.safe_load(open(glob.glob(f"data/calibration/fisheye/{side}/*.yaml")[0]))["cam0"]
    return dict(xi=y["intrinsics"][0],K=y["intrinsics"][1:],D=y["distortion_coeffs"],W=1280,H=960)
def project(P,c):
    """P: Nx3 in camera optical frame -> Nx2 pixels (omni + radtan), valid mask."""
    n=np.linalg.norm(P,axis=1,keepdims=True); Xs=P/n; z=Xs[:,2]+c["xi"]
    x=Xs[:,0]/z; y=Xs[:,1]/z; k1,k2,p1,p2=c["D"]; r2=x*x+y*y; rad=1+k1*r2+k2*r2*r2
    xd=x*rad+2*p1*x*y+p2*(r2+2*x*x); yd=y*rad+p1*(r2+2*y*y)+2*p2*x*y
    fu,fv,cu,cv=c["K"]; u=fu*xd+cu; v=fv*yd+cv
    ok=(z>1e-6)&(u>=0)&(u<c["W"])&(v>=0)&(v<c["H"])
    return np.c_[u,v],ok
T_CR=np.array([0.0874105,0.004479,0.040177])   # CAD: camera = radar_export + t (export axes already optical)
