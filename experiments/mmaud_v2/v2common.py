import numpy as np, os, glob
V2="/home/claude/mmaud/v2"; SESS=["m300s1","m300s2","m30s1","m30s2","p4s1","p4s2"]; CLS={"m300":0,"m30":1,"p4":2}
def cls_of(s): return CLS[s.rstrip("12").rstrip("s")]
def load_gt(s):
    G=np.load(f"{V2}/{s}/gt.npy"); o=np.argsort(G[:,0]); G=G[o]; return G[:,0],G[:,2:5]
def gt_at(Tg,G,t,maxgap=0.5):
    i=np.clip(np.searchsorted(Tg,t),1,len(Tg)-1); gap=Tg[i]-Tg[i-1]
    ok=(t>=Tg[0])&(t<=Tg[-1])&(gap<maxgap); w=np.clip((t-Tg[i-1])/np.maximum(gap,1e-9),0,1)[:,None]
    return (1-w)*G[i-1]+w*G[i], ok
EXPORT=np.array([[0,-1,0],[0,0,-1],[1,0,0.]])   # raw radar (x fwd, y left, z up) -> optical-like export axes, as in V1
def load_radar(s, topic="radar_enhanced_pcl"):
    R=np.load(f"{V2}/{s}/{topic}.npy",allow_pickle=True); R=sorted(R,key=lambda r:r[0])
    return np.array([r[0] for r in R]), [ (r[2].astype(float)@EXPORT.T) for r in R ], [r[3] for r in R]
def images(s): return sorted(glob.glob(f"{V2}/{s}/img/*.jpg"))
