import os, numpy as np
D="data/V1/filesystem_format"; SEQS=["Avata","M300","Mavic2","Mavic3","Pham4"]
CALIB_FRAC=0.4   # first 40% of each sequence: calibration (spatial fit, lag); rest: evaluation
def load_dir(s,m):
    d=f"{D}/{s}/{m}"; fs=sorted(os.listdir(d),key=lambda f:float(f[:-4]))
    return np.array([float(f[:-4]) for f in fs]), [np.load(f"{d}/{f}") for f in fs]
def load_gt(s):
    t,G=load_dir(s,"ground_truth"); return t,np.array([g.ravel()[:3] for g in G])
def gt_at(Tg,G,t,maxgap=0.5):
    i=np.clip(np.searchsorted(Tg,t),1,len(Tg)-1); gap=Tg[i]-Tg[i-1]
    ok=(t>=Tg[0])&(t<=Tg[-1])&(gap<maxgap); w=np.clip((t-Tg[i-1])/gap,0,1)[:,None]
    return (1-w)*G[i-1]+w*G[i], ok
