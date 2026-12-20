"""Radar candidates for a learned 'drone or clutter' decision. Same front end as sensync.detect_scans (cm-rounded unique points, static
voxels removed, single-link clusters r=1 m) but ALL clusters with >=2 points are kept (the baseline keeps only the largest, >=3 points).
Label: cluster centroid (Leica frame) within 0.5 m of the GT trajectory in [t-4 s, t+0.5 s] (the enhanced cloud lags up to ~3.5 s)."""
import sys, json, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,"/home/claude/sensync"); sys.path.insert(0,"/home/claude/mmaud_fusion"); sys.path.insert(0,"/home/claude/v2fusion")
from sensync.detect import _static_voxels, _point_ages
NPT=32
def clusters(u,r=1.0):
    pairs=cKDTree(u).query_pairs(r,output_type="ndarray"); parent=np.arange(len(u))
    def find(a):
        while parent[a]!=a: parent[a]=parent[parent[a]]; a=parent[a]
        return a
    for a,b in pairs: parent[find(a)]=find(b)
    return np.array([find(a) for a in range(len(u))])
def build(name, ts, scans, chans, R, t, Tg, G, gt_at):
    """scans: list of (n,3) export-frame points (unique, rounded); chans: list of (n,k) per-point channels or None."""
    stat=_static_voxels(scans,0.4,"blocks",0.08,10,6); tree=cKDTree(stat) if len(stat) else None
    ages=_point_ages(scans,ts); same=[False]+[len(scans[i])==len(scans[i-1]) and np.array_equal(scans[i],scans[i-1]) for i in range(1,len(scans))]
    F,P,Y,S,BASE,TT,CEN=[],[],[],[],[],[],[]; prev_c=np.zeros((0,3)); si_out=0
    for si,(tt,u) in enumerate(zip(ts,scans)):
        if same[si] or len(u)==0: continue
        a=ages[si]; ch=chans[si] if chans is not None else None
        dstat=tree.query(u)[0] if tree is not None else np.full(len(u),99.0); keep=dstat>0.6
        u,a,dstat=u[keep],a[keep],dstat[keep]; ch=ch[keep] if ch is not None else None
        if len(u)<2: prev_c=np.zeros((0,3)); continue
        roots=clusters(u); ur,cnt=np.unique(roots,return_counts=True); big=ur[cnt.argmax()] if cnt.max()>=3 else -1
        cur=[]
        for rt,c in zip(ur,cnt):
            if c<2: continue
            m=roots==rt; q=u[m]; cen=q.mean(0); rng=np.linalg.norm(cen)
            dprev=np.linalg.norm(prev_c-cen,axis=1).min() if len(prev_c) else 99.0
            f=[c,rng,np.degrees(np.arctan2(cen[0],cen[2])),np.degrees(np.arctan2(-cen[1],np.hypot(cen[0],cen[2]))),*q.std(0),*np.ptp(q,0),
               np.median(a[m]),a[m].std(),a[m].max(),dstat[m].min(),np.median(dstat[m]),dprev,len(ur),c/cnt.max(),int(rt==big)]
            if ch is not None: f+=[*np.nanmean(ch[m],0),*np.nanstd(ch[m],0),*np.nanmax(ch[m],0),*np.nanmin(ch[m],0)]
            g=cen@R.T+t; w=(Tg>=tt-4.0)&(Tg<=tt+0.5)
            y=int(w.any() and np.linalg.norm(G[w]-g,axis=1).min()<0.5)
            pts=np.c_[q-cen,a[m][:,None]] if ch is None else np.c_[q-cen,a[m][:,None],ch[m]]
            idx=np.random.default_rng(si).choice(len(pts),NPT,replace=len(pts)<NPT); P.append(pts[idx].astype(np.float32))
            F.append(f); Y.append(y); S.append(si_out); BASE.append(int(rt==big)); TT.append(tt); CEN.append(g); cur.append(cen)
        prev_c=np.array(cur).reshape(-1,3); si_out+=1
    F=np.array(F,np.float32); np.savez_compressed(f"rc_{name}.npz",F=F,P=np.array(P),y=np.array(Y),scan=np.array(S),base=np.array(BASE),t=np.array(TT),g=np.array(CEN),n_scans=si_out)
    Y=np.array(Y); B=np.array(BASE); S=np.array(S); det=len(np.unique(S[Y==1]))
    print(name,"scans",si_out,"clusters",len(Y),"pos",Y.sum(),"scans with a drone cluster",det,"| baseline: emitted",B.sum(),"true",(B&Y).sum(),"precision %.3f"%((B&Y).sum()/max(B.sum(),1)),flush=True)
def v1(s):
    import common as C
    A=json.load(open("/home/claude/mmaud_fusion/align_radar.json"))[s]["age"]
    tr,Rs=C.load_dir(s,"radar_enhance_pcl"); Tg,G=C.load_gt(s)
    scans=[np.unique(np.round(r.reshape(-1,3),2),axis=0) for r in Rs]
    build("V1_"+s,tr,scans,None,np.array(A["R"]),np.array(A["t"]),Tg,G,C.gt_at)
def v2(s):
    import v2common as V
    q=np.load(f"/home/claude/v2fusion/radar_fus_{s}.npz"); ts,R,CH=V.load_radar(s); Tg,G=V.load_gt(s); scans,chans=[],[]
    for r,ch in zip(R,CH):
        u,i=np.unique(np.round(r,2),axis=0,return_index=True); scans.append(u)
        chans.append(np.c_[np.abs(ch["Doppler"][i]),ch["Power"][i],ch["Range"][i]] if "Doppler" in ch else np.full((len(u),3),np.nan))
    build("V2_"+s,ts,scans,chans,q["Rr"],q["tr"],Tg,G,V.gt_at)
if __name__=="__main__":
    import os
    for s in sys.argv[2:]:
        if sys.argv[1]=="v1": os.chdir("/home/claude/mmaud_fusion"); v1(s)
        else: os.chdir("/home/claude/v2fusion"); v2(s)
        os.chdir("/home/claude/radar_learn")
