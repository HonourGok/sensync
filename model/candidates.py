"""Image candidates (no GT): local maxima of the black-hat response inside the fisheye circle, top N per image.
Saves per sequence: candidate positions, 32x32 colour crops (for the CNN), hand features, label (match to projected GT)."""
import json, sys, cv2, numpy as np
K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)); CX,CY,RAD=615,507,490; N=60; R=16
BG=None   # per-sequence static black-hat (median over frames): fixed scene structure (walls, windows) is removed like radar clutter
def blackhat(g): return cv2.GaussianBlur(cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,K),(3,3),0)
def static_bg(paths):
    return np.median(np.stack([blackhat(cv2.imread(p,cv2.IMREAD_GRAYSCALE)) for p in paths]),axis=0).astype(np.uint8)
def cands(im, prev=None):
    """black-hat maxima (dark compact blobs) + frame-difference maxima (the camera is static, the drone moves)."""
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); bh=cv2.subtract(blackhat(g),cv2.add(BG,4))
    df=cv2.GaussianBlur(cv2.absdiff(g,prev),(5,5),0) if prev is not None else np.zeros_like(g)
    yy,xx=np.mgrid[0:960,0:1280]; mask=((xx-CX)**2+(yy-CY)**2<RAD**2)
    mx=(bh==cv2.dilate(bh,np.ones((15,15),np.uint8)))&(bh>=12)&mask
    ys,xs=np.nonzero(mx); o=np.argsort(-bh[ys,xs])[:N]; xs,ys=xs[o],ys[o]
    md=(df==cv2.dilate(df,np.ones((15,15),np.uint8)))&(df>=8)&mask; dy,dx=np.nonzero(md); o=np.argsort(-df[dy,dx])[:20]
    if len(o):
        P=np.r_[np.c_[xs,ys],np.c_[dx[o],dy[o]]]; keep=[]
        for i,p in enumerate(P):
            if all(np.hypot(*(p-P[j]))>6 for j in keep): keep.append(i)
        xs,ys=P[keep,0],P[keep,1]
    return xs,ys,g,bh,df
def feats(im,g,bh,df,x,y):
    pad=lambda a:cv2.copyMakeBorder(a,R,R,R,R,cv2.BORDER_REFLECT)
    gi,bi,ci,di=pad(g),pad(bh),pad(im),pad(df); F,Cr=[],[]
    for u,v in zip(x,y):
        pg=gi[v:v+2*R,u:u+2*R].astype(np.float32); pb=bi[v:v+2*R,u:u+2*R].astype(np.float32)
        c9=pg[R-4:R+5,R-4:R+5]; ring=np.r_[pg[0],pg[-1],pg[:,0],pg[:,-1]]
        F.append(np.r_[pb[R-4:R+5:2,R-4:R+5:2].ravel(),(c9-ring.mean()).ravel()[::2],[bh[v,u],g[v,u],ring.mean(),ring.std(),pg.std(),
                 (pb>bh[v,u]/2).sum(),np.hypot(u-CX,v-CY),df[v,u],di[v+R-5:v+R+6,u+R-5:u+R+6].max(),di[v:v+2*R,u:u+2*R].mean()]])
        Cr.append(np.dstack([ci[v:v+2*R,u:u+2*R],di[v:v+2*R,u:u+2*R]]))
    return np.array(F,np.float32),np.array(Cr,np.uint8)
def run(s):
    global BG
    L=json.load(open(f"lab_{s}.json")); P,F,C,Y,I=[],[],[],[],[]
    BG=static_bg([f"imgL/{s}/{l['img']}" for l in L[::max(len(L)//60,1)]])
    prev=None
    for i,l in enumerate(L):
        im=cv2.imread(f"imgL/{s}/{l['img']}"); x,y,g,bh,df=cands(im,prev); prev=g; f,c=feats(im,g,bh,df,x,y)
        d=np.hypot(x-l["u"],y-l["v"]) if l["vis"] else np.full(len(x),1e9)
        y_=np.zeros(len(x),int)
        if len(d) and d.min()<max(6,l["size"]/2): y_[d.argmin()]=1
        P.append(np.c_[x,y]); F.append(f); C.append(c); Y.append(y_); I.append(np.full(len(x),i))
    np.savez_compressed(f"cand_{s}.npz",pos=np.concatenate(P),F=np.concatenate(F),crops=np.concatenate(C),y=np.concatenate(Y),img=np.concatenate(I))
    Y=np.concatenate(Y); nv=sum(l["vis"] for l in L); print(s,"cands",len(Y),"pos",Y.sum(),"visible labels",nv,"cand recall",round(Y.sum()/max(nv,1),3),flush=True)
if __name__=="__main__":
    for s in sys.argv[1:]: run(s)
