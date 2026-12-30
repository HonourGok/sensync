import glob,os,json,numpy as np,cv2,collections
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1)
O=__import__('os').environ.get('AVID_DIR','/tmp/avid')+'/d/'
def grad(g):
    g=cv2.GaussianBlur(g.astype(np.float32),(0,0),1.2); m=np.hypot(cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1)); return np.minimum(m,np.percentile(m,97))
def blob(g,box):
    # centroid of contrast against local background, window 2.5x box
    x,y,w,h=box; r=max(w,h)*1.1+4; x0,x1=int(max(0,x-r)),int(min(320,x+r+1)); y0,y1=int(max(0,y-r)),int(min(256,y+r+1))
    p=g[y0:y1,x0:x1].astype(np.float32); d=np.abs(p-np.median(p)); s=d.max()
    if s<6*max(1.0,np.median(d)*1.48): return None
    d=np.where(d>.4*s,d,0); Y,X=np.mgrid[y0:y1,x0:x1]; return np.array([(d*X).sum(),(d*Y).sum()])/d.sum()
def seq(v):
    F=sorted(glob.glob(f'{O}images/ir/{v}/*.jpg')); out=[];dt=[];cls=collections.Counter()
    for f in F:
        r=f.replace('/ir/','/rgb/'); l=f.replace('images/ir','labels').replace('.jpg','.txt')
        if not(os.path.exists(r) and os.path.exists(l)): continue
        a=cv2.imread(f,0); b=cv2.imread(r,0); A,B=grad(a),grad(b); w=cv2.createHanningWindow((320,256),5)
        (dx,dy),c=cv2.phaseCorrelate(A,B,w); out.append((dx,dy,c))
        L=[list(map(float,z.split()[:5])) for z in open(l) if z.strip()]
        for z in L: cls[int(z[0])]+=1
        if len(L)==1:
            z=L[0]; bx=(z[1]*320,z[2]*256,z[3]*320,z[4]*256); p,q=blob(a,bx),blob(b,bx)
            if p is not None and q is not None: dt.append(q-p)
    o=np.array(out); t=np.array(dt) if dt else np.zeros((0,2))
    m=np.median(o,0); return v,len(o),m,np.median(np.hypot(*(o[:,:2]-m[:2]).T)),len(t),(np.median(t,0) if len(t) else None),(np.percentile(np.hypot(*(t-np.median(t,0)).T),[50,90]) if len(t)>3 else None),dict(cls)
V=sorted('/'.join(x.rstrip('/').split('/')[-2:]) for x in glob.glob(O+'images/ir/*/*/'))
with ProcessPoolExecutor(4) as e: R=list(e.map(seq,V))
for r in R[::5]: print(r[0],r[1],np.round(r[2],2),round(r[3],2),'| tgt',r[4],None if r[5] is None else np.round(r[5],1),None if r[6] is None else np.round(r[6],1),r[7])
M=np.array([r[2] for r in R]); print('global shift |med| per seq pctl',np.round(np.percentile(np.hypot(M[:,0],M[:,1]),[10,50,90,100]),2))
T=np.array([r[6] for r in R if r[6] is not None]); print('target residual p50/p90 median over seqs',np.round(np.median(T,0),2),'worst',np.round(np.sort(T[:,0])[-8:],1),len(T))
tt=np.array([r[5] for r in R if r[5] is not None]); print('target offset median abs',np.round(np.median(np.abs(tt),0),2),np.round(np.percentile(tt,[5,50,95],0),1))
print('mixed-class seqs',[r[0] for r in R if len(r[7])>1][:10])
print('drone/bird seqs by first class',collections.Counter(tuple(sorted(r[7])) for r in R))
