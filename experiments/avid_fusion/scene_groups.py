# group AVID sequences by background scene: ORB/RANSAC inliers between median IR and RGB backgrounds
import glob,numpy as np,cv2,collections
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1);O=__import__('os').environ.get('AVID_DIR','/tmp/avid')+'/d/images/'
V=sorted('/'.join(x.rstrip('/').split('/')[-2:]) for x in glob.glob(O+'ir/*/*/'))
def bg(v):
    r=[]
    for m in('ir','rgb'):
        F=sorted(glob.glob(f'{O}{m}/{v}/*.jpg')); F=[F[0],F[len(F)//2],F[-1]]
        for f in F:
            g=cv2.imread(f,0); g=cv2.createCLAHE(3,(8,8)).apply(g); k,d=cv2.SIFT_create(600).detectAndCompute(g,None)
            r.append((np.float32([p.pt for p in k]).reshape(-1,2),d))
    return r
def ninl(a,b):
    if a[1] is None or b[1] is None or len(a[0])<8 or len(b[0])<8: return 0
    m=cv2.BFMatcher().knnMatch(a[1],b[1],k=2); g=[x for x,*y in m if y and x.distance<.75*y[0].distance]
    if len(g)<8: return 0
    H,i=cv2.estimateAffinePartial2D(a[0][[x.queryIdx for x in g]],b[0][[x.trainIdx for x in g]],ransacReprojThreshold=4); return int(i.sum()) if i is not None else 0
def row(i): return [(i,j,max(ninl(B[i][x],B[j][y]) for x,y in((0,0),(1,1),(3,3),(4,4),(0,2),(2,0)))) for j in range(i+1,len(V))]
if __name__=='__main__':
    global B
    with ProcessPoolExecutor(4) as e: B=list(e.map(bg,V))
    with ProcessPoolExecutor(4) as e: S=[x for r in e.map(row,range(len(V)),chunksize=4) for x in r]
    np.save(__import__('os').environ.get('AVID_DIR','/tmp/avid')+'/S.npy',np.array(S))
    for th in(12,18,25,40):
        p=list(range(len(V)))
        def f(x):
            while p[x]!=x:x=p[x]
            return x
        for i,j,n in S:
            if n>=th:p[f(i)]=f(j)
        c=collections.defaultdict(list)
        for i in range(len(V)):c[f(i)].append(V[i])
        g=sorted(c.values(),key=len,reverse=True); mix=sum(1 for z in g if len({q.split('/')[1][0] for q in z})>1); vl=sum(1 for z in g if len({q[:3] for q in z})>1)
        print(th,'groups',len(g),'sizes',[len(z) for z in g][:15],'with both classes',mix,'official train+val mixed',vl)
        if th==18:
            for z in g[:8]: print('  ',len(z),[q.split('/')[1] for q in z][:14])
