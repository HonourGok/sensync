"""Candidates for V2 sessions with the V1 code (same detector, same features): black-hat (static background removed) + frame difference."""
import sys, json, numpy as np, cv2
sys.path.insert(0,"/home/claude/mmaud_fusion")
import candidates as C
from v2common import V2
def run(s):
    L=json.load(open(f"lab_{s}.json")); P,F,Cr,Y,I=[],[],[],[],[]
    C.BG=C.static_bg([f"{V2}/{s}/img/{l['img']}" for l in L[::max(len(L)//60,1)]]); prev=None
    for i,l in enumerate(L):
        im=cv2.imread(f"{V2}/{s}/img/{l['img']}"); x,y,g,bh,df=C.cands(im,prev); prev=g; f,c=C.feats(im,g,bh,df,x,y)
        d=np.hypot(x-l["u"],y-l["v"]) if l["vis"] else np.full(len(x),1e9); y_=np.zeros(len(x),int)
        if len(d) and d.min()<max(6,l["size"]/2): y_[d.argmin()]=1
        P.append(np.c_[x,y]); F.append(f); Cr.append(c); Y.append(y_); I.append(np.full(len(x),i))
    np.savez_compressed(f"cand_{s}.npz",pos=np.concatenate(P),F=np.concatenate(F),crops=np.concatenate(Cr),y=np.concatenate(Y),img=np.concatenate(I))
    Y=np.concatenate(Y); det=sum(l["vis"] and l["size"]>=5 and np.hypot(l["u"]-615,l["v"]-507)<470 for l in L)
    print(s,"cands",len(Y),"pos",int(Y.sum()),"detectable labels (size>=5px, in circle)",det,flush=True)
if __name__=="__main__":
    for s in sys.argv[1:]: run(s)
