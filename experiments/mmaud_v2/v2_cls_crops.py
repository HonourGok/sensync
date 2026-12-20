"""Classification crops per session: drone (side 3x size, resized 48) where size >= 6 px; control crop of background 4 sizes away."""
import json, cv2, sys, numpy as np
from v2common import V2
from v2_cam import blob_near
CX,CY,RAD=615,507,470
for s in sys.argv[1:]:
    L=json.load(open(f"lab_{s}.json")); A,B,M=[],[],[]; rng=np.random.default_rng(0)
    for i,l in enumerate(L):
        if not l["vis"] or l["size"]<6 or np.hypot(l["u"]-CX,l["v"]-CY)>RAD-30: continue
        im=cv2.imread(f"{V2}/{s}/img/{l['img']}")
        b=blob_near(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(l["u"],l["v"]),int(max(15,l["size"])))   # verify: a dark blob must be there
        if b is None or b[2]<35: continue
        l=dict(l,u=float(b[0]),v=float(b[1]))
        h=int(min(max(12,1.5*l["size"]),190)); pad=cv2.copyMakeBorder(im,200,200,200,200,cv2.BORDER_REFLECT)
        crop=lambda u,v:cv2.resize(pad[int(v)+200-h:int(v)+200+h,int(u)+200-h:int(u)+200+h],(48,48),interpolation=cv2.INTER_AREA)
        a=rng.uniform(0,2*np.pi); dd=min(4*h,200); u2,v2=l["u"]+dd*np.cos(a),l["v"]+dd*np.sin(a)
        if np.hypot(u2-CX,v2-CY)>RAD-30: u2,v2=l["u"]-dd*np.cos(a),l["v"]-dd*np.sin(a)
        u2,v2=np.clip(u2,0,1279),np.clip(v2,0,959)
        A.append(crop(l["u"],l["v"])); B.append(crop(u2,v2)); M.append((i,l["t"],l["range"],l["size"]))
    np.savez_compressed(f"cls_{s}.npz",drone=np.array(A),bg=np.array(B),meta=np.array(M)); print(s,"verified crops",len(A),"of candidates",sum(1 for l in L if l["vis"] and l["size"]>=6),flush=True)
