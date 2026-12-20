"""Classification crops: drone-centred (side = 3x projected size, >=24 px, resized to 48x48) and a control crop of plain sky/cloud at the
same scale 4 sizes away (same image), to measure how much the background alone tells the sequence apart."""
import json, cv2, numpy as np
from common import SEQS
CX,CY,RAD=615,507,470
out={}
for ci,s in enumerate(SEQS):
    L=json.load(open(f"lab_{s}.json")); A,B,M=[],[],[]
    rng=np.random.default_rng(ci)
    for i,l in enumerate(L):
        if not l["vis"] or np.hypot(l["u"]-CX,l["v"]-CY)>RAD-30: continue
        im=cv2.imread(f"imgL/{s}/{l['img']}"); h=int(max(12,1.5*l["size"])); pad=cv2.copyMakeBorder(im,200,200,200,200,cv2.BORDER_REFLECT)
        crop=lambda u,v:cv2.resize(pad[int(v)+200-h:int(v)+200+h,int(u)+200-h:int(u)+200+h],(48,48),interpolation=cv2.INTER_AREA)
        a=rng.uniform(0,2*np.pi); u2,v2=l["u"]+4*h*np.cos(a),l["v"]+4*h*np.sin(a)
        if np.hypot(u2-CX,v2-CY)>RAD-30: u2,v2=l["u"]-4*h*np.cos(a),l["v"]-4*h*np.sin(a)
        A.append(crop(l["u"],l["v"])); B.append(crop(u2,v2)); M.append((i,l["t"],l["range"],l["size"]))
    np.savez_compressed(f"cls_{s}.npz",drone=np.array(A),bg=np.array(B),meta=np.array(M))
    print(s,len(A),flush=True)
